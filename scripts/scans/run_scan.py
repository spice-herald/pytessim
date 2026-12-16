#!/usr/bin/env python3
"""
Signal scan driver for scripts/continuous_trace_generation.py.

Simulates mono-energetic peaks (scan axis: peak energy [eV]) or a WIMP
spectrum (scan axis: WIMP mass [GeV]) -- one run per axis value, selected
by SPECTRUM ('mono' | 'wimp') -- crossed with these scan dimensions:

    scan dimension        CONFIG constant     CLI flag
    --------------------  ------------------  -----------------
    filter files          FILTER_FILES        --filter-files
    shared LEE rate [Hz]  LEE_RATES_HZ        --lee-rates-hz
    energy resolutions    RESOLUTIONS         --resolutions

Resolution units come from RESOLUTION_MODE: 'relative' (sigma as an
energy fraction) or 'absolute' (sigma in eV).

Every default lives in the CONFIGURATION block at the top of this file:
edit it to define a scan and just run the script, or override any single
value on the command line (--help; flags win over the block). Run
parameters (n-events, trace length, seeds, ...) and scan control
(out-root, jobs, dry-run, overwrite) are in the same block.

Output layout:
<out-root>/
    scan_manifest.json                    scan plan + per-run status
    <paramset-label>/                     one per filter/LEE/resolution combo
        mono_<E>eV/  or  wimp_<M>GeV/     one per scan-axis value
            params.json  generator.log  continuous_.../ (pytessim HDF5)

The base YAML is shared by every run and never modified -- the scan
adjusts parameters only via generator CLI overrides. WIMP target and
cross section come from the YAML unless WIMP_TARGET / WIMP_SIGMA_CM2 are
set. Each run uses fixed timing: exactly N_EVENTS traces, each with one
shared-onset pulse (YAML rate/exposure is ignored).

Examples:
  python scripts/scans/run_scan.py --n-events 10000
  python scripts/scans/run_scan.py --spectrum wimp --n-events 10000 \\
      --lee-rates-hz 0 0.5 --resolutions 0.05
"""

import argparse
import concurrent.futures
import datetime
import itertools
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent          # scripts/scans
REPO_ROOT = SCRIPT_DIR.parent.parent                  # repo root
GENERATOR_SCRIPT = SCRIPT_DIR.parent / 'continuous_trace_generation.py'


# ============================================================================
# SCAN CONFIGURATION
#
# Every default for this scan lives in the block below. Edit it here to set
# up a scan and then just run the script, or leave it alone and override any
# single value on the command line (python scripts/scans/run_scan.py --help).
# Command-line flags win over these values.
# ============================================================================

# Which spectrum to simulate:
#   'mono' -> mono-energetic peaks; the scan axis is peak energy [eV]
#   'wimp' -> WIMP-recoil spectrum; the scan axis is WIMP mass [GeV]
SPECTRUM = 'mono'

# ---------------------------------------------------------------------------
# Scan axis: the energies (mono) or masses (wimp) simulated, one pytessim run
# per value. Give an explicit list, or None to build the grid from the
# min/max/points/spacing settings next to it. Only the block matching
# SPECTRUM is used.
# ---------------------------------------------------------------------------

# --- mono axis [eV] (used when SPECTRUM = 'mono') ---
MONO_ENERGIES_EV = None          # e.g. [1, 5, 10, 50, 100]
MONO_GRID_MIN_EV = 1.0
MONO_GRID_MAX_EV = 100.0
MONO_GRID_POINTS = 20
MONO_GRID_LOG = False            # log-space the energy grid instead of linear

# --- wimp axis [GeV] (used when SPECTRUM = 'wimp') ---
WIMP_MASSES_GEV = None           # e.g. [0.1, 0.3, 1.0, 3.0, 10.0]
WIMP_GRID_MIN_GEV = 0.1
WIMP_GRID_MAX_GEV = 10.0
WIMP_GRID_POINTS = 10
WIMP_GRID_LOG = True             # log-space the mass grid (False = linear)
WIMP_SIGMA_CM2 = None            # WIMP-nucleon cross section [cm^2];
                                 # None = keep the base YAML value
WIMP_TARGET = None               # 'Si' | 'Al2O3' | e.g. 'Si-28';
                                 # None = keep the base YAML value

# ---------------------------------------------------------------------------
# Scan dimensions: every combination of these is simulated.
# ---------------------------------------------------------------------------

FILTER_FILES = [REPO_ROOT / 'inputs' / 'al2o3_filter.hdf5']
LEE_RATES_HZ = None              # e.g. [0.0, 0.05, 0.5]: shared-population
                                 # rate (singles keep their YAML rates);
                                 # None = keep the base YAML shared rate
RESOLUTIONS = None               # e.g. [0.01, 0.05, 0.10]: implies smearing;
                                 # None = keep the base YAML resolution
RESOLUTION_MODE = 'relative'     # 'relative' -> --smear-sigma-frac
                                 # 'absolute' -> --smear-sigma-ev [eV]

# ---------------------------------------------------------------------------
# Run parameters: identical for every run in the scan.
# ---------------------------------------------------------------------------

BASE_YAML = REPO_ROOT / 'inputs' / 'run_config_Al2O3.yaml'
N_EVENTS = 10000                 # exact trace count per run, one fixed-onset
                                 # pulse per trace
EVENT_LENGTH_SEC = 0.01          # trace length [s]
FS = None                        # sampling frequency [Hz]; None = generator
                                 # default
NOISE_SEED = None                # noise-generator RNG seed; None = generator
                                 # default
DPDI_POLES = None                # dP/dI pole count; None = generator default
UNIFORM_CHANNEL = None           # e.g. 'channel_00': use a single channel
                                 # template+PSD for all channels

# ---------------------------------------------------------------------------
# Scan control.
# ---------------------------------------------------------------------------

OUT_ROOT = REPO_ROOT / 'outputs' / 'scan'    # root folder for scan output
JOBS = 1                        # parallel generator runs (each loads its own
                                # filter file + noise factory, so memory
                                # grows with job count)
DRY_RUN = False                 # print every command and exit without
                                # running or writing output
OVERWRITE = False               # re-run points whose output folder already
                                # contains a previous run (default: skip)

# How each spectrum mode maps onto the generator CLI, folder names, and
# labels. Keys: title (scan header), axis (points phrasing), symbol (run
# comment), unit (folder suffix + manifest), value_flag / value_key (the
# generator flag and params.json key carrying the scan-axis value).
SPECTRUM_INFO = {
    'mono': {
        'title': 'Mono-energetic scan',
        'axis': 'energy',
        'symbol': 'E',
        'unit': 'eV',
        'value_flag': '--signal-energy-ev',
        'value_key': 'energy_ev',
    },
    'wimp': {
        'title': 'WIMP mass scan',
        'axis': 'mass',
        'symbol': 'mass',
        'unit': 'GeV',
        'value_flag': '--signal-mass-gev',
        'value_key': 'mass_gev',
    },
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def fmt_num(value):
    """Compact command-line rendering of a float."""
    return f'{float(value):.6g}'


def dir_label(value):
    """Compact, filesystem-safe label for an energy/mass value."""
    return f'{float(value):.4g}'


def load_base_yaml(path):
    """Load the base processing YAML (empty dict if it parses empty)."""
    with open(path) as handle:
        config = yaml.safe_load(handle)
    # A section holding only comments parses as None -> treat as absent.
    return config if isinstance(config, dict) else {}


def make_grid(lo, hi, n, log_spacing):
    """Scan grid: n points between lo and hi, linear or logarithmic."""
    if n < 1:
        raise SystemExit('the number of grid points must be >= 1')
    if not hi > lo:
        raise SystemExit(f'grid max ({hi}) must be greater than min ({lo})')
    if log_spacing and lo <= 0:
        raise SystemExit('log spacing requires a positive grid minimum')
    if log_spacing:
        return np.geomspace(lo, hi, n).tolist()
    return np.linspace(lo, hi, n).tolist()


def already_started(run_dir):
    """True if a previous generator run left output in run_dir."""
    if not run_dir.is_dir():
        return False
    return any(name.startswith('continuous_') or name == 'generator.log'
               for name in (entry.name for entry in run_dir.iterdir()))


def run_one(task):
    """Execute one generator run; returns (label, returncode)."""
    label, cmd, run_dir, params = task
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        params = dict(params, started=datetime.datetime.now().isoformat())
        (run_dir / 'params.json').write_text(json.dumps(params, indent=2))
        with open(run_dir / 'generator.log', 'w') as log:
            log.write('$ ' + shlex.join(cmd) + '\n\n')
            log.flush()
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT),
                                  stdout=log, stderr=subprocess.STDOUT)
        return label, proc.returncode
    except Exception as exc:  # launch failure, disk error, ...
        print(f'  {label}: LAUNCH ERROR: {exc}')
        return label, -1


# --------------------------------------------------------------------------
# scan definition
# --------------------------------------------------------------------------

def build_values(args):
    """Scan-axis values: peak energies [eV] or WIMP masses [GeV]."""
    if args.spectrum == 'mono':
        if args.energies_ev:
            values = [float(value) for value in args.energies_ev]
        else:
            values = make_grid(args.energy_min, args.energy_max,
                               args.n_energies, args.energy_log)
    else:
        if args.masses_gev:
            values = [float(value) for value in args.masses_gev]
        else:
            values = make_grid(args.mass_min, args.mass_max,
                               args.n_masses, args.mass_log)
    for value in values:
        if value <= 0:
            raise SystemExit(f'{args.spectrum} scan values must be positive, '
                             f'got {value}')
    return values


def paramset_label(combo):
    """Folder name for one (filter file, LEE rate, resolution) combination."""
    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(combo['filter']).stem)
    parts = [f'filt_{stem}']
    if combo['lee_rate_hz'] is not None:
        parts.append(f'lee_{fmt_num(combo["lee_rate_hz"])}Hz')
    if combo['resolution'] is not None:
        unit = 'eV' if combo['resolution_mode'] == 'absolute' else 'frac'
        parts.append(f'res_{fmt_num(combo["resolution"])}{unit}')
    return '__'.join(parts)


def build_command(args, combo, save_dir):
    """The continuous_trace_generation.py command for one run."""
    info = SPECTRUM_INFO[args.spectrum]
    value = combo['value']
    comment = (f'{args.spectrum} scan: {info["symbol"]}='
               f'{fmt_num(value)}{info["unit"]} [{combo["label"]}]')

    cmd = [
        args.python, str(GENERATOR_SCRIPT),
        '--processing-setup', str(args.base_yaml),
        '--filter-file', str(combo['filter']),
        '--save-path', str(save_dir),
        '--signal-n-events', str(args.n_events),
        '--signal-spectrum-type', args.spectrum,
        info['value_flag'], repr(float(value)),
        '--event-length-sec', fmt_num(args.event_length_sec),
        '--comment', comment,
    ]
    if args.spectrum == 'wimp':
        if args.sigma_cm2 is not None:
            cmd += ['--signal-sigma-cm2', fmt_num(args.sigma_cm2)]
        if args.target is not None:
            cmd += ['--signal-target', args.target]
    if args.fs is not None:
        cmd += ['--fs', fmt_num(args.fs)]
    if args.noise_seed is not None:
        cmd += ['--noise-seed', str(args.noise_seed)]
    if args.dpdi_poles is not None:
        cmd += ['--dpdi-poles', str(args.dpdi_poles)]
    if args.uniform_channel is not None:
        cmd += ['--uniform-channel', args.uniform_channel]

    # LEE-rate scan point: shared (coincident) population only; singles
    # populations keep their base YAML rates.
    if combo['lee_rate_hz'] is not None:
        cmd += ['--lee-shared-rate-hz', fmt_num(combo['lee_rate_hz'])]

    # Resolution scan point: a resolution only matters with smearing on,
    # so --enable-smearing is passed along with mode + sigma.
    if combo['resolution'] is not None:
        sigma = fmt_num(combo['resolution'])
        cmd += ['--enable-smearing']
        if combo['resolution_mode'] == 'absolute':
            cmd += ['--smear-mode', 'absolute', '--smear-sigma-ev', sigma]
        else:
            cmd += ['--smear-mode', 'relative', '--smear-sigma-frac', sigma]

    return cmd


def build_tasks(args, values):
    """Assemble every (paramset, scan-axis value) run task for the scan."""
    info = SPECTRUM_INFO[args.spectrum]
    lee_rates = args.lee_rates_hz if args.lee_rates_hz else [None]
    resolutions = args.resolutions if args.resolutions else [None]

    tasks = []
    for filter_file, lee_rate, resolution, value in itertools.product(
            args.filter_files, lee_rates, resolutions, values):
        combo = {
            'filter': filter_file,
            'lee_rate_hz': lee_rate,
            'resolution': resolution,
            'resolution_mode': args.resolution_mode,
            'value': value,
        }
        combo['label'] = paramset_label(combo)
        value_dir = f'{args.spectrum}_{dir_label(value)}{info["unit"]}'
        run_dir = (args.out_root / combo['label'] / value_dir).resolve()
        params = {
            'scan': args.spectrum,
            info['value_key']: value,
            'filter_file': str(filter_file),
            'lee_rate_hz': lee_rate,
            'resolution': resolution,
            'resolution_mode': (args.resolution_mode
                                if resolution is not None else None),
            'n_events': args.n_events,
            'event_length_sec': args.event_length_sec,
            'base_yaml': str(args.base_yaml),
        }
        if args.spectrum == 'wimp':
            params['sigma_cm2'] = args.sigma_cm2
            params['target'] = args.target
        tasks.append((f'{combo["label"]}/{value_dir}',
                      build_command(args, combo, run_dir),
                      run_dir, params))

    # Guard against rounded labels colliding into one folder.
    by_label = {}
    for label, _cmd, _run_dir, _params in tasks:
        by_label.setdefault(label, 0)
        by_label[label] += 1
    duplicates = [label for label, count in by_label.items() if count > 1]
    if duplicates:
        raise SystemExit(
            f'{info["axis"]} labels collide into the same output folder: '
            + ', '.join(sorted(duplicates))
            + ' (increase label precision or use distinct values)'
        )
    return tasks


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Scan mono-energetic peaks or WIMP masses over filter '
                    'files, LEE rates, and resolutions with '
                    'continuous_trace_generation.py; one output folder per '
                    'parameter set, all scan-axis values inside. Every '
                    'default comes from the CONFIGURATION block at the top '
                    'of this file.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument('--spectrum', choices=('mono', 'wimp'),
                        default=SPECTRUM,
                        help="Signal spectrum to simulate: 'mono' scans peak "
                        'energies [eV] using the mono axis options, '
                        "'wimp' scans WIMP masses [GeV] using the wimp axis "
                        'options')

    parser.add_argument('--base-yaml', dest='base_yaml',
                        type=Path, default=BASE_YAML,
                        help='Base processing YAML shared by every run '
                        '(individual parameters are overridden per scan '
                        'point via the generator CLI)')
    parser.add_argument('--filter-files', dest='filter_files',
                        type=Path, nargs='+', default=FILTER_FILES,
                        help='Filter file(s) to scan over (one scan '
                        'dimension)')
    parser.add_argument('--out-root', dest='out_root', type=Path,
                        default=OUT_ROOT,
                        help='Root folder for the scan output')

    # mono scan axis
    mono = parser.add_argument_group(
        'mono axis (used with --spectrum mono; energies [eV])')
    mono.add_argument('--energies-ev', dest='energies_ev', type=float,
                      nargs='+', default=MONO_ENERGIES_EV,
                      help='Explicit mono peak energies [eV] (overrides the '
                      'grid options below)')
    mono.add_argument('--energy-min', dest='energy_min', type=float,
                      default=MONO_GRID_MIN_EV, help='Grid minimum [eV]')
    mono.add_argument('--energy-max', dest='energy_max', type=float,
                      default=MONO_GRID_MAX_EV, help='Grid maximum [eV]')
    mono.add_argument('--n-energies', dest='n_energies', type=int,
                      default=MONO_GRID_POINTS,
                      help='Number of grid points (ignored with '
                      '--energies-ev)')
    mono.add_argument('--energy-log', dest='energy_log',
                      action=argparse.BooleanOptionalAction,
                      default=MONO_GRID_LOG,
                      help='Log-space the energy grid instead of linear')

    # wimp scan axis
    wimp = parser.add_argument_group(
        'wimp axis (used with --spectrum wimp; masses [GeV])')
    wimp.add_argument('--masses-gev', dest='masses_gev', type=float,
                      nargs='+', default=WIMP_MASSES_GEV,
                      help='Explicit WIMP masses [GeV] (overrides the grid '
                      'options below)')
    wimp.add_argument('--mass-min', dest='mass_min', type=float,
                      default=WIMP_GRID_MIN_GEV, help='Grid minimum [GeV]')
    wimp.add_argument('--mass-max', dest='mass_max', type=float,
                      default=WIMP_GRID_MAX_GEV, help='Grid maximum [GeV]')
    wimp.add_argument('--n-masses', dest='n_masses', type=int,
                      default=WIMP_GRID_POINTS,
                      help='Number of grid points (ignored with '
                      '--masses-gev)')
    wimp.add_argument('--mass-log', dest='mass_log',
                      action=argparse.BooleanOptionalAction,
                      default=WIMP_GRID_LOG,
                      help='Log-space the mass grid instead of linear')
    wimp.add_argument('--sigma-cm2', dest='sigma_cm2', type=float,
                      default=WIMP_SIGMA_CM2,
                      help='WIMP-nucleon cross section [cm^2] (default: '
                      'keep the base YAML value)')
    wimp.add_argument('--target', default=WIMP_TARGET,
                      help="WIMP target: 'Si' | 'Al2O3' | a single isotope "
                      "e.g. 'Si-28' (default: keep the base YAML value)")

    # scan dimensions
    parser.add_argument('--lee-rates-hz', dest='lee_rates_hz', type=float,
                        nargs='+', default=LEE_RATES_HZ,
                        help='Shared-population LEE rates [Hz] to scan via '
                        '--lee-shared-rate-hz (singles populations keep '
                        'their base YAML rates; omitted = keep the base '
                        'YAML shared rate)')
    parser.add_argument('--resolutions', dest='resolutions', type=float,
                        nargs='+', default=RESOLUTIONS,
                        help='Energy resolutions to scan, interpreted per '
                        '--resolution-mode (omitted = keep the base YAML '
                        'resolution). Implies --enable-smearing')
    parser.add_argument('--resolution-mode', dest='resolution_mode',
                        choices=('relative', 'absolute'),
                        default=RESOLUTION_MODE,
                        help="Resolution units: 'relative' scans "
                        '--smear-sigma-frac, '
                        "'absolute' scans --smear-sigma-ev [eV]")

    # run parameters
    parser.add_argument('--n-events', dest='n_events', type=int,
                        default=N_EVENTS,
                        help='Simulated events per run (exact trace count '
                        'via --signal-n-events, one fixed-onset pulse per '
                        'trace; overrides signal.n_events in the YAML)')
    parser.add_argument('--event-length-sec', dest='event_length_sec',
                        type=float, default=EVENT_LENGTH_SEC,
                        help='Trace length [s]')
    parser.add_argument('--fs', type=float, default=FS,
                        help='Sampling frequency [Hz] (default: generator '
                        'default)')
    parser.add_argument('--noise-seed', dest='noise_seed', type=int,
                        default=NOISE_SEED,
                        help='Seed for the noise generator global RNG '
                        '(default: generator default)')
    parser.add_argument('--dpdi-poles', dest='dpdi_poles', type=int,
                        default=DPDI_POLES,
                        help='dP/dI pole count (default: generator default)')
    parser.add_argument('--uniform-channel', dest='uniform_channel',
                        type=str, default=UNIFORM_CHANNEL,
                        help='Use a single channel template+PSD for all '
                        'channels (passed through)')
    parser.add_argument('--python', default=sys.executable,
                        help='Python interpreter used to run the generator')

    # scan control
    parser.add_argument('--jobs', type=int, default=JOBS,
                        help='Parallel generator runs (each loads its own '
                        'filter file + noise factory, so memory grows with '
                        'job count)')
    parser.add_argument('--dry-run', dest='dry_run',
                        action=argparse.BooleanOptionalAction,
                        default=DRY_RUN,
                        help='Print every command and exit without running '
                        'or writing output')
    parser.add_argument('--overwrite',
                        action=argparse.BooleanOptionalAction,
                        default=OVERWRITE,
                        help='Re-run points whose output folder already '
                        'contains a previous run (default: skip them)')

    args = parser.parse_args()

    if args.spectrum not in SPECTRUM_INFO:
        raise SystemExit(f"SPECTRUM must be 'mono' or 'wimp', "
                         f"got {args.spectrum!r}")
    args.base_yaml = args.base_yaml.resolve()
    args.filter_files = [path.resolve() for path in args.filter_files]
    args.out_root = args.out_root.resolve()
    return args


def warn_unused_options(args):
    """Note axis options that belong to the spectrum mode not being run."""
    if args.spectrum == 'mono':
        unused = [flag for flag, value in (
                ('--masses-gev', args.masses_gev),
                ('--sigma-cm2', args.sigma_cm2),
                ('--target', args.target)) if value is not None]
    else:
        unused = [flag for flag, value in
                  (('--energies-ev', args.energies_ev),)
                  if value is not None]
    if unused:
        print(f'NOTE: {", ".join(unused)} set, but only '
              f'{args.spectrum}-axis options apply to this scan; '
              'they will be ignored')


def check_base_yaml(args):
    """Fail fast on configs that cannot support the scan; warn on ambiguity."""
    if not args.base_yaml.is_file():
        raise SystemExit(f'base YAML not found: {args.base_yaml}')
    config = load_base_yaml(args.base_yaml)

    signal = config.get('signal') or {}
    if signal.get('enabled') is False or not signal:
        raise SystemExit(
            f'{args.base_yaml}: the signal population is missing or '
            f"disabled; a {args.spectrum} scan needs 'signal:' with a "
            'spectrum (fixed --signal-n-events timing requires signal '
            'pulses)'
        )

    if args.lee_rates_hz and not (config.get('lee_populations') or {}):
        print('NOTE: --lee-rates-hz given but the base YAML has no '
              "lee_populations section; the generator never enables a "
              'population from CLI parameters alone, so the LEE rates '
              'will have no effect')
    if args.resolutions:
        smearing = config.get('smearing') or {}
        if not smearing.get('enabled', False):
            print('NOTE: --resolutions given but smearing is not enabled '
                  'in the base YAML; --enable-smearing will be passed so '
                  'the resolution scan takes effect')


def main():
    args = parse_args()
    warn_unused_options(args)
    check_base_yaml(args)
    info = SPECTRUM_INFO[args.spectrum]

    if args.n_events < 1:
        raise SystemExit('--n-events must be >= 1')
    if args.event_length_sec <= 0:
        raise SystemExit('--event-length-sec must be positive')
    if args.jobs < 1:
        raise SystemExit('--jobs must be >= 1')
    if (args.spectrum == 'wimp' and args.sigma_cm2 is not None
            and args.sigma_cm2 <= 0):
        raise SystemExit('--sigma-cm2 must be positive')
    if not GENERATOR_SCRIPT.is_file():
        raise SystemExit(f'generator script not found: {GENERATOR_SCRIPT}')
    for path in args.filter_files:
        if not path.is_file():
            raise SystemExit(f'filter file not found: {path}')

    values = build_values(args)
    tasks = build_tasks(args, values)

    n_lee = len(args.lee_rates_hz) if args.lee_rates_hz else 1
    n_res = len(args.resolutions) if args.resolutions else 1
    print(f'{info["title"]}: {len(args.filter_files)} filter file(s) x '
          f'{n_lee} LEE rate(s) x {n_res} resolution(s) x '
          f'{len(values)} {info["axis"]} point(s) = '
          f'{len(tasks)} run(s) under {args.out_root}')
    print(f'Base YAML: {args.base_yaml}')
    print(f'Events per run: {args.n_events} '
          f'(--event-length-sec {fmt_num(args.event_length_sec)} s)')

    manifest = {
        'scan': args.spectrum,
        'created': datetime.datetime.now().isoformat(),
        'base_yaml': str(args.base_yaml),
        'generator': str(GENERATOR_SCRIPT),
        'n_events': args.n_events,
        'event_length_sec': args.event_length_sec,
        'scan_dimensions': {
            'filter_files': [str(path) for path in args.filter_files],
            'lee_rates_hz': args.lee_rates_hz,
            'resolutions': args.resolutions,
            'resolution_mode': (args.resolution_mode
                                if args.resolutions else None),
            'values': values,
            'value_unit': info['unit'],
        },
        'runs': [],
    }
    if args.spectrum == 'wimp':
        manifest['scan_dimensions']['sigma_cm2'] = args.sigma_cm2
        manifest['scan_dimensions']['target'] = args.target

    to_run = []
    for label, cmd, run_dir, params in tasks:
        entry = dict(params, label=label, command=shlex.join(cmd))
        if already_started(run_dir) and not args.overwrite:
            entry['status'] = 'skipped'
            print(f'  SKIP {label} (output exists; --overwrite to re-run)')
        else:
            entry['status'] = 'pending'
            to_run.append((label, cmd, run_dir, params))
        manifest['runs'].append(entry)

    if args.dry_run:
        for label, cmd, _run_dir, _params in tasks:
            print(f'\n[{label}]')
            print('  ' + shlex.join(cmd))
        print(f'\nDRY RUN: {len(tasks)} command(s) shown, nothing executed')
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_root / 'scan_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))

    failures = []
    if to_run:
        print(f'\nRunning {len(to_run)} generator run(s) '
              f'with --jobs {args.jobs}...')
        done = 0
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.jobs) as pool:
            futures = [pool.submit(run_one, task) for task in to_run]
            for future in concurrent.futures.as_completed(futures):
                label, returncode = future.result()
                done += 1
                status = ('ok' if returncode == 0
                          else f'FAILED (exit code {returncode})')
                print(f'  [{done}/{len(to_run)}] {label}: {status}')
                if returncode != 0:
                    failures.append(label)
                    for entry in manifest['runs']:
                        if entry['label'] == label:
                            entry['status'] = f'failed (exit {returncode})'
                else:
                    for entry in manifest['runs']:
                        if entry['label'] == label:
                            entry['status'] = 'done'

    manifest['finished'] = datetime.datetime.now().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2))

    skipped = len(tasks) - len(to_run)
    print(f'\nDone: {len(to_run) - len(failures)} run(s) completed, '
          f'{skipped} skipped, {len(failures)} failed')
    if failures:
        print('Failed runs (see generator.log in each run folder):')
        for label in failures:
            print(f'  {label}')
        sys.exit(1)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted; completed runs are kept '
              '(rerun the same command to resume)')
        sys.exit(130)
