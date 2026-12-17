#!/usr/bin/env python3
"""
Signal scan driver for scripts/continuous_trace_generation.py (Al2O3).

Simulates mono-energetic peaks (axis: energy [eV]) or a WIMP spectrum
(axis: mass [GeV]), crossed with these scan dimensions:

    scan dimension               CONFIG constant   CLI flag
    ---------------------------  ----------------  -----------------
    filter files                 FILTER_FILES      --filter-files
    shared LEE rate [Hz]         LEE_RATES_HZ      --lee-rates-hz
    energy resolutions           RESOLUTIONS       --resolutions

How scan values reach the generator: through its CLI overrides
(--filter-file, --signal-*, --lee-shared-rate-hz, --smear-*). The base YAML
is shared by every run and never modified. Each run uses fixed timing:
exactly N_EVENTS traces with one pulse each.

Output layout:
<out-root>/
    scan_manifest.json
    <paramset-label>/                     e.g. filt_al2o3_filter__lee_0.05Hz
        mono_<E>eV/  or  wimp_<M>GeV/
            params.json  generator.log  continuous_.../

Shared plumbing (CLI, grids, execution, manifest): scan_common.py.
Sibling driver: run_scan_GaAs.py.

Examples:
  python scripts/scans/run_scan_Al2O3.py --n-events 10000
  python scripts/scans/run_scan_Al2O3.py --spectrum wimp --n-events 10000 \\
      --lee-rates-hz 0 0.5 --resolutions 0.05
"""

import argparse
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import scan_common as sc  # noqa: E402

GENERATOR_SCRIPT = SCRIPT_DIR.parent / 'continuous_trace_generation.py'

# ============================================================================
# SCAN CONFIGURATION (CLI flags win over these values)
# ============================================================================

SPECTRUM = 'mono'                # 'mono' (axis: eV) | 'wimp' (axis: GeV)

# --- mono axis [eV]: explicit list, or None to use the grid ---
MONO_ENERGIES_EV = None
MONO_GRID_MIN_EV = 1.0
MONO_GRID_MAX_EV = 100.0
MONO_GRID_POINTS = 20
MONO_GRID_LOG = False

# --- wimp axis [GeV] ---
WIMP_MASSES_GEV = None
WIMP_GRID_MIN_GEV = 0.1
WIMP_GRID_MAX_GEV = 10.0
WIMP_GRID_POINTS = 10
WIMP_GRID_LOG = True
WIMP_SIGMA_CM2 = None            # None = keep the base YAML value
WIMP_TARGET = None               # None = keep the base YAML value

# --- scan dimensions (None = keep the base YAML value) ---
FILTER_FILES = [sc.REPO_ROOT / 'inputs' / 'al2o3_filter.hdf5']
LEE_RATES_HZ = None              # shared LEE (singles unchanged)
RESOLUTIONS = None               # smearing sigma; enables smearing
RESOLUTION_MODE = 'relative'     # 'relative' -> --smear-sigma-frac
                                 # 'absolute' -> --smear-sigma-ev

# --- run parameters ---
BASE_YAML = sc.REPO_ROOT / 'inputs' / 'run_config_Al2O3.yaml'
N_EVENTS = 10000                 # exact trace count per run
EVENT_LENGTH_SEC = 0.01
FS = None                        # None = generator default
NOISE_SEED = None
DPDI_POLES = None
UNIFORM_CHANNEL = None           # e.g. 'channel_00': one template+PSD for all

# --- scan control ---
OUT_ROOT = sc.REPO_ROOT / 'outputs' / 'scan'
JOBS = 1                         # each job loads its own filter file + noise
DRY_RUN = False
OVERWRITE = False


# --------------------------------------------------------------------------
# scan definition
# --------------------------------------------------------------------------

def paramset_label(combo):
    stem = re.sub(r'[^A-Za-z0-9._-]+', '_', Path(combo['filter']).stem)
    parts = [f'filt_{stem}']
    if combo['lee_rate_hz'] is not None:
        parts.append(f'lee_{sc.fmt_num(combo["lee_rate_hz"])}Hz')
    if combo['resolution'] is not None:
        parts.append(sc.resolution_label(combo['resolution'],
                                         combo['resolution_mode']))
    return '__'.join(parts)


def build_command(args, combo, run_dir):
    unit = sc.SPECTRUM_INFO[args.spectrum]['unit']
    symbol = 'E' if args.spectrum == 'mono' else 'mass'
    value_flag = ('--signal-energy-ev' if args.spectrum == 'mono'
                  else '--signal-mass-gev')
    comment = (f'{args.spectrum} scan: {symbol}='
               f'{sc.fmt_num(combo["value"])}{unit} [{combo["label"]}]')
    cmd = [args.python, str(GENERATOR_SCRIPT),
           '--processing-setup', str(args.base_yaml),
           '--filter-file', str(combo['filter']),
           '--save-path', str(run_dir),
           '--signal-n-events', str(args.n_events),
           '--signal-spectrum-type', args.spectrum,
           value_flag, repr(float(combo['value'])),
           '--event-length-sec', sc.fmt_num(args.event_length_sec),
           '--comment', comment]
    if args.spectrum == 'wimp':
        if args.sigma_cm2 is not None:
            cmd += ['--signal-sigma-cm2', sc.fmt_num(args.sigma_cm2)]
        if args.target is not None:
            cmd += ['--signal-target', args.target]
    cmd += sc.common_generator_flags(args)
    if args.uniform_channel is not None:
        cmd += ['--uniform-channel', args.uniform_channel]
    if combo['lee_rate_hz'] is not None:
        cmd += ['--lee-shared-rate-hz', sc.fmt_num(combo['lee_rate_hz'])]
    if combo['resolution'] is not None:
        sigma = sc.fmt_num(combo['resolution'])
        cmd += ['--enable-smearing']
        if combo['resolution_mode'] == 'absolute':
            cmd += ['--smear-mode', 'absolute', '--smear-sigma-ev', sigma]
        else:
            cmd += ['--smear-mode', 'relative', '--smear-sigma-frac', sigma]
    return cmd


def build_tasks(args, values):
    tasks = []
    for combo in sc.iter_combos(args, values, filter=args.filter_files):
        combo['label'] = paramset_label(combo)
        label, run_dir = sc.run_dir_for(args, combo['label'], combo['value'])
        params = dict(sc.base_params(args, combo),
                      filter_file=str(combo['filter']))
        tasks.append((label, build_command(args, combo, run_dir), run_dir,
                      params, None))
    sc.check_unique(tasks)
    return tasks


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Scan Al2O3 runs over filter files, LEE rate, '
                    'resolution, and mono energies or WIMP masses. Defaults '
                    'come from the CONFIGURATION block in this file.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sc.add_axis_args(p, globals())
    p.add_argument('--filter-files', type=Path, nargs='+',
                   default=FILTER_FILES, help='Filter file(s) to scan over')
    p.add_argument('--uniform-channel', default=UNIFORM_CHANNEL,
                   help='Use one channel template+PSD for all channels')
    sc.add_common_args(p, globals())
    args = sc.finish_args(p.parse_args())
    args.filter_files = [path.resolve() for path in args.filter_files]
    for path in args.filter_files:
        if not path.is_file():
            raise SystemExit(f'filter file not found: {path}')
    return args


def check_base_yaml(args):
    """Fail fast if the YAML cannot support the scan; note no-op options."""
    base = sc.load_base_yaml(args.base_yaml)
    signal = base.get('signal') or {}
    if not signal or signal.get('enabled') is False:
        raise SystemExit(f'{args.base_yaml}: signal is missing or disabled')
    has_lee = (base.get('lee_populations')
               or any((d or {}).get('lee_populations')
                      for d in (base.get('detectors') or {}).values()))
    if args.lee_rates_hz and not has_lee:
        print('NOTE: --lee-rates-hz given but the base YAML has no LEE '
              'populations; the rates will have no effect')
    sc.note_unused_axis_args(args, globals())


def main():
    args = parse_args()
    sc.check_generator(GENERATOR_SCRIPT)
    check_base_yaml(args)
    values = sc.build_values(args)
    tasks = build_tasks(args, values)
    sc.summarize_and_execute(
        args, detector='Al2O3', generator=GENERATOR_SCRIPT, values=values,
        tasks=tasks, dimensions=[
            ('filter_files', [str(p) for p in args.filter_files],
             'filter file(s)')])


if __name__ == '__main__':
    sc.run_main(main)
