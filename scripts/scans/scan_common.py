"""
Shared plumbing for the signal scan drivers (run_scan_Al2O3.py,
run_scan_GaAs.py): scan-axis grids, the common CLI options, task execution,
and the manifest / dry-run / resume loop.

A task is (label, cmd, run_dir, params, config): config is a dict written to
run_dir/run_config.yaml before launch, or None if the run needs no YAML of
its own.
"""

import argparse
import concurrent.futures
import datetime
import itertools
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

SPECTRUM_INFO = {
    'mono': {'axis': 'energy', 'unit': 'eV', 'value_key': 'energy_ev'},
    'wimp': {'axis': 'mass', 'unit': 'GeV', 'value_key': 'mass_gev'},
}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def fmt_num(value):
    """Compact command-line rendering of a float."""
    return f'{float(value):.6g}'


def dir_label(value):
    """Compact, filesystem-safe label for an energy/mass value."""
    return f'{float(value):.4g}'


def load_base_yaml(path):
    """Load a processing YAML (empty dict if it parses empty)."""
    with open(path) as handle:
        config = yaml.safe_load(handle)
    return config if isinstance(config, dict) else {}


def make_grid(lo, hi, n, log_spacing):
    """n points between lo and hi, linear or logarithmic."""
    if n < 1:
        raise SystemExit('the number of grid points must be >= 1')
    if not hi > lo:
        raise SystemExit(f'grid max ({hi}) must be greater than min ({lo})')
    if log_spacing and lo <= 0:
        raise SystemExit('log spacing requires a positive grid minimum')
    grid = np.geomspace(lo, hi, n) if log_spacing else np.linspace(lo, hi, n)
    return grid.tolist()


def already_started(run_dir):
    """True if a previous generator run left output in run_dir."""
    return run_dir.is_dir() and any(
        e.name.startswith('continuous_') or e.name == 'generator.log'
        for e in run_dir.iterdir())


def resolution_label(value, mode):
    unit = 'eV' if mode == 'absolute' else 'frac'
    return f'res_{fmt_num(value)}{unit}'


def count(values):
    """Number of points a scan dimension contributes (None = 1)."""
    return len(values) if values else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def add_axis_args(parser, cfg):
    """Spectrum choice + mono/wimp axis options; defaults from cfg dict."""
    parser.add_argument('--spectrum', choices=tuple(SPECTRUM_INFO),
                        default=cfg['SPECTRUM'],
                        help="'mono' scans energies [eV], 'wimp' masses [GeV]")
    m = parser.add_argument_group('mono axis [eV]')
    m.add_argument('--energies-ev', type=float, nargs='+',
                   default=cfg['MONO_ENERGIES_EV'],
                   help='Explicit energies (overrides the grid)')
    m.add_argument('--energy-min', type=float, default=cfg['MONO_GRID_MIN_EV'])
    m.add_argument('--energy-max', type=float, default=cfg['MONO_GRID_MAX_EV'])
    m.add_argument('--n-energies', type=int, default=cfg['MONO_GRID_POINTS'])
    m.add_argument('--energy-log', action=argparse.BooleanOptionalAction,
                   default=cfg['MONO_GRID_LOG'])
    w = parser.add_argument_group('wimp axis [GeV]')
    w.add_argument('--masses-gev', type=float, nargs='+',
                   default=cfg['WIMP_MASSES_GEV'],
                   help='Explicit masses (overrides the grid)')
    w.add_argument('--mass-min', type=float, default=cfg['WIMP_GRID_MIN_GEV'])
    w.add_argument('--mass-max', type=float, default=cfg['WIMP_GRID_MAX_GEV'])
    w.add_argument('--n-masses', type=int, default=cfg['WIMP_GRID_POINTS'])
    w.add_argument('--mass-log', action=argparse.BooleanOptionalAction,
                   default=cfg['WIMP_GRID_LOG'])
    w.add_argument('--sigma-cm2', type=float, default=cfg['WIMP_SIGMA_CM2'],
                   help='WIMP-nucleon cross section (None = base YAML)')
    w.add_argument('--target', default=cfg['WIMP_TARGET'],
                   help="'Si' | 'Al2O3' | isotope (None = base YAML)")


def add_common_args(parser, cfg):
    """Shared scan dimensions, run parameters, and scan control."""
    parser.add_argument('--base-yaml', type=Path, default=cfg['BASE_YAML'])
    parser.add_argument('--out-root', type=Path, default=cfg['OUT_ROOT'])
    parser.add_argument('--lee-rates-hz', type=float, nargs='+',
                        default=cfg['LEE_RATES_HZ'],
                        help='Shared-LEE rates [Hz] (singles unchanged)')
    parser.add_argument('--resolutions', type=float, nargs='+',
                        default=cfg['RESOLUTIONS'],
                        help='Smearing sigma (enables smearing)')
    parser.add_argument('--resolution-mode', choices=('relative', 'absolute'),
                        default=cfg['RESOLUTION_MODE'])
    parser.add_argument('--n-events', type=int, default=cfg['N_EVENTS'])
    parser.add_argument('--event-length-sec', type=float,
                        default=cfg['EVENT_LENGTH_SEC'])
    parser.add_argument('--fs', type=float, default=cfg['FS'])
    parser.add_argument('--noise-seed', type=int, default=cfg['NOISE_SEED'])
    parser.add_argument('--dpdi-poles', type=int, default=cfg['DPDI_POLES'])
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--jobs', type=int, default=cfg['JOBS'],
                        help='Parallel runs (memory grows with job count)')
    parser.add_argument('--dry-run', action=argparse.BooleanOptionalAction,
                        default=cfg['DRY_RUN'])
    parser.add_argument('--overwrite', action=argparse.BooleanOptionalAction,
                        default=cfg['OVERWRITE'],
                        help='Re-run points that already have output')


def finish_args(args):
    """Resolve paths and validate the shared options."""
    args.base_yaml = args.base_yaml.resolve()
    args.out_root = args.out_root.resolve()
    if args.n_events < 1 or args.event_length_sec <= 0 or args.jobs < 1:
        raise SystemExit('--n-events, --event-length-sec, --jobs must be '
                         'positive')
    if (args.spectrum == 'wimp' and args.sigma_cm2 is not None
            and args.sigma_cm2 <= 0):
        raise SystemExit('--sigma-cm2 must be positive')
    if not args.base_yaml.is_file():
        raise SystemExit(f'base YAML not found: {args.base_yaml}')
    return args


def build_values(args):
    """Scan-axis values: energies [eV] or masses [GeV]."""
    if args.spectrum == 'mono':
        values = (args.energies_ev if args.energies_ev else
                  make_grid(args.energy_min, args.energy_max,
                            args.n_energies, args.energy_log))
    else:
        values = (args.masses_gev if args.masses_gev else
                  make_grid(args.mass_min, args.mass_max,
                            args.n_masses, args.mass_log))
    values = [float(v) for v in values]
    if any(v <= 0 for v in values):
        raise SystemExit(f'{args.spectrum} scan values must be positive')
    return values


def value_dir(args, value):
    return f'{args.spectrum}_{dir_label(value)}{SPECTRUM_INFO[args.spectrum]["unit"]}'


def note_unused_axis_args(args, cfg):
    """Note axis options given for the other spectrum (CONFIG defaults in
    cfg are not reported)."""
    if args.spectrum == 'mono':
        candidates = (('--masses-gev', args.masses_gev, 'WIMP_MASSES_GEV'),
                      ('--sigma-cm2', args.sigma_cm2, 'WIMP_SIGMA_CM2'),
                      ('--target', args.target, 'WIMP_TARGET'))
    else:
        candidates = (('--energies-ev', args.energies_ev, 'MONO_ENERGIES_EV'),)
    unused = [flag for flag, value, key in candidates
              if value is not None and value != cfg[key]]
    if unused:
        print(f'NOTE: {", ".join(unused)} ignored for a {args.spectrum} scan')


# --------------------------------------------------------------------------
# scan definition
# --------------------------------------------------------------------------

def iter_combos(args, values, **dims):
    """Cartesian product of the named scan dimensions and the axis values.

    Each dimension is a list, or None (one point, value None). Yields combo
    dicts holding every dimension plus resolution_mode and value; the
    standard dimensions lee_rate_hz and resolution are always included.
    """
    dims = dict(dims, lee_rate_hz=args.lee_rates_hz,
                resolution=args.resolutions)
    names = list(dims)
    for point in itertools.product(*(dims[n] or [None] for n in names),
                                   values):
        combo = dict(zip(names, point[:-1]))
        combo.update(resolution_mode=args.resolution_mode, value=point[-1])
        yield combo


def run_dir_for(args, label, value):
    """(task label, absolute run directory) for a param-set label + value."""
    vdir = value_dir(args, value)
    return f'{label}/{vdir}', (args.out_root / label / vdir).resolve()


def base_params(args, combo):
    """params.json fields shared by every scan (drivers add their own)."""
    params = {
        'scan': args.spectrum,
        SPECTRUM_INFO[args.spectrum]['value_key']: combo['value'],
        'lee_rate_hz': combo['lee_rate_hz'],
        'resolution': combo['resolution'],
        'resolution_mode': (args.resolution_mode
                            if combo['resolution'] is not None else None),
        'n_events': args.n_events,
        'event_length_sec': args.event_length_sec,
        'base_yaml': str(args.base_yaml),
    }
    if args.spectrum == 'wimp':
        params.update(sigma_cm2=args.sigma_cm2, target=args.target)
    return params


def common_generator_flags(args):
    """Generator CLI flags that every scan passes through unchanged."""
    cmd = []
    if args.fs is not None:
        cmd += ['--fs', fmt_num(args.fs)]
    if args.noise_seed is not None:
        cmd += ['--noise-seed', str(args.noise_seed)]
    if args.dpdi_poles is not None:
        cmd += ['--dpdi-poles', str(args.dpdi_poles)]
    return cmd


def check_unique(tasks):
    labels = [t[0] for t in tasks]
    dups = sorted({l for l in labels if labels.count(l) > 1})
    if dups:
        raise SystemExit('labels collide into the same output folder: '
                         + ', '.join(dups)
                         + ' (use distinct values)')


# --------------------------------------------------------------------------
# execution
# --------------------------------------------------------------------------

def run_task(task):
    """Write params (+ run YAML), run the generator; returns (label, rc)."""
    label, cmd, run_dir, params, config = task
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        if config is not None:
            (run_dir / 'run_config.yaml').write_text(
                yaml.safe_dump(config, sort_keys=False))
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


def execute(args, tasks, manifest):
    """Skip/resume, dry run, parallel execution, and manifest bookkeeping."""
    manifest['runs'] = []
    to_run = []
    for task in tasks:
        label, cmd, run_dir, params, _config = task
        entry = dict(params, label=label, command=shlex.join(cmd))
        if already_started(run_dir) and not args.overwrite:
            entry['status'] = 'skipped'
            print(f'  SKIP {label} (output exists; --overwrite to re-run)')
        else:
            entry['status'] = 'pending'
            to_run.append(task)
        manifest['runs'].append(entry)

    if args.dry_run:
        for label, cmd, *_ in tasks:
            print(f'\n[{label}]\n  {shlex.join(cmd)}')
        print(f'\nDRY RUN: {len(tasks)} command(s) shown, nothing executed')
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_root / 'scan_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    by_label = {e['label']: e for e in manifest['runs']}

    failures = []
    if to_run:
        print(f'\nRunning {len(to_run)} run(s) with --jobs {args.jobs}...')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_task, t) for t in to_run]
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            label, rc = fut.result()
            ok = rc == 0
            print(f'  [{i}/{len(to_run)}] {label}: '
                  f'{"ok" if ok else f"FAILED (exit {rc})"}')
            by_label[label]['status'] = 'done' if ok else f'failed (exit {rc})'
            if not ok:
                failures.append(label)

    manifest['finished'] = datetime.datetime.now().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'\nDone: {len(to_run) - len(failures)} completed, '
          f'{len(tasks) - len(to_run)} skipped, {len(failures)} failed')
    if failures:
        print('Failed runs (see generator.log):\n  ' + '\n  '.join(failures))
        sys.exit(1)


def summarize_and_execute(args, *, detector, generator, values, tasks,
                          dimensions):
    """Print the scan summary, build the manifest, and execute the tasks.

    dimensions: ordered (manifest_key, values, summary_label) tuples for the
    driver-specific scan dimensions; LEE rates and resolutions are added.
    """
    info = SPECTRUM_INFO[args.spectrum]
    dimensions = list(dimensions) + [
        ('lee_rates_hz', args.lee_rates_hz, 'LEE rate(s)'),
        ('resolutions', args.resolutions, 'resolution(s)'),
    ]
    sizes = ' x '.join(f'{count(v)} {lbl}' for _, v, lbl in dimensions)
    print(f'{detector} {args.spectrum} scan: {sizes} x {len(values)} '
          f'{info["axis"]} point(s) = {len(tasks)} run(s) under '
          f'{args.out_root}')
    print(f'Base YAML: {args.base_yaml}')

    scan_dimensions = {key: v for key, v, _ in dimensions}
    scan_dimensions.update(
        resolution_mode=args.resolution_mode if args.resolutions else None,
        values=values, value_unit=info['unit'])
    if args.spectrum == 'wimp':
        scan_dimensions.update(sigma_cm2=args.sigma_cm2, target=args.target)
    manifest = {
        'scan': args.spectrum, 'detector': detector,
        'created': datetime.datetime.now().isoformat(),
        'base_yaml': str(args.base_yaml), 'generator': str(generator),
        'n_events': args.n_events, 'event_length_sec': args.event_length_sec,
        'scan_dimensions': scan_dimensions,
    }
    execute(args, tasks, manifest)


def check_generator(path):
    if not Path(path).is_file():
        raise SystemExit(f'generator script not found: {path}')


def run_main(main):
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted; completed runs are kept (rerun the same '
              'command to resume)')
        sys.exit(130)
