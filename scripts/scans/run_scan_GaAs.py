#!/usr/bin/env python3
"""
Signal scan driver for scripts/gaas_ppd_trace_generation.py (GaAs + PPDs).

Simulates mono-energetic peaks (axis: energy [eV]) or a WIMP spectrum
(axis: mass [GeV]), crossed with these scan dimensions:

    scan dimension               CONFIG constant   CLI flag
    ---------------------------  ----------------  -----------------
    light yield [photons/keV]    LIGHT_YIELDS      --light-yields
    GaAs shared LEE rate [Hz]    LEE_RATES_HZ      --lee-rates-hz
    energy resolutions           RESOLUTIONS       --resolutions

How scan values reach the generator: it takes physics only from its YAML,
so each run gets its own copy of the base YAML (run_config.yaml in the run
folder) with the scan values written in. The base YAML is never modified.
Each run uses fixed timing: exactly N_EVENTS traces with one pulse each.

Output layout:
<out-root>/
    scan_manifest.json
    <paramset-label>/                     e.g. ly_100__lee_0.05Hz__res_0.02frac
        mono_<E>eV/  or  wimp_<M>GeV/
            params.json  run_config.yaml  generator.log  continuous_I9_.../

Shared plumbing (CLI, grids, execution, manifest): scan_common.py.
Sibling driver: run_scan_Al2O3.py.

Examples:
  python scripts/scans/run_scan_GaAs.py --light-yields 10 30 100 --energies-ev 5900
  python scripts/scans/run_scan_GaAs.py --light-yields 50 100 --lee-rates-hz 0 0.5 \\
      --energies-ev 100 1000 5900 --jobs 2
"""

import argparse
import copy
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import scan_common as sc  # noqa: E402

GENERATOR_SCRIPT = SCRIPT_DIR.parent / 'gaas_ppd_trace_generation.py'

# ============================================================================
# SCAN CONFIGURATION (CLI flags win over these values)
# ============================================================================

SPECTRUM = 'mono'                # 'mono' (axis: eV) | 'wimp' (axis: GeV)

# --- mono axis [eV]: explicit list, or None to use the grid ---
MONO_ENERGIES_EV = [5900.0]
MONO_GRID_MIN_EV = 100.0
MONO_GRID_MAX_EV = 10000.0
MONO_GRID_POINTS = 10
MONO_GRID_LOG = True

# --- wimp axis [GeV] ---
WIMP_MASSES_GEV = None
WIMP_GRID_MIN_GEV = 0.1
WIMP_GRID_MAX_GEV = 10.0
WIMP_GRID_POINTS = 10
WIMP_GRID_LOG = True
WIMP_SIGMA_CM2 = None            # None = keep the base YAML value
WIMP_TARGET = None               # None = keep the base YAML value

# --- scan dimensions (None = keep the base YAML value) ---
LIGHT_YIELDS = [10.0, 30.0, 100.0]   # scintillation.light_yield_per_kev
LEE_RATES_HZ = None              # detectors.gaas shared LEE (PPDs unchanged)
RESOLUTIONS = None               # smearing sigma; enables smearing
RESOLUTION_MODE = 'relative'     # 'relative' -> sigma_frac, 'absolute' -> sigma_eV

# --- run parameters ---
BASE_YAML = sc.REPO_ROOT / 'inputs' / 'run_config_GaAs.yaml'
N_EVENTS = 1000                  # exact trace count per run
EVENT_LENGTH_SEC = 0.01
FS = None                        # None = generator default
NOISE_SEED = None
DPDI_POLES = None

# --- scan control ---
OUT_ROOT = sc.REPO_ROOT / 'outputs' / 'scan_GaAs'
JOBS = 1                         # each job loads three filter files + noise
DRY_RUN = False
OVERWRITE = False


# --------------------------------------------------------------------------
# scan definition
# --------------------------------------------------------------------------

def paramset_label(combo):
    parts = []
    if combo['light_yield'] is not None:
        parts.append(f'ly_{sc.fmt_num(combo["light_yield"])}')
    if combo['lee_rate_hz'] is not None:
        parts.append(f'lee_{sc.fmt_num(combo["lee_rate_hz"])}Hz')
    if combo['resolution'] is not None:
        parts.append(sc.resolution_label(combo['resolution'],
                                         combo['resolution_mode']))
    return '__'.join(parts) or 'base'


def absolutize_filters(config):
    """Make detector filter paths absolute so run YAMLs work from anywhere."""
    det = config.get('detectors') or {}
    blocks = [det.get('gaas') or {}] + list((det.get('ppds') or {}).values())
    for block in blocks:
        path = block.get('filter_file')
        if path and not Path(path).is_absolute():
            block['filter_file'] = str((sc.REPO_ROOT / path).resolve())


def run_config(args, base, combo):
    """Base YAML with this combo's scan values written in."""
    config = copy.deepcopy(base)
    absolutize_filters(config)

    signal = config['signal']
    signal['n_events'] = args.n_events
    if args.spectrum == 'mono':
        spectrum = {'type': 'mono', 'energy_ev': combo['value']}
    else:
        spectrum = dict(signal.get('spectrum') or {},
                        type='wimp', mass_gev=combo['value'])
        if args.sigma_cm2 is not None:
            spectrum['sigma_cm2'] = args.sigma_cm2
        if args.target is not None:
            spectrum['target'] = args.target
    signal['spectrum'] = spectrum

    if combo['light_yield'] is not None:
        config['scintillation']['light_yield_per_kev'] = combo['light_yield']
    if combo['lee_rate_hz'] is not None:
        lee = config['detectors']['gaas'].setdefault('lee_populations', {})
        lee.setdefault('shared', {})['rate_hz'] = combo['lee_rate_hz']
    if combo['resolution'] is not None:
        smear = config.get('smearing') or {}
        config['smearing'] = smear
        smear.update(enabled=True, mode=combo['resolution_mode'])
        key = ('sigma_eV' if combo['resolution_mode'] == 'absolute'
               else 'sigma_frac')
        smear[key] = combo['resolution']
        smear.setdefault('char_time_us', 10.0)
    return config


def build_command(args, combo, run_dir):
    unit = sc.SPECTRUM_INFO[args.spectrum]['unit']
    comment = (f'GaAs {args.spectrum} scan: {sc.fmt_num(combo["value"])}'
               f'{unit} [{combo["label"]}]')
    cmd = [args.python, str(GENERATOR_SCRIPT),
           '--processing-setup', str(run_dir / 'run_config.yaml'),
           '--save-path', str(run_dir),
           '--signal-n-events', str(args.n_events),
           '--event-length-sec', sc.fmt_num(args.event_length_sec),
           '--comment', comment]
    return cmd + sc.common_generator_flags(args)


def build_tasks(args, base, values):
    tasks = []
    for combo in sc.iter_combos(args, values, light_yield=args.light_yields):
        combo['label'] = paramset_label(combo)
        label, run_dir = sc.run_dir_for(args, combo['label'], combo['value'])
        params = dict(sc.base_params(args, combo),
                      light_yield_per_kev=combo['light_yield'])
        tasks.append((label, build_command(args, combo, run_dir), run_dir,
                      params, run_config(args, base, combo)))
    sc.check_unique(tasks)
    return tasks


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description='Scan GaAs+PPD runs over light yield, LEE rate, '
                    'resolution, and mono energies or WIMP masses. Defaults '
                    'come from the CONFIGURATION block in this file.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sc.add_axis_args(p, globals())
    p.add_argument('--light-yields', type=float, nargs='+',
                   default=LIGHT_YIELDS,
                   help='scintillation.light_yield_per_kev [photons/keV]')
    sc.add_common_args(p, globals())
    args = sc.finish_args(p.parse_args())
    if args.light_yields and any(ly < 0 for ly in args.light_yields):
        raise SystemExit('--light-yields must be >= 0')
    return args


def check_base_yaml(args):
    base = sc.load_base_yaml(args.base_yaml)
    for key in ('detectors', 'scintillation', 'signal'):
        if not base.get(key):
            raise SystemExit(f'{args.base_yaml}: missing {key}: section')
    if base['signal'].get('enabled') is False:
        raise SystemExit(f'{args.base_yaml}: signal is disabled')
    if 'gaas' not in base['detectors']:
        raise SystemExit(f'{args.base_yaml}: missing detectors.gaas')
    sc.note_unused_axis_args(args, globals())
    return base


def main():
    args = parse_args()
    sc.check_generator(GENERATOR_SCRIPT)
    base = check_base_yaml(args)
    values = sc.build_values(args)
    tasks = build_tasks(args, base, values)
    sc.summarize_and_execute(
        args, detector='GaAs+PPD', generator=GENERATOR_SCRIPT, values=values,
        tasks=tasks, dimensions=[
            ('light_yields_per_kev', args.light_yields, 'light yield(s)')])


if __name__ == '__main__':
    sc.run_main(main)
