"""
Signal / LEE population configuration: YAML validation, CLI-over-YAML
resolution, device and detector sections, and the per-population CLI flags.

Shared by scripts/continuous_trace_generation.py (which exposes every flag
on its CLI) and scripts/gaas_ppd_trace_generation.py (which resolves
populations from YAML only, via default_population_args()). The precedence
rules are documented in the continuous_trace_generation.py docstring.
"""

import argparse
import re

import numpy as np

from pytessim.core.spectra import SPECTRUM_PARAMS, SPECTRUM_TYPES, make_sampler
from pytessim.core.tracegen import _validate_finite_number

CHANNEL_NAME_RE = re.compile(r'^channel_\d\d$')

# YAML keys accepted by each population section.
SIGNAL_YAML_FIELDS = {'enabled', 'spectrum', 'rate_hz', 'exposure_kg_day',
                      'collection_efficiency', 'seed', 'n_events',
                      'onset_fraction'}
POPULATION_YAML_FIELDS = {'rate_hz', 'spectrum', 'exposure_kg_day', 'seed'}
DEVICE_YAML_FIELDS = {'geometry', 'size_x_mm', 'size_y_mm', 'size_z_mm'}

# All spectrum parameter names valid anywhere in a YAML spectrum block
# (make_sampler rejects keys that do not belong to the active type only if
# they belong to no type; parameters of other types are ignored so a CLI
# type switch can override a stale YAML block).
SPECTRUM_YAML_KEYS = {'type'}
for _params in SPECTRUM_PARAMS.values():
    SPECTRUM_YAML_KEYS.update(_params)

# (CLI suffix, YAML spectrum key, arg type) for the per-population spectrum
# override flags. CLI dest is f'{prefix}_{cli_suffix}'.
SPECTRUM_CLI_PARAMS = [
    ('spectrum-type', 'type', str),
    ('energy-min-ev', 'energy_min_ev', float),
    ('energy-max-ev', 'energy_max_ev', float),
    ('energy-ev', 'energy_ev', float),
    ('power-law-index', 'power_law_index', float),
    ('exp-scale-ev', 'scale_ev', float),
    ('mass-gev', 'mass_gev', float),
    ('sigma-cm2', 'sigma_cm2', float),
    ('target', 'target', str),
    ('file', 'file', str),
]

# Population CLI prefixes, in draw order.
POPULATION_PREFIXES = ('signal', 'lee_shared', 'lee_single_00', 'lee_single_01')


def _validate_seed(name, seed):
    if seed is None:
        return None
    if (not isinstance(seed, (int, np.integer))
            or isinstance(seed, (bool, np.bool_)) or seed < 0):
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(seed)


def _validate_spectrum_block(spec, label):
    """Validate the YAML-level shape of one spectrum block."""
    if not isinstance(spec, dict):
        raise ValueError(f'{label}: spectrum must be a mapping')
    unknown = set(spec) - SPECTRUM_YAML_KEYS
    if unknown:
        raise ValueError(
            f'{label}: unknown spectrum parameter(s): '
            + ', '.join(sorted(str(key) for key in unknown))
        )


def _merge_cli_spectrum(args, prefix, yaml_spec, label):
    """
    Merge a population's YAML spectrum block with its CLI overrides.

    Per-parameter precedence: any explicitly passed --{prefix}-* spectrum
    value overrides the YAML counterpart; the type can be switched on the
    CLI as well. Returns the merged spec dict (possibly empty).
    """
    spec = {}
    if yaml_spec is not None:
        _validate_spectrum_block(yaml_spec, label)
        spec.update(yaml_spec)
    for cli_suffix, yaml_key, _arg_type in SPECTRUM_CLI_PARAMS:
        value = getattr(args, f'{prefix}_{cli_suffix.replace("-", "_")}', None)
        if value is not None:
            spec[yaml_key] = value
    return spec


def _resolve_rate(rate_hz, exposure_kg_day, total_rate_kg_day, spectrum_type,
                  label, run_seconds):
    """
    Resolve a population's event rate.

    An explicit rate_hz always wins (CLI over YAML); exposure_kg_day is
    only consulted when rate_hz is null, and only wimp/custom spectra
    carry an intrinsic rate. Analytic spectrum types require an explicit
    rate_hz.
    """
    if rate_hz is not None:
        rate_hz = _validate_finite_number(f'{label}: rate_hz', rate_hz)
        if rate_hz < 0:
            raise ValueError(f'{label}: rate_hz must be nonnegative')
        return rate_hz, False

    if total_rate_kg_day is None:
        raise ValueError(
            f'{label}: rate_hz is required for spectrum type '
            f'{spectrum_type!r} (it carries no intrinsic rate; wimp/custom '
            f'spectra may instead set exposure_kg_day and leave rate_hz null)'
        )
    if exposure_kg_day is None:
        raise ValueError(
            f'{label}: exposure_kg_day is required when rate_hz is null for '
            f'a wimp/custom spectrum'
        )
    exposure_kg_day = _validate_finite_number(
        f'{label}: exposure_kg_day', exposure_kg_day, strictly_positive=True
    )
    rate_hz = total_rate_kg_day * exposure_kg_day / run_seconds
    print(
        f'  {label}: rate_hz derived from exposure: '
        f'{total_rate_kg_day:.6g} events/kg/day x {exposure_kg_day:.6g} '
        f'kg*day / {run_seconds:g} s = {rate_hz:.6g} Hz'
    )
    return rate_hz, True


def _cli_flags_given(args, prefix, extra_dests=()):
    dests = [f'{prefix}_{suffix.replace("-", "_")}'
             for suffix, _key, _t in SPECTRUM_CLI_PARAMS]
    dests += [f'{prefix}_rate_hz', f'{prefix}_seed', f'{prefix}_exposure_kg_day']
    dests += list(extra_dests)
    return any(getattr(args, dest, None) is not None for dest in dests)


def resolve_signal_settings(args, yaml_config, n_channels, run_seconds):
    """
    Resolve the signal population from YAML + CLI.

    Returns None when the signal is disabled, else a dict with keys
    'label', 'population', 'channels', 'rate_hz', 'seed', 'rng', 'sampler',
    'collection_efficiency', 'total_rate_kg_day', 'exposure_kg_day',
    'spectrum_spec', plus the timing keys 'timing' ('poisson' | 'fixed'),
    'n_events', and 'onset_fraction'. In fixed timing (n_events set) the
    trace count is exact -- one pulse per trace at a shared onset -- and
    'rate_hz' is None.
    """
    section = yaml_config.get('signal') or {}
    if not isinstance(section, dict):
        raise ValueError("The processing YAML 'signal' section must be a mapping")
    unknown = set(section) - SIGNAL_YAML_FIELDS
    if unknown:
        raise ValueError(
            'Unknown signal YAML parameter(s): ' + ', '.join(sorted(unknown))
        )
    if 'enabled' in section and not isinstance(section['enabled'], bool):
        raise ValueError('signal.enabled must be true or false')

    cli_enabled = getattr(args, 'enable_signal', None)
    if cli_enabled is not None:
        enabled = cli_enabled
    else:
        enabled = bool(section) and section.get('enabled', True)

    # Provided values are validated even when disabled (strictness parity
    # with resolve_smearing_settings); completeness is required only when
    # enabled.
    spectrum_spec = _merge_cli_spectrum(
        args, 'signal', section.get('spectrum'), 'signal'
    )
    rate_hz = (args.signal_rate_hz if args.signal_rate_hz is not None
               else section.get('rate_hz'))
    exposure_kg_day = (args.signal_exposure_kg_day
                       if args.signal_exposure_kg_day is not None
                       else section.get('exposure_kg_day'))
    seed = _validate_seed(
        'signal: seed',
        args.signal_seed if args.signal_seed is not None else section.get('seed'),
    )
    collection = (args.signal_collection_efficiency
                  if args.signal_collection_efficiency is not None
                  else section.get('collection_efficiency'))

    # Fixed timing: exact event count, one pulse per trace at a shared
    # onset (mutually exclusive with a rate; --time/--max-events conflicts
    # are rejected in main, before run_seconds is known).
    n_events = (args.signal_n_events if args.signal_n_events is not None
                else section.get('n_events'))
    if n_events is not None:
        if (not isinstance(n_events, (int, np.integer))
                or isinstance(n_events, (bool, np.bool_)) or n_events < 1):
            raise ValueError('signal: n_events must be a positive integer')
        n_events = int(n_events)
    onset_fraction = (args.signal_onset_fraction
                      if args.signal_onset_fraction is not None
                      else section.get('onset_fraction'))
    if onset_fraction is not None:
        onset_fraction = _validate_finite_number(
            'signal: onset_fraction', onset_fraction
        )
        if not 0.0 <= onset_fraction < 1.0:
            raise ValueError(
                f'signal: onset_fraction must be in [0, 1), got '
                f'{onset_fraction!r}'
            )
    if n_events is not None and onset_fraction is None:
        onset_fraction = 0.5  # documented default: mid-trace
    if n_events is not None and (rate_hz is not None
                                 or exposure_kg_day is not None):
        # Dead parameters in fixed mode: the count is exact and nothing is
        # derived from a rate. Ignored (not an error) so configs that set
        # exposure_kg_day for the wimp path work unchanged with --signal-
        # n-events; genuine count-source ambiguity (--time vs n_events)
        # remains a hard error in main.
        print(
            'NOTE: signal rate_hz/exposure_kg_day are ignored in fixed '
            'timing (signal.n_events set): the event count is exact and '
            'one pulse is placed per trace'
        )

    cli_given = _cli_flags_given(
        args, 'signal',
        ['enable_signal', 'signal_n_events', 'signal_onset_fraction'],
    )
    if not enabled:
        if cli_given and cli_enabled is None:
            print(
                'NOTE: --signal-* parameters were given but the signal '
                'population is not enabled; pass --enable-signal to activate '
                'it (parameters alone never enable a population)'
            )
        if n_events is not None:
            raise ValueError(
                'signal: n_events was set but the signal population is '
                'disabled; the fixed trace count requires signal pulses'
            )
        return None

    if not spectrum_spec:
        raise ValueError('signal: a spectrum definition is required')
    sampler, total_rate_kg_day = make_sampler(spectrum_spec, 'signal')
    spectrum_type = spectrum_spec.get('type')
    if n_events is not None:
        rate_hz = None
        rate_derived = False
    else:
        rate_hz, rate_derived = _resolve_rate(
            rate_hz, exposure_kg_day, total_rate_kg_day, spectrum_type,
            'signal', run_seconds
        )

    if collection is None:
        collection = [1.0 / n_channels] * n_channels
    collection = [float(value) for value in collection]
    if len(collection) != n_channels:
        raise ValueError(
            f'signal: collection_efficiency must have one entry per channel '
            f'({n_channels}), got {len(collection)}'
        )
    for value in collection:
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(
                'signal: collection_efficiency entries must be in [0, 1]'
            )
    if abs(sum(collection) - 1.0) > 1e-6:
        raise ValueError(
            f'signal: collection_efficiency must sum to 1, got {sum(collection)}'
        )

    return {
        'label': 'signal',
        'population': 'signal',
        'channels': list(range(n_channels)),
        'rate_hz': float(rate_hz) if rate_hz is not None else None,
        'seed': seed,
        'rng': np.random.default_rng(seed),
        'sampler': sampler,
        'collection_efficiency': collection,
        'total_rate_kg_day': total_rate_kg_day,
        'exposure_kg_day': exposure_kg_day,
        'spectrum_spec': spectrum_spec,
        'rate_derived': rate_derived,
        'timing': 'fixed' if n_events is not None else 'poisson',
        'n_events': n_events,
        'onset_fraction': onset_fraction if n_events is not None else None,
    }


def _validate_population_section(section, label, allowed_fields):
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ValueError(f'The processing YAML {label!r} section must be a mapping')
    unknown = set(section) - allowed_fields
    if unknown:
        raise ValueError(
            f'Unknown {label} YAML parameter(s): ' + ', '.join(sorted(unknown))
        )
    return section


def resolve_lee_populations(args, yaml_config, n_channels, run_seconds,
                            filter_shared_rate_hz):
    """
    Resolve the LEE populations (shared + per-channel singles).

    Returns (shared_pop_or_None, single_pops) where single_pops is a list
    ordered by channel index. Population dicts carry the same keys as the
    signal population; the shared population instead has per-channel
    'samplers' ({channel_idx: callable}) and draws independent energies
    per channel with identical onsets.
    """
    if 'salting' in yaml_config and yaml_config['salting'] is not None:
        raise ValueError(
            "The processing YAML 'salting:' section belongs to the legacy "
            'salting workflow and is not supported by '
            'continuous_trace_generation; use lee_populations instead'
        )
    if ('lee' in yaml_config and yaml_config['lee'] is not None
            and 'lee_populations' not in yaml_config):
        print(
            "NOTE: the flat 'lee:' section belongs to "
            'herm_trace_generation and is ignored here; LEE for this script '
            "is configured with 'lee_populations:'"
        )

    section = yaml_config.get('lee_populations') or {}
    if not isinstance(section, dict):
        raise ValueError(
            "The processing YAML 'lee_populations' section must be a mapping"
        )
    unknown = set(section) - {'shared', 'singles'}
    if unknown:
        raise ValueError(
            "Unknown 'lee_populations' YAML key(s): "
            + ', '.join(sorted(unknown))
        )

    channel_names = [f'channel_{i:02d}' for i in range(n_channels)]

    shared_pop = _resolve_shared_lee(
        args, section.get('shared'), channel_names, n_channels, run_seconds,
        filter_shared_rate_hz,
    )
    single_pops = _resolve_single_lees(
        args, section.get('singles'), channel_names, n_channels, run_seconds,
    )
    return shared_pop, single_pops


def _resolve_shared_lee(args, shared_cfg, channel_names, n_channels,
                        run_seconds, filter_shared_rate_hz):
    label = 'lee_populations.shared'
    shared_cfg = _validate_population_section(
        shared_cfg, label, POPULATION_YAML_FIELDS
    )
    cli_enabled = getattr(args, 'enable_lee_shared', None)
    if cli_enabled is not None:
        enabled = cli_enabled
    else:
        enabled = shared_cfg is not None and bool(shared_cfg)

    # CLI spectrum parameters for the shared population apply to both
    # channels and replace per-channel YAML blocks.
    cli_spec = {}
    for cli_suffix, yaml_key, _arg_type in SPECTRUM_CLI_PARAMS:
        value = getattr(args, f'lee_shared_{cli_suffix.replace("-", "_")}', None)
        if value is not None:
            cli_spec[yaml_key] = value

    per_channel_specs = None
    single_spec = None
    yaml_spectrum = (shared_cfg or {}).get('spectrum')
    if yaml_spectrum is not None:
        if not isinstance(yaml_spectrum, dict):
            raise ValueError(f'{label}: spectrum must be a mapping')
        if 'channels' in yaml_spectrum:
            if set(yaml_spectrum) - {'channels'}:
                raise ValueError(
                    f'{label}: a spectrum with per-channel blocks must '
                    f'contain only the key \'channels\''
                )
            channels_map = yaml_spectrum['channels']
            if not isinstance(channels_map, dict):
                raise ValueError(
                    f'{label}: spectrum.channels must be a mapping'
                )
            unknown_channels = set(channels_map) - set(channel_names)
            if unknown_channels:
                raise ValueError(
                    f'{label}: unknown channel name(s) in spectrum.channels: '
                    + ', '.join(sorted(unknown_channels))
                    + f'; valid names: {", ".join(channel_names)}'
                )
            per_channel_specs = {
                name: (spec or {}) for name, spec in channels_map.items()
            }
            for name, spec in per_channel_specs.items():
                _validate_spectrum_block(spec, f'{label}.spectrum.{name}')
        else:
            _validate_spectrum_block(yaml_spectrum, f'{label}.spectrum')
            single_spec = yaml_spectrum

    cli_given = _cli_flags_given(args, 'lee_shared', ['enable_lee_shared'])
    if not enabled:
        if cli_given and cli_enabled is None:
            print(
                'NOTE: --lee-shared-* parameters were given but the shared '
                'LEE population is not enabled; pass --enable-lee-shared to '
                'activate it (parameters alone never enable a population)'
            )
        return None

    if n_channels != 2:
        raise ValueError(
            f'{label}: shared LEE is coincident in both channels and '
            f'requires a 2-channel device (this filter file has '
            f'{n_channels} channel(s))'
        )
    if cli_spec:
        single_spec = cli_spec
        per_channel_specs = None
    if per_channel_specs is None and single_spec is None:
        raise ValueError(f'{label}: a spectrum definition is required')

    if per_channel_specs is not None:
        specs = {
            channel_names.index(name): spec
            for name, spec in per_channel_specs.items()
        }
    else:
        specs = {idx: dict(single_spec) for idx in range(n_channels)}

    samplers = {}
    total_rate_kg_day = None
    for idx in sorted(specs):
        spec = specs[idx]
        if not spec:
            raise ValueError(
                f'{label}: channel {channel_names[idx]} has no spectrum '
                f'definition'
            )
        samplers[idx], ch_total = make_sampler(
            spec, f'{label} ({channel_names[idx]})'
        )
        if total_rate_kg_day is None:
            total_rate_kg_day = ch_total

    rate_hz = (args.lee_shared_rate_hz if args.lee_shared_rate_hz is not None
               else (shared_cfg or {}).get('rate_hz'))
    if rate_hz is None and filter_shared_rate_hz is not None:
        rate_hz = filter_shared_rate_hz
        print(
            f'  {label}: rate_hz not set; using the filter-file attribute '
            f'shared_lee_rate_hz = {filter_shared_rate_hz:g} Hz'
        )
    exposure_kg_day = (args.lee_shared_exposure_kg_day
                       if args.lee_shared_exposure_kg_day is not None
                       else (shared_cfg or {}).get('exposure_kg_day'))
    spectrum_type = (single_spec or next(iter(specs.values()), {})).get('type')
    rate_hz, rate_derived = _resolve_rate(
        rate_hz, exposure_kg_day, total_rate_kg_day, spectrum_type, label,
        run_seconds,
    )
    seed = _validate_seed(
        f'{label}: seed',
        args.lee_shared_seed if args.lee_shared_seed is not None
        else (shared_cfg or {}).get('seed'),
    )

    return {
        'label': label,
        'population': 'lee_shared',
        'channels': list(range(n_channels)),
        'rate_hz': float(rate_hz),
        'seed': seed,
        'rng': np.random.default_rng(seed),
        'samplers': samplers,
        'total_rate_kg_day': total_rate_kg_day,
        'exposure_kg_day': exposure_kg_day,
        'spectrum_spec': next(iter(specs.values())),
        'rate_derived': rate_derived,
    }


def _resolve_single_lees(args, singles_cfg, channel_names, n_channels,
                         run_seconds):
    label_root = 'lee_populations.singles'
    singles_cfg = _validate_population_section(
        singles_cfg, label_root, set(channel_names)
    )
    unknown = set(singles_cfg) - set(channel_names)
    if unknown:
        raise ValueError(
            f'{label_root}: unknown channel name(s): '
            + ', '.join(sorted(unknown))
            + f'; valid names: {", ".join(channel_names)}'
        )

    single_pops = []
    for channel_idx, channel_name in enumerate(channel_names):
        label = f'{label_root}.{channel_name}'
        prefix = f'lee_single_{channel_idx:02d}'
        channel_cfg = _validate_population_section(
            singles_cfg.get(channel_name), label, POPULATION_YAML_FIELDS
        )
        cli_enabled = getattr(args, f'enable_{prefix}', None)
        if cli_enabled is not None:
            enabled = cli_enabled
        else:
            enabled = channel_cfg is not None and bool(channel_cfg)

        spectrum_spec = _merge_cli_spectrum(
            args, prefix,
            (channel_cfg or {}).get('spectrum'), label,
        )
        rate_hz = (getattr(args, f'{prefix}_rate_hz')
                   if getattr(args, f'{prefix}_rate_hz') is not None
                   else (channel_cfg or {}).get('rate_hz'))
        exposure_kg_day = (getattr(args, f'{prefix}_exposure_kg_day')
                           if getattr(args, f'{prefix}_exposure_kg_day') is not None
                           else (channel_cfg or {}).get('exposure_kg_day'))
        seed = _validate_seed(
            f'{label}: seed',
            getattr(args, f'{prefix}_seed')
            if getattr(args, f'{prefix}_seed') is not None
            else (channel_cfg or {}).get('seed'),
        )

        cli_given = _cli_flags_given(args, prefix, [f'enable_{prefix}'])
        if not enabled:
            if cli_given and cli_enabled is None:
                print(
                    f'NOTE: --{prefix.replace("_", "-")}-* parameters were '
                    f'given but the single-channel LEE population for '
                    f'{channel_name} is not enabled; pass '
                    f'--enable-{prefix.replace("_", "-")} to activate it '
                    f'(parameters alone never enable a population)'
                )
            continue

        if not spectrum_spec:
            raise ValueError(f'{label}: a spectrum definition is required')
        sampler, total_rate_kg_day = make_sampler(spectrum_spec, label)
        spectrum_type = spectrum_spec.get('type')
        rate_hz, rate_derived = _resolve_rate(
            rate_hz, exposure_kg_day, total_rate_kg_day, spectrum_type,
            label, run_seconds,
        )

        single_pops.append({
            'label': label,
            'population': 'lee_single',
            'channel_idx': channel_idx,
            'channels': [channel_idx],
            'rate_hz': float(rate_hz),
            'seed': seed,
            'rng': np.random.default_rng(seed),
            'sampler': sampler,
            'total_rate_kg_day': total_rate_kg_day,
            'exposure_kg_day': exposure_kg_day,
            'spectrum_spec': spectrum_spec,
            'rate_derived': rate_derived,
        })
    return single_pops


def resolve_device(yaml_config):
    """
    Resolve the optional ``device:`` section (truth positions only).

    Returns None when absent, else a dict with keys 'geometry',
    'size_x_mm', 'size_y_mm', 'size_z_mm', and 'size_xyz_mm'.
    """
    section = yaml_config.get('device')
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ValueError("The processing YAML 'device' section must be a mapping")
    unknown = set(section) - DEVICE_YAML_FIELDS
    if unknown:
        raise ValueError(
            'Unknown device YAML parameter(s): ' + ', '.join(sorted(unknown))
        )
    geometry = section.get('geometry', 'cuboid')
    if geometry != 'cuboid':
        raise ValueError(
            f"device.geometry must be 'cuboid', got {geometry!r}"
        )
    sizes = {}
    for axis in ('x', 'y', 'z'):
        name = f'size_{axis}_mm'
        if section.get(name) is None:
            raise ValueError(f'device.{name} is required')
        sizes[name] = _validate_finite_number(
            f'device.{name}', section[name], strictly_positive=True
        )
    device = {'geometry': 'cuboid'}
    device.update(sizes)
    device['size_xyz_mm'] = [sizes['size_x_mm'], sizes['size_y_mm'],
                             sizes['size_z_mm']]
    return device


DETECTOR_YAML_FIELDS = {'filter_file', 'size_x_mm', 'size_y_mm',
                        'size_z_mm', 'lee_populations'}


def normalize_detector_config(yaml_config, cli_filter_file):
    """
    Flatten an optional ``detectors:`` block (same layout as
    inputs/run_config_GaAs.yaml) into the flat schema used below.

    ``detectors`` must hold exactly one substrate, e.g.
    ``detectors: {al2o3: {filter_file, size_x_mm, size_y_mm, size_z_mm,
    lee_populations}}``. Its geometry becomes the ``device:`` section
    (cuboid, truth positions only) and its ``lee_populations`` the
    top-level section; these may then not also appear at the top level.
    The CLI --filter-file wins over ``filter_file``.

    Returns (flat_yaml_config, filter_file).
    """
    section = yaml_config.get('detectors')
    if section is None:
        if cli_filter_file is None:
            raise ValueError(
                '--filter-file is required when the YAML has no '
                'detectors.<name>.filter_file'
            )
        return yaml_config, cli_filter_file
    if not isinstance(section, dict) or len(section) != 1:
        raise ValueError(
            'detectors must be a mapping with exactly one substrate '
            '(e.g. al2o3: or si:); use gaas_ppd_trace_generation.py for '
            'multi-device setups'
        )
    (name, det), = section.items()
    if not isinstance(det, dict):
        raise ValueError(f'detectors.{name} must be a mapping')
    unknown = set(det) - DETECTOR_YAML_FIELDS
    if unknown:
        raise ValueError(
            f'Unknown detectors.{name} key(s): ' + ', '.join(sorted(unknown))
        )
    flat = {k: v for k, v in yaml_config.items() if k != 'detectors'}
    for key in ('device', 'lee_populations'):
        if key in flat and (key == 'device' or 'lee_populations' in det):
            raise ValueError(
                f"top-level '{key}:' conflicts with detectors.{name}; "
                f'configure it inside detectors.{name}'
            )
    sizes = {k: det[k] for k in ('size_x_mm', 'size_y_mm', 'size_z_mm')
             if k in det}
    if sizes:
        flat['device'] = {'geometry': 'cuboid', **sizes}
    if 'lee_populations' in det:
        flat['lee_populations'] = det['lee_populations']
    filter_file = (cli_filter_file if cli_filter_file is not None
                   else det.get('filter_file'))
    if filter_file is None:
        raise ValueError(
            f'detectors.{name}.filter_file (or --filter-file) is required'
        )
    return flat, filter_file


def add_population_args(parser):
    """Add the --enable/--disable, rate, seed, exposure, and spectrum flags
    for every population in POPULATION_PREFIXES."""
    for prefix in POPULATION_PREFIXES:
        dash_prefix = prefix.replace('_', '-')

        if prefix == 'signal':
            toggle_help = 'spectrum-sampled signal events'
        elif prefix == 'lee_shared':
            toggle_help = 'LEE events coincident in both channels'
        else:
            channel_idx = prefix.rsplit('_', 1)[1]
            toggle_help = f'single-channel LEE in channel_{channel_idx}'

        toggle = parser.add_mutually_exclusive_group()
        toggle.add_argument(
            f'--enable-{dash_prefix}', f'--enable_{prefix}',
            dest=f'enable_{prefix}', action='store_true', default=None,
            help=f'Enable {toggle_help}')
        toggle.add_argument(
            f'--disable-{dash_prefix}', f'--disable_{prefix}',
            dest=f'enable_{prefix}', action='store_false', default=None,
            help=f'Disable {toggle_help}, including when enabled in the '
                 f'processing YAML')

        parser.add_argument(
            f'--{dash_prefix}-rate-hz', f'--{prefix}_rate_hz',
            dest=f'{prefix}_rate_hz', type=float, default=None,
            help=f'{toggle_help}: event rate [events/s] '
                 f'(overrides YAML rate_hz)')
        parser.add_argument(
            f'--{dash_prefix}-seed', f'--{prefix}_seed',
            dest=f'{prefix}_seed', type=int, default=None,
            help=f'{toggle_help}: nonnegative RNG seed '
                 f'(overrides YAML seed)')
        parser.add_argument(
            f'--{dash_prefix}-exposure-kg-day', f'--{prefix}_exposure_kg_day',
            dest=f'{prefix}_exposure_kg_day', type=float, default=None,
            help=f'{toggle_help}: physics exposure [kg*day] used only when '
                 f'rate-hz is null for wimp/custom spectra')

        for cli_suffix, yaml_key, arg_type in SPECTRUM_CLI_PARAMS:
            if cli_suffix == 'type':
                help_text = (f'{toggle_help}: spectrum type, one of '
                             f'{SPECTRUM_TYPES}')
            elif cli_suffix == 'exp-scale-ev':
                help_text = (f'{toggle_help}: exponential folding scale '
                             f'[eV] (spectrum.scale_ev)')
            else:
                help_text = f'{toggle_help}: spectrum.{yaml_key}'
            parser.add_argument(
                f'--{dash_prefix}-{cli_suffix}',
                f'--{prefix}_{cli_suffix.replace("-", "_")}',
                dest=f'{prefix}_{cli_suffix.replace("-", "_")}',
                type=arg_type, default=None,
                help=f'{help_text} (overrides YAML)')

        if prefix == 'signal':
            parser.add_argument(
                '--signal-collection-efficiency',
                '--signal_collection_efficiency',
                dest='signal_collection_efficiency', type=float, nargs='+',
                default=None,
                help='Fraction of the true event energy collected by each '
                     'channel; one entry per channel summing to 1 '
                     '(default: equal split, e.g. 0.5 0.5)')
            parser.add_argument(
                '--signal-n-events', '--signal_n_events',
                dest='signal_n_events', type=int, default=None,
                help='Fixed signal timing: generate exactly N traces, each '
                     'containing ONE signal pulse at the same onset sample '
                     '(--signal-onset-fraction); run length becomes '
                     'N x --event-length-sec, so --time is not passed. '
                     'Mutually exclusive with --time, with '
                     '--signal-rate-hz/--signal-exposure-kg-day, and with '
                     '--max-events')
            parser.add_argument(
                '--signal-onset-fraction', '--signal_onset_fraction',
                dest='signal_onset_fraction', type=float, default=None,
                help='Fixed-timing pulse onset as a fraction of the trace, '
                     'in [0, 1) (default: 0.5 = mid-trace; overrides YAML '
                     'signal.onset_fraction)')



def default_population_args(**overrides):
    """Namespace with every population flag at its default (no CLI
    overrides), so the resolvers read YAML only; ``overrides`` set attrs."""
    parser = argparse.ArgumentParser(add_help=False)
    add_population_args(parser)
    ns = parser.parse_args([])
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


def population_summary(pop):
    """JSON-friendly summary of a resolved population (for metadata)."""
    summary = {
        'rate_hz': pop.get('rate_hz'),
        'seed': pop['seed'],
        'spectrum': pop['spectrum_spec'],
        'exposure_kg_day': pop['exposure_kg_day'],
    }
    for key in ('timing', 'n_events', 'onset_fraction',
                'total_rate_kg_day'):
        if pop.get(key) is not None:
            summary[key] = pop[key]
    if pop.get('collection_efficiency') is not None:
        summary['collection_efficiency'] = pop['collection_efficiency']
    return summary
