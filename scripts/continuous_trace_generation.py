#!/usr/bin/env python3
"""
Continuous spectrum-sampled TES trace generation for phonon-recoil devices.

Generates continuous-acquisition pytesdaq HDF5 data for devices whose signal
is fully characterized by an energy spectrum — e.g. a pure silicon substrate
(1 channel) or a sapphire Al2O3 crystal (2 channels on one substrate, where
the CSD matters). Event energies are sampled directly from a physics
spectrum (wimp | mono | flat | exponential | power_law | custom), layered
with independent LEE populations, PSD/CSD noise, and optional per-channel
energy smearing. No HeRM file is required.

Relationship to the helium / HeRM pipeline
------------------------------------------
``herm_trace_generation.py`` is unchanged and still required for helium:
helium signals need HeRM's per-quanta microphysics (singlet/triplet/IR/qp
arrival structure), which a spectrum sampler cannot replace. This script
covers simple substrates (Si, Al2O3) whose response is energy-only. Both
scripts share the same infrastructure (templates, noise, smearing, truth
writers, ADC conversion) via ``pytessim.core.tracegen``. The run-config
YAMLs can be shared: this script reads the ``signal:``, ``lee_populations:``,
``smearing:``, and ``device:`` sections; the flat ``lee:`` section belongs to
herm_trace_generation and is ignored here (a note is printed when present).

Device model
------------
Signals represent energy deposited uniformly in a cuboid device volume and
collected uniformly by each channel sensor: ONE true energy per event,
split across channels by configurable collection fractions (default
0.5/0.5), with the identical onset in every channel. Response has no
position dependence; with a ``device:`` section configured, the uniform
cuboid position of each signal event is drawn and saved in the truth file
only. LEE "shared" events are coincident in both channels (identical
onsets, independent per-channel energy draws from that channel's spectrum);
"singles" fire in one channel only. Every population's rate can be set to
0 Hz, which cleanly disables it (no RNG draws are consumed).

Spectrum menu (identical for the signal and every LEE population)
-----------------------------------------------------------------
type          parameters                                   shape
power_law     energy_min_ev, energy_max_ev,                dN/dE ~ E^-alpha
              power_law_index                              on the window
mono          energy_ev                                    delta function
flat          energy_min_ev, energy_max_ev                 uniform
exponential   energy_min_ev, energy_max_ev, scale_ev       dN/dE ~ exp(-E/tau),
                                                           truncated to window
custom        file (two-column text: energy [eV],          HeRM-convention CDF
              rate [events/kg/day/eV])                     sampling
wimp          mass_gev, sigma_cm2, target,                 standard halo model
              energy_min_ev, energy_max_ev                 (native port of HeRM)

For 'wimp' and 'custom' the spectrum carries an intrinsic rate in
events/kg/day; when ``rate_hz`` is null the event rate is derived as
    rate_hz = total_rate[events/kg/day] * exposure_kg_day / run_seconds
and the derived expected event count is printed. For 'mono', 'flat',
'power_law', and 'exponential' an explicit ``rate_hz`` is required.

Deterministic signal timing (one pulse per trace)
-------------------------------------------------
Passing ``--signal-n-events N`` (or YAML ``signal.n_events``) switches the
signal from Poisson sampling to a deterministic pulse train: exactly N
traces are generated (``run_seconds = N * event_length_sec``, so ``--time``
is NOT passed) and every trace contains exactly ONE signal pulse at the
same onset sample, set by ``signal.onset_fraction`` (fraction of the trace,
default 0.5 = mid-trace; must leave the pretrigger baseline intact). In
this mode ``rate_hz``/``exposure_kg_day`` are ignored (a NOTE is printed
when set) and
``--max-events`` is rejected (the count is exact). Energies are still
sampled from the configured spectrum, smearing/positions/noise are
unchanged, and the LEE populations remain Poisson-sampled at their
configured rates — so LEE pulses sometimes overlap the signal pulse and
sometimes do not.

CLI / YAML precedence
---------------------
An explicitly passed CLI value always overrides the YAML value; anything
not passed on the CLI falls back to YAML, then to defaults. Passing
parameters alone never enables a disabled population (use --enable-*),
while --disable-* always beats a YAML ``enabled: true``. If any CLI
spectrum parameter is given for a population, those parameters override
their YAML counterparts individually (the type can be switched on the CLI
too). ``--enable-lee-shared``/``--enable-lee-single-00`` activate a
population even without a YAML section; all of its parameters must then
come from the CLI.

Reproducibility
---------------
Each population has its own seed (independent ``numpy.default_rng``): the
signal stream also draws event positions, the shared-LEE stream draws all
channel energy vectors, each single-LEE stream draws its channel. Smearing
has its own seed. Draw order per event is fixed: noise, then populations
in the order signal -> lee_shared (channel 00 energies, then channel 01)
-> singles by channel index, with smearing draws in the same order. In
fixed-timing mode (``signal.n_events``) the signal onsets are
deterministic and consume no RNG draws; the signal stream then only draws
energies (and positions). The
same seeds + config reproduce identical truth and traces. Noise is drawn
from ``pytessim``'s Noise_Factory, which uses NumPy's global RNG;
``--noise-seed`` seeds that global RNG (other libraries could consume
global draws, so seed only the population streams for strict
reproducibility of pulse content).

Truth sidecar
-------------
``<save-path>/salting/event_truth.hdf5`` records one row per injected
pulse: population ('signal' | 'lee_shared' | 'lee_single'), channel,
onset sample (before template pretrigger subtraction), raw and smeared
energies, and (with a ``device:`` section) the signal event position in
the cuboid. A zero-pulse run still creates a valid empty truth file.

Example
-------
    python scripts/continuous_trace_generation.py \\
        --filter-file inputs/al2o3_filter.hdf5 \\
        --processing-setup inputs/run_config_Al2O3.yaml \\
        --save-path ./outputs --time 600 \\
        --signal-spectrum-type mono --signal-energy-ev 100 --signal-rate-hz 0.1

Fixed timing (100k single-pulse traces, 10 ms each, LEE still stochastic):

    python scripts/continuous_trace_generation.py \\
        --filter-file inputs/al2o3_filter.hdf5 \\
        --processing-setup inputs/run_config_Al2O3.yaml \\
        --save-path ./outputs \\
        --signal-n-events 100000 --event-length-sec 0.01

See ``inputs/run_config_Al2O3.yaml`` (2-channel Al2O3) and
``inputs/run_config_Si.yaml`` (1-channel Si) for the fully annotated
configuration schema.
"""

import argparse
import datetime as dt
import json
import os
import re

import h5py
import numpy as np
from detprocess import FilterData
from pytesdaq.io import H5Writer
from tqdm import tqdm

from pytessim import Noise_Factory
from pytessim.utils import gen_metadata, time_to_string, string_to_time, load_yaml_config
from pytessim.core.tracegen import (
    SMEARING_MODES, ChannelSmearer, EventTruthWriter,
    _validate_finite_number, add_scaled_pulse, load_scaled_templates,
    resolve_channel_smearing, resolve_fixed_onset, resolve_smearing_settings,
    sample_bounded_power_law, sample_device_positions, sample_event_times,
    traces_to_adc,
)
from pytessim.core.spectra import SPECTRUM_PARAMS, SPECTRUM_TYPES, make_sampler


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


def build_parser():
    parser = argparse.ArgumentParser(
        description='Generate TES traces by sampling an energy spectrum '
                    '(WIMP / mono / flat / exponential / power_law / custom) '
                    'for 1-2 channel phonon-recoil devices (Si, Al2O3)')

    parser.add_argument('--processing-setup', '--processing_setup',
                        dest='processing_setup', type=str, required=True,
                        help='Processing YAML with signal, lee_populations, '
                             'smearing, and device config (see '
                             'inputs/run_config_Al2O3.yaml)')
    parser.add_argument('--filter-file', '--filter_file',
                        dest='filter_file', type=str, required=True,
                        help='Path to filter HDF5 file with templates, '
                             'PSDs/CSD, and dP/dI')
    parser.add_argument('--save-path', '--save_path',
                        dest='save_path', type=str, required=True,
                        help='Output directory for pytesdaq HDF5 files')
    parser.add_argument('--time', '--total-time', '--total_time',
                        dest='time', type=float, default=None,
                        help='Total simulated run time in seconds. Exactly '
                             'one of --time or --signal-n-events must be '
                             'given: --time sets the trace count with '
                             'Poisson-sampled signal times, '
                             '--signal-n-events sets it directly with one '
                             'fixed-onset signal pulse per trace')
    parser.add_argument('--event-length-sec', '--event_length_sec',
                        dest='event_length_sec', type=float, default=10,
                        help='Trace length in seconds (default: 10)')
    parser.add_argument('--series-length-sec', '--series_length_sec',
                        dest='series_length_sec', type=float, default=600,
                        help='Series length in seconds (default: 600)')
    parser.add_argument('--fs',
                        dest='fs', type=float, default=1.25e6,
                        help='Sampling frequency in Hz (default: 1.25e6)')
    parser.add_argument('--max-events', '--max_events',
                        dest='max_events', type=int, default=None,
                        help='Maximum number of events to generate '
                             '(default: all)')
    parser.add_argument('--comment', '-c',
                        dest='comment', type=str,
                        default='Continuous spectrum-sampled trace generation',
                        help='Metadata comment string')
    parser.add_argument('--filesize-lim-GB', '--filesize_lim_GB',
                        dest='filesize_lim_GB', type=float, default=1,
                        help='Max output file size in GB (default: 1)')
    parser.add_argument('--no-noise', '--no_noise',
                        dest='no_noise', action='store_true',
                        help='Skip noise generation (pulse-only traces)')
    parser.add_argument('--noise-seed', '--noise_seed',
                        dest='noise_seed', type=int, default=None,
                        help='Seed for NumPy global RNG used by the noise '
                             'generator (population streams are seeded '
                             'independently)')
    parser.add_argument('--template-tag', '--template_tag',
                        dest='template_tag', type=str, default=None,
                        help='Template tag in filter file (default: channel name)')
    parser.add_argument('--dpdi-tag', '--dpdi_tag',
                        dest='dpdi_tag', type=str, default=None,
                        help='dP/dI tag in filter file (default: channel name)')
    parser.add_argument('--dpdi-poles', '--dpdi_poles',
                        dest='dpdi_poles', type=int, default=2,
                        help='Number of poles for dP/dI lookup (default: 2)')
    parser.add_argument('--uniform-channel', '--uniform_channel',
                        dest='uniform_channel', type=str, default=None,
                        help='Use this single channel template+PSD for all '
                             'channels')
    smear_toggle = parser.add_mutually_exclusive_group()
    smear_toggle.add_argument(
        '--enable-smearing', '--enable_smearing', dest='enable_smearing',
        action='store_true', default=None,
        help='Enable per-channel energy smearing of injected pulses')
    smear_toggle.add_argument(
        '--disable-smearing', '--disable_smearing', dest='enable_smearing',
        action='store_false', default=None,
        help='Disable smearing, including when enabled in the '
             'processing YAML')
    for cli_name, dest, yaml_name, arg_type, help_text in [
        ('--smear-mode', 'smear_mode', 'mode', str,
         "Smearing mode: 'relative' (default) or 'absolute'"),
        ('--smear-sigma-frac', 'smear_sigma_frac', 'sigma_frac', float,
         'Relative-mode Gaussian sigma as an energy fraction'),
        ('--smear-sigma-ev', 'smear_sigma_ev', 'sigma_eV', float,
         'Absolute-mode Gaussian sigma in eV'),
        ('--smear-char-time-us', 'smear_char_time_us', 'char_time_us', float,
         'Required for schema compatibility; unused (no quanta clustering '
         'in this generator)'),
    ]:
        parser.add_argument(
            cli_name, f'--{dest}', dest=dest,
            type=arg_type, default=None,
            help=f'{help_text} (overrides YAML smearing.{yaml_name})'
        )
    parser.add_argument(
        '--smear-seed', '--smear_seed', dest='smear_seed', type=int,
        default=None,
        help='Nonnegative seed for the smearing RNG '
             '(overrides YAML smearing.seed)')

    # --- per-population physics flags ---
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

    return parser


def _population_summary(pop):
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


def main():
    args = build_parser().parse_args()

    yaml_config = load_yaml_config(args.processing_setup)
    if yaml_config is None:
        yaml_config = {}
    if not isinstance(yaml_config, dict):
        raise ValueError('Processing setup must contain a YAML mapping')

    # --- Device channels from the filter file ---
    with h5py.File(args.filter_file, 'r') as filter_h5:
        channel_names = sorted(
            key for key in filter_h5.keys() if CHANNEL_NAME_RE.match(key)
        )
        filter_shared_rate_hz = filter_h5.attrs.get('shared_lee_rate_hz')
    if not channel_names:
        raise ValueError(
            f'no channel_XX groups found in {args.filter_file}'
        )
    n_channels = len(channel_names)
    if n_channels > 2:
        raise ValueError(
            f'continuous_trace_generation supports at most 2 channels, '
            f'filter file has {n_channels}: {", ".join(channel_names)}'
        )
    channel_indices = list(range(n_channels))

    # --- Signal timing mode (resolved before run_seconds) ---
    # Fixed timing (signal.n_events) sets the trace count directly: exactly
    # one signal pulse per trace at a shared onset. It is mutually
    # exclusive with --time and --max-events; full signal validation
    # happens in resolve_signal_settings below.
    yaml_signal = yaml_config.get('signal') or {}
    if not isinstance(yaml_signal, dict):
        raise ValueError("The processing YAML 'signal' section must be a mapping")
    signal_n_events = (args.signal_n_events if args.signal_n_events is not None
                       else yaml_signal.get('n_events'))
    if signal_n_events is not None:
        if (not isinstance(signal_n_events, (int, np.integer))
                or isinstance(signal_n_events, (bool, np.bool_))
                or signal_n_events < 1):
            raise ValueError('signal: n_events must be a positive integer')
        signal_n_events = int(signal_n_events)
    if args.time is None and signal_n_events is None:
        raise ValueError(
            'either --time or --signal-n-events (YAML signal.n_events) '
            'must be given'
        )
    if args.time is not None and signal_n_events is not None:
        raise ValueError(
            '--time and --signal-n-events (YAML signal.n_events) are '
            'mutually exclusive: --time sets the trace count with '
            'Poisson-sampled signal times, --signal-n-events sets it '
            'directly with one fixed-onset signal pulse per trace'
        )
    if args.max_events is not None and signal_n_events is not None:
        raise ValueError(
            '--max-events cannot be combined with --signal-n-events: the '
            'fixed-timing event count is exact'
        )

    # --- Derived parameters ---
    n_samples = int(args.fs * args.event_length_sec)
    if signal_n_events is not None:
        n_events = signal_n_events
    else:
        n_events = int(round(args.time / args.event_length_sec))
        if n_events < 1:
            raise ValueError(
                f'--time ({args.time:g} s) must cover at least one event '
                f'(--event-length-sec {args.event_length_sec:g} s)'
            )
        if args.max_events is not None:
            n_events = min(n_events, args.max_events)
    events_per_series = args.series_length_sec / args.event_length_sec
    if not np.isclose(events_per_series, round(events_per_series)):
        raise ValueError(
            f'Event length ({args.event_length_sec}s) does not evenly divide '
            f'series length ({args.series_length_sec}s)')
    n_events_per_series = round(events_per_series)
    run_seconds = n_events * args.event_length_sec

    # --- Population resolution ---
    device = resolve_device(yaml_config)

    smear_settings = resolve_smearing_settings(args)
    resolved_smearing = resolve_channel_smearing(smear_settings, channel_names)

    signal_pop = resolve_signal_settings(args, yaml_config, n_channels,
                                         run_seconds)
    shared_pop, single_pops = resolve_lee_populations(
        args, yaml_config, n_channels, run_seconds, filter_shared_rate_hz
    )

    # --- Smearing setup (typo-checked even when disabled) ---
    smearer = None
    smear_rng = None
    if smear_settings['enabled']:
        smearer = ChannelSmearer(resolved_smearing)
        smear_rng = np.random.default_rng(smear_settings['seed'])
        print('Energy smearing enabled '
              f'(seed={smear_settings["seed"]}):')
        for name, config in zip(channel_names, resolved_smearing):
            sigma_name = ('sigma_eV' if config['mode'] == 'absolute'
                          else 'sigma_frac')
            unit = 'eV' if config['mode'] == 'absolute' else 'frac'
            print(f'  {name}: mode={config["mode"]}, '
                  f'sigma={config[sigma_name]:g} {unit}')

    # --- Seed the noise generator's global RNG if requested ---
    if args.noise_seed is not None:
        np.random.seed(args.noise_seed)

    # --- Load templates ---
    print('Loading templates and computing energy normalization...')
    filter_data = FilterData()
    filter_data.load_hdf5(args.filter_file)

    scaled_templates, pretrigger_samples = load_scaled_templates(
        filter_data, channel_names, args.template_tag, args.dpdi_tag,
        args.dpdi_poles, args.fs, n_channels, uniform_channel=args.uniform_channel
    )
    print(f'  Template length: {scaled_templates.shape[1]} samples')
    print(f'  Pretrigger: {pretrigger_samples} samples '
          f'({pretrigger_samples / args.fs * 1000:.1f} ms)')

    # --- Fixed-timing onset (deterministic, validated against the
    # --- pretrigger now that it is known)
    fixed_onset_sample = None
    if signal_pop is not None and signal_pop['timing'] == 'fixed':
        fixed_onset_sample = resolve_fixed_onset(
            signal_pop['onset_fraction'], n_samples, pretrigger_samples
        )
        pulse_start = fixed_onset_sample - pretrigger_samples
        if pulse_start + scaled_templates.shape[1] > n_samples:
            print(
                f'  WARNING: fixed signal onset sample {fixed_onset_sample} '
                f'leaves less room than the '
                f'{scaled_templates.shape[1]}-sample template; pulse tails '
                f'are clipped at the trace end'
            )

    # --- Initialize noise ---
    enable_noise = not args.no_noise
    noise_mode = None
    if enable_noise:
        print('Initializing noise factory...')
        noise_factory = Noise_Factory(
            args.filter_file, event_length_sec=args.event_length_sec,
            fs=args.fs
        )
        if args.uniform_channel is not None:
            noise_factory.initialize_factory(args.uniform_channel)
            noise_mode = 'uniform'
            print(f'  Uniform noise from channel: {args.uniform_channel}')
        elif n_channels == 2:
            try:
                noise_factory.get_csd('channel_00|channel_01')
                noise_factory.initialize_factory('channel_00|channel_01')
                noise_mode = 'csd'
                print('  Correlated 2-channel noise from the CSD '
                      '(channel_00|channel_01)')
            except Exception:
                for chan in channel_names:
                    noise_factory.initialize_factory(chan)
                noise_mode = 'independent'
                print('  No usable 2-channel CSD; initialized '
                      'independent per-channel PSD noise')
        else:
            noise_factory.initialize_factory(channel_names[0])
            noise_mode = 'independent'
            print(f'  Initialized noise channel: {channel_names[0]}')

    # --- Set up file writing ---
    date_time_string = time_to_string(dt.datetime.now())
    save_path = args.save_path.rstrip('/') + '/continuous_I9_' + date_time_string
    os.makedirs(save_path, exist_ok=True)

    start_time = string_to_time(date_time_string) + dt.timedelta(seconds=1)
    start_epoch = start_time.timestamp()
    time_counter = 0.0

    active_populations = []
    if signal_pop is not None:
        active_populations.append(signal_pop)
    if shared_pop is not None:
        active_populations.append(shared_pop)
    active_populations.extend(single_pops)

    print(f'Generating {n_events} events ({run_seconds:g} s) for '
          f'{n_channels} channel(s): {", ".join(channel_names)}')
    print(f'  Event length: {args.event_length_sec}s ({n_samples} samples)')
    print(f'  Noise: {"enabled" if enable_noise else "disabled"}')
    if device is not None:
        print(f'  Device: cuboid {device["size_x_mm"]:g} x '
              f'{device["size_y_mm"]:g} x {device["size_z_mm"]:g} mm '
              f'(positions in truth only)')
    if not active_populations:
        print('  WARNING: no active populations — generating noise-only data')
    for pop in active_populations:
        channels_desc = (
            'all channels' if len(pop['channels']) == n_channels
            else ', '.join(channel_names[i] for i in pop['channels'])
        )
        if pop.get('timing') == 'fixed':
            print(f'  {pop["label"]}: FIXED timing — exactly '
                  f'{pop["n_events"]} events (one per trace) at onset '
                  f'sample {fixed_onset_sample} (fraction '
                  f'{pop["onset_fraction"]:g}) ({channels_desc})')
            continue
        expected = pop['rate_hz'] * run_seconds
        print(f'  {pop["label"]}: {pop["rate_hz"]:g} Hz ({channels_desc}) '
              f'-> expected {expected:.2f} events')

    # --- Truth-file provenance ---
    run_config_summary = {
        'filter_file': args.filter_file,
        'processing_setup': args.processing_setup,
        'fs': args.fs,
        'event_length_sec': args.event_length_sec,
        'series_length_sec': args.series_length_sec,
        'time_sec': args.time,
        'n_events': n_events,
        'run_seconds': run_seconds,
        'noise_enabled': enable_noise,
        'noise_mode': noise_mode,
        'uniform_channel': args.uniform_channel,
        'dpdi_poles': args.dpdi_poles,
        'smearing': resolved_smearing if smearer is not None else None,
        'device': device,
        'signal': (_population_summary(signal_pop)
                   if signal_pop is not None else None),
        'lee_shared': (_population_summary(shared_pop)
                       if shared_pop is not None else None),
        'lee_singles': {
            channel_names[pop['channel_idx']]: _population_summary(pop)
            for pop in single_pops
        },
    }

    writer = H5Writer()
    # H5Writer hard-codes an internal per-dump cap of 1000 events
    # (write_event re-opens the file once the counter reaches it). That
    # internal re-open uses prefix=None (write_event is called without one):
    # the file loses the 'cont_' name prefix and attrs['prefix'] = None
    # crashes under h5py ("Object dtype dtype('O') has no native HDF5
    # equivalent"). With the 10 s default event length the script's own 1 GB
    # filesize check always fired first (~10 events/GB), masking this; with
    # short events pytesdaq's cap fires first. Raise the cap above any
    # within-series file count so every dump goes through the script's own
    # check, which re-opens with prefix='cont' and the absolute-path attr.
    writer._nb_events_per_dump_max = n_events_per_series
    event_truth_writer = EventTruthWriter(
        save_path, channel_names, args.fs, n_samples,
        n_events_per_series, pretrigger_samples,
        config_json=json.dumps(run_config_summary, sort_keys=True, default=str),
        device_json=(json.dumps(device, sort_keys=True) if device is not None
                     else None),
    )
    total_pulses = 0
    total_adc_clips = 0

    try:
        for event_idx in tqdm(range(n_events)):
            # Start a new series if needed
            if event_idx % n_events_per_series == 0:
                if event_idx > 0:
                    writer._close_file()

                series_string = time_to_string(
                    start_time + dt.timedelta(seconds=time_counter)
                )
                writer.initialize(
                    'I9_' + series_string, data_path=save_path
                )
                file_metadata, adc_metadata, det_metadata = gen_metadata(
                    n_channels, comment=args.comment, fs=args.fs,
                    sec_per_event=args.event_length_sec,
                    sec_per_series=args.series_length_sec,
                    dataset_start_epoch=start_epoch,
                    series_string=series_string,
                    group_name=os.path.basename(save_path)
                )
                file_metadata['timestamp'] = int(start_epoch + time_counter)
                file_metadata['series_start'] = int(start_epoch + time_counter)
                writer.set_metadata(
                    file_metadata=file_metadata, adc_config=adc_metadata,
                    detector_config=det_metadata
                )
                writer._open_file(prefix='cont')
                # Match real data, which stores the absolute path to the
                # series' data files (H5Writer writes only the prefix string).
                writer._current_file.attrs['prefix'] = os.path.join(
                    save_path, 'cont'
                )

            # Check filesize limit
            current_filename = writer._current_file_name
            if os.path.getsize(current_filename) / 1e9 > args.filesize_lim_GB:
                writer._close_file()
                file_metadata['timestamp'] = int(start_epoch + time_counter)
                file_metadata['dump_num'] += 1
                writer.set_metadata(
                    file_metadata=file_metadata, adc_config=adc_metadata,
                    detector_config=det_metadata
                )
                writer._open_file(prefix='cont')
                writer._current_file.attrs['prefix'] = os.path.join(
                    save_path, 'cont'
                )

            # Build trace: noise first (fixed draw-order contract)
            if enable_noise:
                if noise_mode == 'csd':
                    traces = np.asarray(
                        noise_factory.sample_noise('channel_00|channel_01')
                    )
                elif noise_mode == 'uniform':
                    traces = np.zeros((n_channels, n_samples))
                    for i in range(n_channels):
                        traces[i] = noise_factory.sample_noise(args.uniform_channel)
                else:
                    traces = np.zeros((n_channels, n_samples))
                    for i, chan in enumerate(channel_names):
                        traces[i] = noise_factory.sample_noise(chan)
            else:
                traces = np.zeros((n_channels, n_samples))

            # Inject populations in fixed order: signal, lee_shared,
            # then singles by channel index. Rows feed the truth table.
            rows = []

            if signal_pop is not None:
                pop = signal_pop
                if pop['timing'] == 'fixed':
                    # Deterministic pulse train: exactly one pulse per
                    # trace at the shared onset (no RNG draws for times;
                    # energies/positions/smearing drawn as below).
                    onsets = np.array([fixed_onset_sample], dtype=np.int64)
                else:
                    onsets = sample_event_times(
                        pop['rng'], pop['rate_hz'], n_samples, args.fs
                    )
                if onsets.size > 0:
                    energies = pop['sampler'](pop['rng'], onsets.size)
                    positions = None
                    if device is not None:
                        positions = sample_device_positions(
                            pop['rng'], onsets.size, device['size_xyz_mm']
                        )
                    for channel_idx, fraction in enumerate(
                            pop['collection_efficiency']):
                        channel_energies = energies * fraction
                        if smearer is not None:
                            channel_energies = smearer.smear(
                                channel_idx, smear_rng, channel_energies
                            )
                        template = scaled_templates[channel_idx]
                        for pulse_idx, onset in enumerate(onsets):
                            add_scaled_pulse(
                                traces[channel_idx], template,
                                int(onset) - pretrigger_samples,
                                float(channel_energies[pulse_idx])
                            )
                            rows.append({
                                'population': 'signal',
                                'channel_idx': channel_idx,
                                'onset_sample': int(onset),
                                'energy_raw_eV': float(
                                    energies[pulse_idx] * fraction
                                ),
                                'energy_smeared_eV': float(
                                    channel_energies[pulse_idx]
                                ),
                                'position_mm': (None if positions is None
                                                else positions[pulse_idx]),
                            })

            if shared_pop is not None:
                pop = shared_pop
                # One Poisson stream: identical onsets in both channels,
                # independent per-channel energy draws.
                onsets = sample_event_times(
                    pop['rng'], pop['rate_hz'], n_samples, args.fs
                )
                if onsets.size > 0:
                    for channel_idx in pop['channels']:
                        channel_energies = pop['samplers'][channel_idx](
                            pop['rng'], onsets.size
                        )
                        if smearer is not None:
                            channel_energies = smearer.smear(
                                channel_idx, smear_rng, channel_energies
                            )
                        template = scaled_templates[channel_idx]
                        for pulse_idx, onset in enumerate(onsets):
                            add_scaled_pulse(
                                traces[channel_idx], template,
                                int(onset) - pretrigger_samples,
                                float(channel_energies[pulse_idx])
                            )
                            rows.append({
                                'population': 'lee_shared',
                                'channel_idx': channel_idx,
                                'onset_sample': int(onset),
                                'energy_raw_eV': float(
                                    channel_energies[pulse_idx]
                                ),
                                'energy_smeared_eV': float(
                                    channel_energies[pulse_idx]
                                ),
                                'position_mm': None,
                            })

            for pop in single_pops:
                channel_idx = pop['channel_idx']
                onsets = sample_event_times(
                    pop['rng'], pop['rate_hz'], n_samples, args.fs
                )
                if onsets.size > 0:
                    channel_energies = pop['sampler'](pop['rng'], onsets.size)
                    if smearer is not None:
                        channel_energies = smearer.smear(
                            channel_idx, smear_rng, channel_energies
                        )
                    template = scaled_templates[channel_idx]
                    for pulse_idx, onset in enumerate(onsets):
                        add_scaled_pulse(
                            traces[channel_idx], template,
                            int(onset) - pretrigger_samples,
                            float(channel_energies[pulse_idx])
                        )
                        rows.append({
                            'population': 'lee_single',
                            'channel_idx': channel_idx,
                            'onset_sample': int(onset),
                            'energy_raw_eV': float(channel_energies[pulse_idx]),
                            'energy_smeared_eV': float(
                                channel_energies[pulse_idx]
                            ),
                            'position_mm': None,
                        })

            # Convert to ADC and write once, after all floating-point
            # injection. Overlapping pulses add linearly and clip silently
            # at the ADC bounds; the clip count is reported at the end.
            data = traces_to_adc(traces)
            total_adc_clips += int(
                np.count_nonzero((data == 32767) | (data == -32768))
            )
            # event_time is the epoch at the start of the trace; consecutive
            # events (across dumps and series) increment by the event length,
            # exactly like real continuous data. detprocess requires it.
            writer.write_event(
                data, dataset_metadata={
                    'event_time': int(start_epoch + time_counter)
                }
            )
            total_pulses += event_truth_writer.append(
                global_event_idx=event_idx,
                series_num=int(file_metadata['series_num']),
                event_in_series=event_idx % n_events_per_series,
                event_start_epoch_s=start_epoch + time_counter,
                rows=rows,
            )
            time_counter += args.event_length_sec
    finally:
        event_truth_writer.close()

    # Close final file
    writer._close_file()

    if total_adc_clips > 0:
        print(
            f'WARNING: {total_adc_clips} ADC samples clipped at the int16 '
            f'bounds (overlapping pulses add linearly before the single '
            f'ADC conversion); consider reducing rates/energies'
        )
    print(f'  Injected pulses: {total_pulses}')
    print(f'  Event truth: {event_truth_writer.path}')
    print(f'Done. Output written to: {save_path}')


if __name__ == '__main__':
    main()
