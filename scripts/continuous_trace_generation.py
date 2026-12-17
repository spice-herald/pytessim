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

import h5py
import numpy as np
from detprocess import FilterData
from pytesdaq.io import H5Writer
from tqdm import tqdm

from pytessim import Noise_Factory
from pytessim.utils import gen_metadata, time_to_string, string_to_time, load_yaml_config
from pytessim.core.tracegen import (
    ChannelSmearer, EventTruthWriter, add_scaled_pulse, load_scaled_templates,
    resolve_channel_smearing, resolve_fixed_onset, resolve_smearing_settings,
    sample_device_positions, sample_event_times, traces_to_adc,
)
# Population config lives in pytessim.core.populations; the resolvers are
# imported here by name so tests/callers can keep using them from this module.
from pytessim.core.populations import (
    CHANNEL_NAME_RE, add_population_args,
    normalize_detector_config, population_summary, resolve_device,
    resolve_lee_populations, resolve_signal_settings,
)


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
                        dest='filter_file', type=str, default=None,
                        help='Path to filter HDF5 file with templates, '
                             'PSDs/CSD, and dP/dI. Overrides YAML '
                             'detectors.<name>.filter_file; required if '
                             'the YAML has none')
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

    add_population_args(parser)

    return parser


def main():
    args = build_parser().parse_args()

    yaml_config = load_yaml_config(args.processing_setup)
    if yaml_config is None:
        yaml_config = {}
    if not isinstance(yaml_config, dict):
        raise ValueError('Processing setup must contain a YAML mapping')
    yaml_config, args.filter_file = normalize_detector_config(
        yaml_config, args.filter_file
    )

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
        'signal': (population_summary(signal_pop)
                   if signal_pop is not None else None),
        'lee_shared': (population_summary(shared_pop)
                       if shared_pop is not None else None),
        'lee_singles': {
            channel_names[pop['channel_idx']]: population_summary(pop)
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
