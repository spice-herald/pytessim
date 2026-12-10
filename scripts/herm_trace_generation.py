"""
herm_trace_generation.py — Convert HeRM simulate_spectrum.py H5 output into
realistic multichannel TES waveform traces with optional noise and signals,
in pytesdaq continuous-acquisition HDF5 format.

The output files match the structure of real continuous data (e.g.
/data/lbl/run48/raw/continuous_I4_D20261121_T121822/): every event carries an
event_time attribute equal to its start epoch, consecutive in time across
events, dumps, and series, so detprocess process.py runs over the simulated
data no differently than real data.

Required arguments
------------------
    --herm-file PATH    HeRM HDF5 file made with --save_raw.
    --filter-file PATH  Filter file with templates, dP/dI, and noise PSDs/CSDs.
    --save-path PATH    Parent for a new continuous_I9_* output directory.

Example using the provided inputs, including noise and native LEE
------------------------------------------------------------------
    python scripts/herm_trace_generation.py \
        --herm-file inputs/Spectrum_Mono_ER_energyMin_5900_energyMax_5900_nEvents_10000_seed_42069_HeraldLBNL_TopOnly.h5 \
        --filter-file inputs/herald_filter.hdf5 \
        --save-path ./outputs \
        --processing-setup inputs/run_config.yaml \
        --event-length-sec 10 --series-length-sec 600 --fs 1.25e6 \
        --uniform-channel channel_00 --dpdi-poles 2

Noise
-----
Noise is enabled by default; no separate enable flag is needed. It requires
PSDs/CSDs in the filter file. For signal-only traces without noise, add:
    --no-noise

LEE
---
Native LEE is disabled by default. Each enabled channel gets independent
Poisson times and energies from dN/dE ∝ E^(-power_law_index) between positive
bounds in eV. The energy multiplies the corresponding energy-normalized filter
template. LEE is injected before ADC conversion, with times and energies saved
in <generated-save-path>/salting/lee_truth.hdf5.

Enable it using a YAML file with a complete top-level ``lee:`` section:
    --processing-setup inputs/run_config.yaml

The example inputs/run_config.yaml has enabled: true. Its other fields are
rate_hz (events/second/channel), energy_min_ev, energy_max_ev,
power_law_index, and the optional seed. It can be included in a larger
processing YAML or used alone as shown above. A top-level ``lee:`` section
selects native LEE, not the legacy ``salting:`` PDF workflow.

Explicit CLI values override YAML values; the LEE seed does not seed noise:
    --lee-rate-hz 50 --lee-energy-min-ev 2 --lee-energy-max-ev 80 \
    --lee-power-law-index 1.5 --lee-seed 10

If the YAML has ``lee.enabled: false`` or no ``enabled`` field, add:
    --enable-LEE

Suppress LEE even when YAML enables it:
    --disable-LEE

Supplying ``--lee-*`` parameters alone does not enable injection. All native
parameters can also be supplied on the CLI without a processing YAML, in which
case use --enable-LEE. For backward compatibility, --enable-LEE without a native
``lee:`` section or native ``--lee-*`` parameters selects the legacy PDF workflow
and requires an appropriate --processing-setup file.

Smearing / quanta grouping
--------------------------
Disabled by default. When enabled, the per-quanta HeRM hits on each sensor
are first grouped into pulses: quanta are sorted by arrival time and a
cluster continues while the gap between consecutive quanta is at most
``char_time_us`` (gap-based clustering). Two quanta separated by more than
the window start different pulses, mirroring TES resolvability: the window
should be on the order of the template rise time (e.g. 10 µs). Each cluster
is injected as ONE pulse at its first-quanta onset, and the cluster's summed
energy is smeared ONCE with a Gaussian of per-channel width:

    mode 'relative' (default):  E_smeared = E_sum * (1 + N(0, sigma_frac))
    mode 'absolute':            E_smeared = E_sum + N(0, sigma_eV), clamped >= 0

'relative' is the default because the dominant resolution contribution it
models is the position dependence of athermal phonon collection in the
silicon substrate, which scales the pulse amplitude multiplicatively;
'absolute' instead models a fixed eV baseline resolution.

Settings live in the ``smearing:`` section of the same --processing-setup
YAML as ``lee:`` (see inputs/run_config.yaml); a top-level block applies to
every channel and an optional ``channels:`` mapping overrides per channel
by name (``channel_00``, ...). Explicit CLI values override YAML values:
    --enable-smearing --smear-mode relative --smear-sigma-frac 0.02 \
    --smear-char-time-us 10 --smear-seed 7
and --disable-smearing overrides YAML ``enabled: true``. Supplying
``--smear-*`` parameters alone does not enable smearing. There are no
built-in physics defaults for the numerical parameters: when enabled, every
channel must resolve the sigma matching its mode (mode itself defaults to
'relative') and a positive char_time_us.

Every grouped+smeared pulse actually injected is recorded in
<generated-save-path>/salting/pulse_truth.hdf5 (with both the smeared and
the pre-smear summed energy and the quanta count per pulse), so the event
viewer can overlay what the traces contain. Native LEE pulses are already
post-smearing final-state energies and are NOT smeared or grouped.

Reproducibility: --smear-seed seeds an independent Gaussian stream (one
vectorized draw per sensor per event, in sensor order, clusters in time
order). It is independent of the LEE seed and does not seed noise. Note
that the traces already contain noise drawn from the filter-file PSD, which
by itself produces a reconstructable energy resolution; choose sigma to
represent resolution contributions NOT already in that noise (e.g. position
dependence, excess noise), or keep the PSD noise low and put the full
resolution budget in sigma.

Other commonly used parameters
------------------------------
    --event-length-sec S   Duration of one waveform event (default: 10).
    --series-length-sec S  Series duration; an integer multiple of the event
                           length (default: 600).
    --fs HZ                Sampling frequency (default: 1.25e6).
    --max-events N         Limit the number of HeRM events processed.
    --trigger-offset-msec MS
                           Map HeRM arrival time zero to this time in the trace
                           (default: 5000). This is not applied to LEE.
    --template-tag TAG, --noise-tag TAG, --dpdi-tag TAG
                           Override filter lookup tags, which otherwise default
                           to each channel's name.
    --dpdi-poles N         dP/dI pole count (default: 1). The supplied
                           herald_filter.hdf5 requires --dpdi-poles 2.
    --uniform-channel CHANNEL
                           Reuse this channel's template and PSD for all
                           channels. For the supplied one-channel filter, use
                           --uniform-channel channel_00.
    --filesize-lim-GB GB   Raw-file size threshold for starting a new dump
                           within a series (default: 1).
    --comment TEXT         Store a comment in the generated file metadata.
    --enable-background --topology-setup PATH
                           Add Geant4 backgrounds after generation using the
                           corresponding topology YAML.

CLI options also accept underscores in place of dashes. Run --help for the
complete argument list.

The HeRM H5 file must have been produced with --save_raw, containing:
    events/{i}/{channel}/{sensor}/arrival_times  (µs)
    events/{i}/{channel}/{sensor}/energies       (eV)
where channel is one of: singlet, triplet, ir, qp
and sensor is an integer index 0..n_sensors-1.

"""

import argparse
import datetime as dt
import gc
import os
import sys

import h5py
import numpy as np
import vaex as vx
from detprocess import FilterData, YamlConfig, Salting, RawData
from detprocess.utils import create_series_name
from pytesdaq.io import H5Writer, H5Reader
from pytesio import convert_length_msec_to_samples
from qetpy.utils import convert_channel_name_to_list
from tqdm import tqdm

from pytessim import Noise_Factory, Background_Manager
from pytessim.utils import gen_metadata, time_to_string, string_to_time, load_yaml_config
from pytessim.core.tracegen import (  # noqa: F401  (re-exported for back-compat)
    SMEARING_MODES, LEE_TRUTH_DTYPES, PULSE_TRUTH_DTYPES, ChannelSmearer,
    LEETruthWriter, PulseTruthWriter, _TruthTableWriter, _validate_finite_number,
    add_scaled_pulse, generate_lee_events, group_quanta_clusters, inject_lee_events,
    load_scaled_templates, resolve_channel_smearing, resolve_smearing_settings,
    sample_bounded_power_law, traces_to_adc,
)


CHANNEL_KEYS = ['singlet', 'triplet', 'ir', 'qp']


def collect_herm_quanta(herm_event_grp, n_sensors):
    """
    Collect per-sensor quanta across all channel keys for one HeRM event.

    Energies are multiplied by each channel key's ``weight`` attribute
    before concatenation, matching the per-quanta injection semantics.

    Returns
    -------
    sensor_data : list of (times_us, energies_eV)
        One float64 array pair per sensor index; pairs are empty arrays
        where a channel key or sensor group is absent.
    """
    sensor_data = []
    for _ in range(n_sensors):
        sensor_data.append((np.empty(0, dtype=np.float64),
                            np.empty(0, dtype=np.float64)))
    for ch_key in CHANNEL_KEYS:
        if ch_key not in herm_event_grp:
            continue
        ch_grp = herm_event_grp[ch_key]
        weight = ch_grp.attrs.get('weight', 1.0)
        for sensor_idx in range(n_sensors):
            s_key = str(sensor_idx)
            if s_key not in ch_grp:
                continue
            s_grp = ch_grp[s_key]
            times_us = np.asarray(s_grp['arrival_times'][:], dtype=np.float64)
            energies_eV = (np.asarray(s_grp['energies'][:], dtype=np.float64)
                           * weight)
            times_prev, energies_prev = sensor_data[sensor_idx]
            sensor_data[sensor_idx] = (
                np.concatenate((times_prev, times_us)),
                np.concatenate((energies_prev, energies_eV)),
            )
    return sensor_data




def inject_pulses(traces, herm_event_grp, scaled_templates, trigger_offset,
                  pretrigger_samples, fs, n_sensors,
                  *, smearer=None, smear_rng=None):
    """
    Read per-quanta arrival times and energies from a HeRM event group
    and add scaled template pulses to the trace array.

    Without a smearer, every quanta is injected as its own pulse (legacy
    behavior) and an empty list is returned. With a ChannelSmearer, quanta
    are grouped per sensor across channel keys into gap-based clusters (see
    group_quanta_clusters), each cluster's summed energy is smeared once,
    and one pulse is injected per cluster at its first-quanta onset.

    Returns a list of cluster record dicts with keys 'channel_idx',
    'onset_sample' (HeRM arrival sample + trigger_offset, before template
    pretrigger subtraction), 'energy_raw_eV', 'energy_smeared_eV', and
    'n_quanta'; empty when smearing is disabled.
    """
    if smearer is None:
        for ch_key in CHANNEL_KEYS:
            if ch_key not in herm_event_grp:
                continue
            ch_grp = herm_event_grp[ch_key]
            weight = ch_grp.attrs.get('weight', 1.0)

            for sensor_idx in range(n_sensors):
                s_key = str(sensor_idx)
                if s_key not in ch_grp:
                    continue
                if sensor_idx >= traces.shape[0]:
                    continue

                s_grp = ch_grp[s_key]
                times_us = s_grp['arrival_times'][:]
                energies_eV = s_grp['energies'][:] * weight

                template = scaled_templates[sensor_idx]
                for q in range(len(times_us)):
                    idx = (int(fs * times_us[q] * 1e-6) + trigger_offset
                           - pretrigger_samples)
                    add_scaled_pulse(
                        traces[sensor_idx], template, idx, energies_eV[q]
                    )
        return []

    if smear_rng is None:
        raise ValueError('smear_rng is required when a smearer is provided')

    records = []
    for sensor_idx, (times_us, energies_eV) in enumerate(
            collect_herm_quanta(herm_event_grp, n_sensors)):
        if sensor_idx >= traces.shape[0]:
            continue
        onsets_us, cluster_energies, cluster_counts = group_quanta_clusters(
            times_us, energies_eV, smearer.group_window_us(sensor_idx)
        )
        if onsets_us.size == 0:
            continue
        smeared_energies = smearer.smear(
            sensor_idx, smear_rng, cluster_energies
        )
        template = scaled_templates[sensor_idx]
        for onset_us, energy_raw, energy_smeared, n_quanta in zip(
                onsets_us, cluster_energies, smeared_energies,
                cluster_counts):
            onset_sample = int(fs * onset_us * 1e-6) + trigger_offset
            add_scaled_pulse(
                traces[sensor_idx], template,
                onset_sample - pretrigger_samples, float(energy_smeared)
            )
            records.append({
                'channel_idx': sensor_idx,
                'onset_sample': onset_sample,
                'energy_raw_eV': float(energy_raw),
                'energy_smeared_eV': float(energy_smeared),
                'n_quanta': int(n_quanta),
            })
    return records




LEE_YAML_TO_CLI = {
    'rate_hz': 'lee_rate_hz',
    'energy_min_ev': 'lee_energy_min_ev',
    'energy_max_ev': 'lee_energy_max_ev',
    'power_law_index': 'lee_power_law_index',
    'seed': 'lee_seed',
}
LEE_YAML_FIELDS = set(LEE_YAML_TO_CLI) | {'enabled'}




def resolve_lee_settings(args):
    """Resolve native/legacy selection and CLI-over-YAML LEE settings."""
    yaml_config = {}
    if args.processing_setup is not None:
        yaml_config = load_yaml_config(args.processing_setup)
        if yaml_config is None:
            yaml_config = {}
        if not isinstance(yaml_config, dict):
            raise ValueError('Processing setup must contain a YAML mapping')

    native_indicated = 'lee' in yaml_config or any(
        getattr(args, cli_name, None) is not None
        for cli_name in LEE_YAML_TO_CLI.values()
    )
    # A present-but-null section (key with nothing but comments under it)
    # parses as None and means "not configured".
    yaml_lee = yaml_config.get('lee') or {}
    if not isinstance(yaml_lee, dict):
        raise ValueError("The processing YAML 'lee' section must be a mapping")
    unknown_keys = set(yaml_lee) - LEE_YAML_FIELDS
    if unknown_keys:
        raise ValueError(
            'Unknown native LEE YAML parameter(s): '
            + ', '.join(sorted(unknown_keys))
        )
    if 'enabled' in yaml_lee and not isinstance(yaml_lee['enabled'], bool):
        raise ValueError('lee.enabled must be true or false')

    enabled = getattr(args, 'enable_LEE', None)
    if enabled is None:
        enabled = yaml_lee.get('enabled', False)
    native_enabled = native_indicated and enabled
    legacy_enabled = not native_indicated and enabled
    if legacy_enabled and args.processing_setup is None:
        raise ValueError(
            '--processing-setup is required for legacy PDF LEE injection'
        )

    settings = {}
    for yaml_name, cli_name in LEE_YAML_TO_CLI.items():
        value = getattr(args, cli_name, None)
        if value is None:
            value = yaml_lee.get(yaml_name)
        settings[yaml_name] = value

    for name in ('rate_hz', 'energy_min_ev', 'energy_max_ev', 'power_law_index'):
        if settings[name] is not None:
            settings[name] = _validate_finite_number(
                f'lee.{name}', settings[name],
                strictly_positive=name.startswith('energy_')
            )
    if settings['rate_hz'] is not None and settings['rate_hz'] < 0:
        raise ValueError('lee.rate_hz must be nonnegative')
    if (settings['energy_min_ev'] is not None
            and settings['energy_max_ev'] is not None
            and settings['energy_max_ev'] <= settings['energy_min_ev']):
        raise ValueError('lee.energy_max_ev must be greater than lee.energy_min_ev')

    seed = settings['seed']
    if seed is not None:
        if (not isinstance(seed, (int, np.integer))
                or isinstance(seed, (bool, np.bool_)) or seed < 0):
            raise ValueError('lee.seed must be a nonnegative integer')
        settings['seed'] = int(seed)

    if native_enabled:
        missing = [name for name in LEE_YAML_TO_CLI
                   if name != 'seed' and settings[name] is None]
        if missing:
            raise ValueError(
                'Native LEE is enabled but required parameter(s) are missing: '
                + ', '.join(missing)
            )

    return {
        **settings,
        'native_indicated': native_indicated,
        'native_enabled': native_enabled,
        'legacy_enabled': legacy_enabled,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description='Generate TES traces from HeRM simulation H5 output')

    parser.add_argument('--herm-file', '--herm_file',
                        dest='herm_file', type=str, required=True,
                        help='Path to HeRM H5 file (from simulate_spectrum.py --save_raw)')
    parser.add_argument('--filter-file', '--filter_file',
                        dest='filter_file', type=str, required=True,
                        help='Path to filter HDF5 file with templates and PSDs')
    parser.add_argument('--save-path', '--save_path',
                        dest='save_path', type=str, required=True,
                        help='Output directory for pytesdaq HDF5 files')
    parser.add_argument('--event-length-sec', '--event_length_sec',
                        dest='event_length_sec', type=float, default=10,
                        help='Trace length in seconds (default: 10)')
    parser.add_argument('--series-length-sec', '--series_length_sec',
                        dest='series_length_sec', type=float, default=600,
                        help='Series length in seconds (default: 600)')
    parser.add_argument('--fs',
                        dest='fs', type=float, default=1.25e6,
                        help='Sampling frequency in Hz (default: 1.25e6)')
    parser.add_argument('--comment', '-c',
                        dest='comment', type=str, default='HeRM trace generation',
                        help='Metadata comment string')
    parser.add_argument('--filesize-lim-GB', '--filesize_lim_GB',
                        dest='filesize_lim_GB', type=float, default=1,
                        help='Max output file size in GB (default: 1)')
    parser.add_argument('--no-noise', '--no_noise',
                        dest='no_noise', action='store_true',
                        help='Skip noise generation (signal-only traces)')
    parser.add_argument('--trigger-offset-msec', '--trigger_offset_msec',
                        dest='trigger_offset_msec', type=float, default=5000,
                        help='Time in trace (ms) where HeRM t=0 maps to (default: 5000)')
    parser.add_argument('--template-tag', '--template_tag',
                        dest='template_tag', type=str, default=None,
                        help='Template tag in filter file (default: channel name)')
    parser.add_argument('--noise-tag', '--noise_tag',
                        dest='noise_tag', type=str, default=None,
                        help='PSD/CSD tag in filter file (default: channel name)')
    parser.add_argument('--uniform-channel', '--uniform_channel',
                        dest='uniform_channel', type=str, default=None,
                        help='Use this single channel template+PSD for all sensors')
    parser.add_argument('--dpdi-tag', '--dpdi_tag',
                        dest='dpdi_tag', type=str, default=None,
                        help='dP/dI tag in filter file (default: channel name)')
    parser.add_argument('--dpdi-poles', '--dpdi_poles',
                        dest='dpdi_poles', type=int, default=1,
                        help='Number of poles for dP/dI lookup (default: 1)')
    parser.add_argument('--max-events', '--max_events',
                        dest='max_events', type=int, default=None,
                        help='Maximum number of events to process (default: all)')
    lee_toggle = parser.add_mutually_exclusive_group()
    lee_toggle.add_argument(
        '--enable-LEE', '--enable_LEE', dest='enable_LEE',
        action='store_true', default=None,
        help='Enable native power-law or legacy PDF LEE injection')
    lee_toggle.add_argument(
        '--disable-LEE', '--disable_LEE', dest='enable_LEE',
        action='store_false', default=None,
        help='Disable LEE, including when enabled in the processing YAML')
    for cli_name, dest, yaml_name, help_text in [
        ('--lee-rate-hz', 'lee_rate_hz', 'rate_hz',
         'Native LEE rate in events/second/channel'),
        ('--lee-energy-min-ev', 'lee_energy_min_ev', 'energy_min_ev',
         'Native LEE minimum energy in eV'),
        ('--lee-energy-max-ev', 'lee_energy_max_ev', 'energy_max_ev',
         'Native LEE maximum energy in eV'),
        ('--lee-power-law-index', 'lee_power_law_index', 'power_law_index',
         'Native LEE alpha in dN/dE proportional to E^-alpha'),
    ]:
        parser.add_argument(
            cli_name, f'--{dest}', dest=dest,
            type=float, default=None,
            help=f'{help_text} (overrides YAML lee.{yaml_name})'
        )
    parser.add_argument(
        '--lee-seed', '--lee_seed', dest='lee_seed', type=int, default=None,
        help='Nonnegative seed for native LEE only (overrides YAML lee.seed)')
    smear_toggle = parser.add_mutually_exclusive_group()
    smear_toggle.add_argument(
        '--enable-smearing', '--enable_smearing', dest='enable_smearing',
        action='store_true', default=None,
        help='Enable HeRM quanta grouping and per-channel energy smearing')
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
         'Grouping window: max consecutive-quanta gap in microseconds'),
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
    parser.add_argument('--enable-background', '--enable_background',
                        dest='enable_background', action='store_true',
                        help='Inject Geant4 backgrounds after trace generation')
    parser.add_argument('--processing-setup', '--processing_setup',
                        dest='processing_setup', type=str, default=None,
                        help='Processing YAML with native lee, smearing, or '
                             'legacy salting config')
    parser.add_argument('--topology-setup', '--topology_setup',
                        dest='topology_setup', type=str, default=None,
                        help='Topology YAML file path (required for --enable-background)')

    return parser


def main():
    args = build_parser().parse_args()
    lee_settings = resolve_lee_settings(args)
    smear_settings = resolve_smearing_settings(args)

    if args.enable_background and args.topology_setup is None:
        raise ValueError('--topology-setup is required when --enable-background is set')

    # --- Derived parameters ---
    n_samples = int(args.fs * args.event_length_sec)
    trigger_offset = int(args.fs * args.trigger_offset_msec * 1e-3)

    # n_channels derived from HeRM H5 after opening (see below)
    # channel_names set after n_channels is known

    date_time_string = time_to_string(dt.datetime.now())
    save_path = args.save_path.rstrip('/') + '/continuous_I9_' + date_time_string
    os.makedirs(save_path, exist_ok=True)

    events_per_series = args.series_length_sec / args.event_length_sec
    if not np.isclose(events_per_series, round(events_per_series)):
        raise ValueError(
            f'Event length ({args.event_length_sec}s) does not evenly divide '
            f'series length ({args.series_length_sec}s)')
    n_events_per_series = round(events_per_series)

    # --- Open HeRM H5 file ---
    print(f'Opening HeRM file: {args.herm_file}')
    herm_h5 = h5py.File(args.herm_file, 'r')
    events_grp = herm_h5['events']
    n_events = int(herm_h5.attrs['n_events'])
    n_channels = int(herm_h5.attrs['n_sensors'])
    if args.max_events is not None:
        n_events = min(n_events, args.max_events)
    print(f'  {n_events} events to process, {n_channels} sensors/channels')

    channel_names = [f'channel_{i:02d}' for i in range(n_channels)]

    # --- Smearing setup (typo-checked even when disabled) ---
    resolved_smearing = resolve_channel_smearing(smear_settings, channel_names)
    smearer = None
    smear_rng = None
    if smear_settings['enabled']:
        smearer = ChannelSmearer(resolved_smearing)
        smear_rng = np.random.default_rng(smear_settings['seed'])
        print('Smearing/quanta grouping enabled '
              f'(seed={smear_settings["seed"]}):')
        for name, config in zip(channel_names, resolved_smearing):
            sigma_name = ('sigma_eV' if config['mode'] == 'absolute'
                          else 'sigma_frac')
            unit = 'eV' if config['mode'] == 'absolute' else 'frac'
            print(f'  {name}: mode={config["mode"]}, '
                  f'sigma={config[sigma_name]:g} {unit}, '
                  f'window={config["char_time_us"]:g} µs')

    # --- Load templates ---
    print('Loading templates and computing energy normalization...')
    filter_data = FilterData()
    filter_data.load_hdf5(args.filter_file)

    scaled_templates, pretrigger_samples = load_scaled_templates(
        filter_data, channel_names, args.template_tag, args.dpdi_tag,
        args.dpdi_poles, args.fs, n_channels, uniform_channel=args.uniform_channel
    )
    print(f'  Template length: {scaled_templates.shape[1]} samples')
    print(f'  Pretrigger: {pretrigger_samples} samples ({pretrigger_samples/args.fs*1000:.1f} ms)')

    lee_rng = None
    if lee_settings['native_enabled']:
        lee_rng = np.random.default_rng(lee_settings['seed'])
        print(
            'Native LEE: '
            f'{lee_settings["rate_hz"]:g} events/s/channel, '
            f'E in [{lee_settings["energy_min_ev"]:g}, '
            f'{lee_settings["energy_max_ev"]:g}] eV, '
            f'alpha={lee_settings["power_law_index"]:g}, '
            f'seed={lee_settings["seed"]}'
        )

    # --- Initialize noise ---
    enable_noise = not args.no_noise
    if enable_noise:
        print('Initializing noise factory...')
        noise_factory = Noise_Factory(
            args.filter_file, event_length_sec=args.event_length_sec,
            fs=args.fs
        )
        if args.uniform_channel is not None:
            noise_chan = args.uniform_channel
            noise_factory.initialize_factory(noise_chan)
            print(f'  Uniform noise from channel: {noise_chan}')
        else:
            for chan in channel_names:
                noise_factory.initialize_factory(chan)
            print(f'  Initialized {n_channels} independent noise channels')

    # --- Set up file writing ---
    start_time = string_to_time(date_time_string) + dt.timedelta(seconds=1)
    start_epoch = start_time.timestamp()
    time_counter = 0.0
    event_idx = 0

    print(f'Generating traces for {n_events} events...')
    print(f'  Event length: {args.event_length_sec}s ({n_samples} samples)')
    print(f'  Trigger offset: {trigger_offset} samples '
          f'({args.trigger_offset_msec} ms)')
    print(f'  Noise: {"enabled" if enable_noise else "disabled"}')

    writer = H5Writer()

    lee_truth_writer = None
    if lee_settings['native_enabled']:
        lee_truth_writer = LEETruthWriter(
            save_path, channel_names, args.fs, n_samples,
            n_events_per_series, pretrigger_samples
        )
    total_lee_pulses = 0

    pulse_truth_writer = None
    if smearer is not None:
        pulse_truth_writer = PulseTruthWriter(
            save_path, channel_names, args.fs, n_samples,
            n_events_per_series, pretrigger_samples,
            trigger_offset_samples=trigger_offset,
            smearing_config=resolved_smearing
        )
    total_herm_pulses = 0

    # Samples at the int16 rails after any traces_to_adc conversion (the
    # native pass below, and the edit-mode LEE/background round-trips).
    # ADC saturation only — the sensor response itself is modeled as
    # perfectly linear.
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

            # Build trace
            traces = np.zeros((n_channels, n_samples))

            # Add noise
            if enable_noise:
                if args.uniform_channel is not None:
                    for i in range(n_channels):
                        traces[i] = noise_factory.sample_noise(args.uniform_channel)
                else:
                    for i, chan in enumerate(channel_names):
                        traces[i] = noise_factory.sample_noise(chan)

            # Add signal pulses from HeRM
            pulse_clusters = []
            evt_key = str(event_idx)
            if evt_key in events_grp:
                pulse_clusters = inject_pulses(
                    traces, events_grp[evt_key], scaled_templates,
                    trigger_offset, pretrigger_samples, args.fs, n_channels,
                    smearer=smearer, smear_rng=smear_rng
                )

            if lee_settings['native_enabled']:
                lee_events = generate_lee_events(
                    n_channels, n_samples, args.fs,
                    lee_settings['rate_hz'], lee_settings['energy_min_ev'],
                    lee_settings['energy_max_ev'],
                    lee_settings['power_law_index'], pretrigger_samples, lee_rng
                )
                inject_lee_events(traces, scaled_templates, lee_events)

            # Convert to ADC and write once, after all floating-point injection
            data = traces_to_adc(traces)
            total_adc_clips += int(
                np.count_nonzero((data == 32767) | (data == -32768)))
            # event_time is the epoch at the start of the trace; consecutive
            # events (across dumps and series) increment by the event length,
            # exactly like real continuous data. detprocess requires it.
            writer.write_event(
                data, dataset_metadata={
                    'event_time': int(start_epoch + time_counter)
                }
            )
            if lee_truth_writer is not None:
                total_lee_pulses += lee_truth_writer.append(
                    global_event_idx=event_idx,
                    series_num=int(file_metadata['series_num']),
                    event_in_series=event_idx % n_events_per_series,
                    event_start_epoch_s=start_epoch + time_counter,
                    events=lee_events
                )
            if pulse_truth_writer is not None:
                total_herm_pulses += pulse_truth_writer.append(
                    global_event_idx=event_idx,
                    series_num=int(file_metadata['series_num']),
                    event_in_series=event_idx % n_events_per_series,
                    event_start_epoch_s=start_epoch + time_counter,
                    clusters=pulse_clusters
                )
            time_counter += args.event_length_sec
    finally:
        if lee_truth_writer is not None:
            lee_truth_writer.close()
        if pulse_truth_writer is not None:
            pulse_truth_writer.close()

    # Close final file
    writer._close_file()
    herm_h5.close()

    if lee_truth_writer is not None:
        print(f'  Injected LEE pulses: {total_lee_pulses}')
        print(f'  LEE truth: {lee_truth_writer.path}')
    if pulse_truth_writer is not None:
        print(f'  Injected grouped HeRM pulses: {total_herm_pulses}')
        print(f'  Pulse truth: {pulse_truth_writer.path}')

    total_time_sec = n_events * args.event_length_sec
    channel_list = channel_names

    #########################################
    # Setting up the Salting class for LEE  #
    #########################################

    if lee_settings['legacy_enabled']:
        print('INFO: Setting up LEE injection...')

        config = YamlConfig(args.processing_setup, channel_list)
        LEE_config = config.get_config('salting')

        LEE_factory = Salting(args.filter_file)
        rawdata_obj = RawData(save_path, data_type='cont')
        LEE_factory.set_raw_data(rawdata_obj)

        if 'nsalt' in LEE_config['overall']:
            print('Warning: Ignoring argument nsalt; LEE counts should'
                  ' be defined as a rate for each channel.')
        if 'energies' in LEE_config['overall']:
            print('Warning: Ignoring argument energies; LEE distributions'
                  ' should be defined with a pdf tag/file for each channel.')

        LEE_PDF_file = None
        if 'LEE_PDF_file' in LEE_config['overall']:
            LEE_PDF_file = LEE_config['overall']['LEE_PDF_file']
        else:
            raise ValueError('ERROR: if enable_LEE is set, user must'
                             ' give a path to the LEE_PDF_file in the .yaml')

        chan_dataframe_list = []
        for salt, salt_config in LEE_config['channels'].items():
            print(f'INFO: Generating LEE for {salt}')

            template_tag = salt_config['template_tag']
            pdf_tag = salt_config['pdf_tag']
            pdf_bounds = salt_config['pdf_bounds']
            rate = salt_config['rate']
            dpdi_poles_lee = salt_config.get('dpdi_poles', None)
            dpdi_tag_lee = salt_config.get('dpdi_tag', None)
            chan = salt_config.get('channel', salt)
            chan_list_lee = convert_channel_name_to_list(chan)

            if (dpdi_tag_lee is None) != (dpdi_poles_lee is None):
                raise ValueError("Both 'dpdi_tag' and 'dpdi_poles' must be "
                                 "either set or None.")

            pce = 1
            if 'collection_efficiency' in salt_config:
                pce = salt_config['collection_efficiency']
            elif len(chan_list_lee) >= 2:
                pce = [pce] * len(chan_list_lee)

            LEE_factory.generate_salt(chan,
                                      energies=None,
                                      template_tag=template_tag,
                                      dpdi_tag=dpdi_tag_lee,
                                      dpdi_poles=dpdi_poles_lee,
                                      pdf_file=LEE_PDF_file,
                                      pdf_tag=pdf_tag,
                                      pdf_bounds=pdf_bounds,
                                      PCE=pce,
                                      rate=rate,
                                      poisson=True,
                                      do_salt_deadtime=True)
            LEE_dataframe = LEE_factory.get_dataframe()
            chan_dataframe_list.append(LEE_dataframe)
            LEE_factory.clear_dataframe()

        final_dataframe = chan_dataframe_list[0]
        if len(chan_dataframe_list) > 1:
            final_dataframe = vx.concat(chan_dataframe_list)

        series_name = create_series_name(9)
        file_name = f'LEE_pdf_{series_name}_F0001.hdf5'
        if not os.path.exists(f'{save_path}/salting'):
            os.mkdir(f'{save_path}/salting')
            print(f'INFO: Creating Salting Directory at {save_path}/salting')
        salting_file_path = f'{save_path}/salting/{file_name}'
        final_dataframe.export_hdf5(salting_file_path, mode='w')
        final_dataframe.close()
        salting_dataframe_list = [salting_file_path]

        del final_dataframe, LEE_factory
        gc.collect()

        ######################
        # Adding LEE to file #
        ######################
        print('INFO: Adding LEE to the generated data files')
        LEE_factory = Salting(args.filter_file)
        LEE_factory.set_dataframe(salting_dataframe_list)
        file_editor = H5Reader(edit_mode=True)
        file_editor.set_files(save_path)
        while True:
            old_traces, metadata = file_editor.read_next_event(
                include_metadata=True, adctoamp=True)
            if metadata['error_msg'] == 'No more files available':
                break
            new_traces = LEE_factory.inject_raw_salt(
                channel_list, old_traces,
                metadata['series_num'], metadata['event_num'])
            new_traces = traces_to_adc(new_traces)
            total_adc_clips += int(
                np.count_nonzero((new_traces == 32767) | (new_traces == -32768)))
            file_editor.set_this_event(new_traces, detector_chans=channel_list)
        file_editor.close()
        print('INFO: Finished LEE injection.')

    ###################################
    # Adding Backgrounds to Data      #
    ###################################

    if args.enable_background:
        print('INFO: Setting up background injection...')

        BG_Manager = Background_Manager(
            args.topology_setup,
            args.event_length_sec,
            args.series_length_sec,
            total_time_sec,
            args.fs)

        file_editor = H5Reader(edit_mode=True)
        file_editor.set_files(save_path)
        while True:
            old_traces, metadata = file_editor.read_next_event(
                include_metadata=True, adctoamp=True)
            if metadata['error_msg'] == 'No more files available':
                break
            new_traces = BG_Manager.inject_raw_salt(
                channel_list, old_traces,
                metadata['series_num'], metadata['event_num'])
            new_traces = traces_to_adc(new_traces)
            total_adc_clips += int(
                np.count_nonzero((new_traces == 32767) | (new_traces == -32768)))
            file_editor.set_this_event(new_traces, detector_chans=channel_list)
        file_editor.close()
        print('INFO: Finished background injection.')

    if total_adc_clips > 0:
        print(
            f'WARNING: {total_adc_clips} ADC samples clipped at the int16 '
            f'bounds (all injection is linear in current; samples beyond '
            f'the ±5 µA digitizer full scale flatten at the rails); '
            f'consider reducing rates/energies'
        )
    print(f'Done. Output written to: {save_path}')


if __name__ == '__main__':
    main()
