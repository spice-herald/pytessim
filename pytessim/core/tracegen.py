"""
Shared trace-generation helpers for pytessim.

This module holds the infrastructure shared by every pytessim trace
generator (templates, smearing, samplers, truth writers, ADC conversion):

* ``scripts/herm_trace_generation.py`` — HeRM per-quanta output -> TES
  traces (helium and any device simulated with HeRM microphysics);
* ``scripts/continuous_trace_generation.py`` — spectrum-sampled physics
  events (WIMP / mono / flat / exponential / power_law / custom) layered
  with LEE populations, noise, and smearing for phonon-recoil substrates
  such as Si and Al2O3;
* ``scripts/gaas_ppd_trace_generation.py`` — GaAs + PPD scintillation.

herm_trace_generation.py re-exports the helpers it historically defined,
so existing callers and tests can keep importing them from there.
"""

import datetime
import json
import os

import h5py
import numpy as np
import qetpy as qp
from pytesdaq.io import H5Writer

from pytessim.utils import (
    gen_metadata, load_yaml_config, string_to_time, time_to_string,
)


def _validate_finite_number(name, value, strictly_positive=False):
    """Return a finite float, with a descriptive configuration error."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a real number')
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a real number') from exc
    if not np.isfinite(number):
        raise ValueError(f'{name} must be finite')
    if strictly_positive and number <= 0:
        raise ValueError(f'{name} must be greater than zero')
    return number


SMEARING_MODES = ('relative', 'absolute')


def load_scaled_templates(filter_data, channels, template_tag, dpdi_tag,
                          dpdi_poles, fs, n_channels, uniform_channel=None):
    """
    Load templates from the filter file and pre-scale them to
    current-per-eV units for fast pulse injection.

    Returns
    -------
    templates : np.ndarray, shape (n_channels, n_template_samples)
    pretrigger_samples : int, number of baseline samples before pulse onset
    """
    templates = []
    pretrigger_samples = 0

    if uniform_channel is not None:
        src_channels = [uniform_channel]
    else:
        src_channels = channels

    for chan in src_channels:
        tag = template_tag if template_tag is not None else chan
        dt_tag = dpdi_tag if dpdi_tag is not None else chan

        template, time_array, metadata = filter_data.get_template(
            chan, tag=tag, return_metadata=True
        )
        if template.ndim > 1:
            template = np.squeeze(template)
            if template.ndim > 1:
                template = template[0]

        pretrigger_msec = metadata.get('pretrigger_length_msec', 0)
        pretrigger_samples = int(pretrigger_msec * 1e-3 * fs)

        dpdi, _ = filter_data.get_dpdi(channel=chan, poles=dpdi_poles, tag=dt_tag)
        energy_norm = qp.get_energy_normalization(
            time_array, template, dpdi=dpdi, lgc_ev=True
        )
        templates.append(template / energy_norm)

    templates = np.array(templates)

    if uniform_channel is not None:
        templates = np.tile(templates, (n_channels, 1))

    return templates, pretrigger_samples


def add_scaled_pulse(trace, template, start_sample, scale):
    """Add one scaled template to a trace, clipping at trace boundaries."""
    trace = np.asarray(trace)
    template = np.asarray(template)
    if trace.ndim != 1 or template.ndim != 1:
        raise ValueError('Trace and template must be one-dimensional arrays')
    if not isinstance(start_sample, (int, np.integer)):
        raise ValueError('start_sample must be an integer')

    start = int(start_sample)
    trace_start = max(start, 0)
    trace_end = min(start + len(template), len(trace))
    if trace_start >= trace_end:
        return

    template_start = trace_start - start
    template_end = template_start + trace_end - trace_start
    trace[trace_start:trace_end] += (
        template[template_start:template_end] * scale
    )


def group_quanta_clusters(times_us, energies_eV, window_us):
    """
    Group per-quanta arrival times into gap-based clusters.

    Quanta are sorted by arrival time; a cluster continues while the gap
    between consecutive quanta is at most ``window_us`` and the first gap
    exceeding it starts a new cluster. This mirrors TES resolvability:
    quanta arriving within roughly the pulse rise time merge into one
    unresolvable pulse, while a quanta landing on a previous pulse's tail
    (gap >> rise time) stays a separate resolvable pulse.

    Parameters
    ----------
    times_us : array-like of float
        Per-quanta arrival times in µs, in any order.
    energies_eV : array-like of float
        Per-quanta energies in eV, aligned with ``times_us``.
    window_us : float
        Maximum consecutive-quanta gap in µs that stays within one cluster.

    Returns
    -------
    onset_times_us : np.ndarray of float64
        First-quanta arrival time of each cluster.
    cluster_energies_eV : np.ndarray of float64
        Summed energy of each cluster.
    cluster_counts : np.ndarray of int64
        Number of quanta in each cluster.
    """
    times = np.asarray(times_us, dtype=np.float64)
    energies = np.asarray(energies_eV, dtype=np.float64)
    window = _validate_finite_number('window_us', window_us,
                                     strictly_positive=True)
    if times.ndim != 1 or energies.ndim != 1 or times.shape != energies.shape:
        raise ValueError('times_us and energies_eV must be aligned 1D arrays')
    if times.size and not (np.all(np.isfinite(times))
                           and np.all(np.isfinite(energies))):
        raise ValueError('times_us and energies_eV must be finite')

    if times.size == 0:
        return (np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.int64))

    order = np.argsort(times, kind='stable')
    sorted_times = times[order]
    sorted_energies = energies[order]

    # A gap strictly greater than the window ends the cluster; a gap of
    # exactly window_us stays merged.
    split_after = np.flatnonzero(np.diff(sorted_times) > window)
    starts = np.concatenate(([0], split_after + 1))
    stops = np.concatenate((split_after + 1, [sorted_times.size]))

    onset_times_us = sorted_times[starts]
    cluster_energies_eV = np.add.reduceat(sorted_energies, starts)
    cluster_counts = (stops - starts).astype(np.int64)
    return onset_times_us, cluster_energies_eV, cluster_counts


class ChannelSmearer:
    """
    Per-channel Gaussian energy smearing with per-channel grouping windows.

    Each channel resolves to a configuration dict with keys ``mode``
    ('relative' or 'absolute'), the sigma matching that mode
    (``sigma_frac`` or ``sigma_eV``, >= 0), and ``char_time_us`` (> 0).
    See resolve_channel_smearing for how the resolved configs are built.

    Draw-order contract: for reproducible runs, callers draw one vectorized
    normal sample per sensor per event, in sensor order, over that sensor's
    cluster energies in time order. Empty inputs consume no draws.
    """

    def __init__(self, channel_configs):
        configs = list(channel_configs)
        if not configs:
            raise ValueError('channel_configs must contain at least one channel')
        self._configs = []
        for channel_idx, config in enumerate(configs):
            mode = config.get('mode')
            if mode not in SMEARING_MODES:
                raise ValueError(
                    f'channel {channel_idx}: smearing.mode must be one of '
                    f'{SMEARING_MODES}, got {mode!r}'
                )
            sigma_name = 'sigma_eV' if mode == 'absolute' else 'sigma_frac'
            sigma = config.get(sigma_name)
            if sigma is None:
                raise ValueError(
                    f'channel {channel_idx}: smearing.{sigma_name} is '
                    f'required when smearing.mode is {mode}'
                )
            sigma = _validate_finite_number(f'smearing.{sigma_name}', sigma)
            if sigma < 0:
                raise ValueError(
                    f'smearing.{sigma_name} must be nonnegative, got {sigma}'
                )
            window = config.get('char_time_us')
            if window is None:
                raise ValueError(
                    f'channel {channel_idx}: smearing.char_time_us is required'
                )
            window = _validate_finite_number('smearing.char_time_us', window,
                                             strictly_positive=True)
            self._configs.append({
                'mode': mode,
                'sigma': float(sigma),
                'char_time_us': float(window),
            })

    def group_window_us(self, channel_idx):
        """Return the cluster window in µs for one channel."""
        return self._configs[channel_idx]['char_time_us']

    def smear(self, channel_idx, rng, energies_eV):
        """
        Smear cluster energies once per cluster for one channel.

        absolute mode: E + N(0, sigma_eV); relative mode: E * (1 + N(0,
        sigma_frac)). Results are clamped at >= 0. Zero sigma is an exact
        identity and consumes no RNG draws; empty input consumes no draws.
        """
        energies = np.asarray(energies_eV, dtype=np.float64)
        if energies.size == 0:
            return energies.copy()
        config = self._configs[channel_idx]
        if config['sigma'] == 0.0:
            return np.maximum(energies, 0.0)
        draws = rng.normal(0.0, config['sigma'], size=energies.shape)
        if config['mode'] == 'absolute':
            smeared = energies + draws
        else:
            smeared = energies * (1.0 + draws)
        return np.maximum(smeared, 0.0)


def sample_bounded_power_law(rng, size, energy_min_ev, energy_max_ev,
                             power_law_index):
    """Sample energies in eV from a bounded differential spectrum E^-alpha."""
    if (not isinstance(size, (int, np.integer)) or isinstance(size, bool)
            or size < 0):
        raise ValueError('size must be a nonnegative integer')

    energy_min_ev = _validate_finite_number(
        'energy_min_ev', energy_min_ev, strictly_positive=True
    )
    energy_max_ev = _validate_finite_number('energy_max_ev', energy_max_ev)
    power_law_index = _validate_finite_number(
        'power_law_index', power_law_index
    )
    if energy_max_ev <= energy_min_ev:
        raise ValueError('energy_max_ev must be greater than energy_min_ev')

    uniform = rng.random(int(size))
    if power_law_index == 1:
        return energy_min_ev * (energy_max_ev / energy_min_ev) ** uniform

    beta = 1.0 - power_law_index
    bounds = np.array([energy_min_ev ** beta, energy_max_ev ** beta])
    return (bounds[0] + uniform * (bounds[1] - bounds[0])) ** (1.0 / beta)


def generate_lee_events(n_channels, n_samples, fs, rate_hz, energy_min_ev,
                        energy_max_ev, power_law_index, pretrigger_samples,
                        rng):
    """Generate independent per-channel LEE times and energies for one trace."""
    for name, value in [('n_channels', n_channels), ('n_samples', n_samples),
                        ('pretrigger_samples', pretrigger_samples)]:
        if (not isinstance(value, (int, np.integer)) or isinstance(value, bool)
                or value < 0 or (name != 'pretrigger_samples' and value == 0)):
            raise ValueError(f'{name} must be a nonnegative integer'
                             + ('' if name == 'pretrigger_samples'
                                else ' greater than zero'))
    _validate_finite_number('fs', fs, strictly_positive=True)
    _validate_finite_number('rate_hz', rate_hz)
    if rate_hz < 0:
        raise ValueError('rate_hz must be nonnegative')

    n_samples = int(n_samples)
    duration_s = n_samples / fs
    events = []
    for _ in range(int(n_channels)):
        count = int(rng.poisson(rate_hz * duration_s))
        times_s = rng.uniform(0.0, duration_s, size=count)
        onset_samples = np.minimum(
            np.floor(times_s * fs).astype(np.int64), n_samples - 1
        )
        energies_eV = sample_bounded_power_law(
            rng, count, energy_min_ev, energy_max_ev, power_law_index
        )
        events.append({
            'onset_samples': onset_samples,
            'start_samples': onset_samples - int(pretrigger_samples),
            'energies_eV': energies_eV,
        })
    return events


def inject_lee_events(traces, scaled_templates, events):
    """Inject generated LEE events in floating-point current units."""
    if traces.ndim != 2 or scaled_templates.ndim != 2:
        raise ValueError('Traces and templates must be two-dimensional arrays')
    if len(events) != traces.shape[0] or scaled_templates.shape[0] != traces.shape[0]:
        raise ValueError('Events and templates must match the channel count')

    for channel_idx, channel_events in enumerate(events):
        start_samples = channel_events['start_samples']
        energies_eV = channel_events['energies_eV']
        if len(start_samples) != len(energies_eV):
            raise ValueError('Each LEE start sample must have an energy')
        for start_sample, energy_eV in zip(start_samples, energies_eV):
            add_scaled_pulse(
                traces[channel_idx], scaled_templates[channel_idx],
                int(start_sample), energy_eV
            )


def sample_event_times(rng, rate_hz, n_samples, fs):
    """
    Draw Poisson event onsets for one population over one trace.

    The event count is Poisson(rate_hz * n_samples / fs) and onsets are
    uniform over the trace duration, floored to samples and clamped to the
    last sample. When ``rate_hz`` is 0 the population is cleanly disabled:
    an empty array is returned before any RNG draws are consumed. A
    negative rate raises ValueError.

    Returns
    -------
    onset_samples : np.ndarray of int64
    """
    rate = _validate_finite_number('rate_hz', rate_hz)
    if rate < 0:
        raise ValueError('rate_hz must be nonnegative, got %r' % (rate_hz,))
    if (not isinstance(n_samples, (int, np.integer))
            or isinstance(n_samples, bool) or n_samples <= 0):
        raise ValueError('n_samples must be a positive integer')
    _validate_finite_number('fs', fs, strictly_positive=True)

    if rate == 0.0:
        return np.empty(0, dtype=np.int64)

    duration_s = int(n_samples) / fs
    count = int(rng.poisson(rate * duration_s))
    if count == 0:
        return np.empty(0, dtype=np.int64)
    times_s = rng.uniform(0.0, duration_s, size=count)
    return np.minimum(
        np.floor(times_s * fs).astype(np.int64), int(n_samples) - 1
    )


def resolve_fixed_onset(onset_fraction, n_samples, pretrigger_samples):
    """
    Resolve a deterministic per-trace pulse onset sample.

    Used by the fixed-timing signal mode of
    scripts/continuous_trace_generation.py: one pulse per trace, always at
    the same sample. The onset is ``round(onset_fraction * n_samples)`` and
    must leave at least ``pretrigger_samples`` baseline samples before the
    pulse start (the template begins ``pretrigger_samples`` before the
    onset), so a fraction that would clip the pulse front raises
    ValueError.

    Parameters
    ----------
    onset_fraction : float
        Pulse position as a fraction of the trace, in [0, 1).
    n_samples : int
        Trace length in samples (positive).
    pretrigger_samples : int
        Baseline samples preceding the pulse onset (nonnegative).

    Returns
    -------
    onset_sample : int
    """
    if (not isinstance(n_samples, (int, np.integer))
            or isinstance(n_samples, bool) or n_samples <= 0):
        raise ValueError('n_samples must be a positive integer')
    if (not isinstance(pretrigger_samples, (int, np.integer))
            or isinstance(pretrigger_samples, bool) or pretrigger_samples < 0):
        raise ValueError('pretrigger_samples must be a nonnegative integer')
    fraction = _validate_finite_number('onset_fraction', onset_fraction)
    if fraction < 0.0 or fraction >= 1.0:
        raise ValueError(
            f'onset_fraction must be in [0, 1), got {onset_fraction!r}'
        )
    onset = int(round(fraction * int(n_samples)))
    if onset < int(pretrigger_samples):
        raise ValueError(
            f'onset_fraction {fraction:g} places the pulse onset at sample '
            f'{onset}, inside the {pretrigger_samples}-sample pretrigger '
            f'(the pulse front would be clipped); increase onset_fraction'
        )
    return onset


def sample_device_positions(rng, count, size_xyz_mm):
    """
    Uniform random positions in a cuboid device, centered at the origin.

    Parameters
    ----------
    rng : np.random.Generator
    count : int
        Number of positions to draw.
    size_xyz_mm : sequence of three positive finite lengths
        Cuboid side lengths in mm.

    Returns
    -------
    positions : np.ndarray, shape (count, 3), float64
        Positions in mm, each coordinate uniform within its side.
    """
    if (not isinstance(count, (int, np.integer)) or isinstance(count, bool)
            or count < 0):
        raise ValueError('count must be a nonnegative integer')
    sizes = np.asarray(size_xyz_mm, dtype=np.float64)
    if (sizes.shape != (3,) or not np.all(np.isfinite(sizes))
            or np.any(sizes <= 0)):
        raise ValueError('size_xyz_mm must be three positive finite lengths')
    return rng.uniform(-sizes / 2.0, sizes / 2.0, size=(int(count), 3))


SMEAR_YAML_TO_CLI = {
    'mode': 'smear_mode',
    'sigma_eV': 'smear_sigma_ev',
    'sigma_frac': 'smear_sigma_frac',
    'char_time_us': 'smear_char_time_us',
    'seed': 'smear_seed',
}
# Per-channel entries may override any parameter except the global seed.
SMEAR_CHANNEL_FIELDS = set(SMEAR_YAML_TO_CLI) - {'seed'}


def resolve_smearing_settings(args):
    """
    Resolve CLI-over-YAML smearing settings.

    Reads the optional top-level ``smearing:`` section of the same
    --processing-setup YAML that resolve_lee_settings reads ``lee:`` from.
    Validation is unconditional (invalid values raise even when smearing is
    disabled), mirroring resolve_lee_settings. Supplying --smear-*
    parameters alone does not enable smearing.

    Returns a dict with keys 'enabled', 'mode', 'sigma_eV', 'sigma_frac',
    'char_time_us', 'seed' (any of which may be None), and 'channels' (the
    raw per-channel override mapping).
    """
    yaml_config = {}
    if args.processing_setup is not None:
        yaml_config = load_yaml_config(args.processing_setup)
        if yaml_config is None:
            yaml_config = {}
        if not isinstance(yaml_config, dict):
            raise ValueError('Processing setup must contain a YAML mapping')

    # A present-but-null section (key with nothing but comments under it)
    # parses as None and means "not configured".
    yaml_smear = yaml_config.get('smearing') or {}
    if not isinstance(yaml_smear, dict):
        raise ValueError(
            "The processing YAML 'smearing' section must be a mapping"
        )
    unknown_keys = set(yaml_smear) - set(SMEAR_YAML_TO_CLI) - {'enabled', 'channels'}
    if unknown_keys:
        raise ValueError(
            'Unknown smearing YAML parameter(s): '
            + ', '.join(sorted(unknown_keys))
        )
    if 'enabled' in yaml_smear and not isinstance(yaml_smear['enabled'], bool):
        raise ValueError('smearing.enabled must be true or false')

    channels_section = yaml_smear.get('channels') or {}
    if not isinstance(channels_section, dict):
        raise ValueError(
            "The smearing YAML 'channels' section must be a mapping"
        )
    for channel_name, channel_config in channels_section.items():
        if not isinstance(channel_config, dict):
            raise ValueError(
                f'The smearing YAML entry for {channel_name} must be a mapping'
            )
        unknown_channel_keys = set(channel_config) - SMEAR_CHANNEL_FIELDS
        if unknown_channel_keys:
            raise ValueError(
                f'Unknown smearing YAML parameter(s) for {channel_name}: '
                + ', '.join(sorted(unknown_channel_keys))
            )

    enabled = getattr(args, 'enable_smearing', None)
    if enabled is None:
        enabled = yaml_smear.get('enabled', False)

    settings = {'enabled': bool(enabled), 'channels': channels_section}
    for yaml_name, cli_name in SMEAR_YAML_TO_CLI.items():
        value = getattr(args, cli_name, None)
        if value is None:
            value = yaml_smear.get(yaml_name)
        settings[yaml_name] = value

    if settings['mode'] is not None:
        if settings['mode'] not in SMEARING_MODES:
            raise ValueError(
                f'smearing.mode must be one of {SMEARING_MODES}, '
                f'got {settings["mode"]!r}'
            )
        settings['mode'] = str(settings['mode'])
    for name in ('sigma_eV', 'sigma_frac'):
        if settings[name] is not None:
            settings[name] = _validate_finite_number(
                f'smearing.{name}', settings[name]
            )
            if settings[name] < 0:
                raise ValueError(f'smearing.{name} must be nonnegative')
    if settings['char_time_us'] is not None:
        settings['char_time_us'] = _validate_finite_number(
            'smearing.char_time_us', settings['char_time_us'],
            strictly_positive=True,
        )
    seed = settings['seed']
    if seed is not None:
        if (not isinstance(seed, (int, np.integer))
                or isinstance(seed, (bool, np.bool_)) or seed < 0):
            raise ValueError('smearing.seed must be a nonnegative integer')
        settings['seed'] = int(seed)

    return settings


def resolve_channel_smearing(settings, channel_names):
    """
    Merge top-level smearing settings with per-channel overrides.

    Returns one resolved config dict per channel name (same order), with
    keys 'mode', 'sigma_eV', 'sigma_frac', and 'char_time_us'. Unspecified
    mode defaults to 'relative'. Raises ValueError on channel names that do
    not exist in the HeRM file (typo detection) and, when smearing is
    enabled, on channels whose resolved configuration is incomplete.
    """
    channels_section = settings.get('channels', {})
    unknown = set(channels_section) - set(channel_names)
    if unknown:
        raise ValueError(
            'Unknown smearing channel name(s): ' + ', '.join(sorted(unknown))
            + '; valid names: ' + ', '.join(channel_names)
        )

    resolved = []
    for channel_name in channel_names:
        override = channels_section.get(channel_name, {})
        config = {
            'mode': override.get('mode', settings['mode']),
            'sigma_eV': override.get('sigma_eV', settings['sigma_eV']),
            'sigma_frac': override.get('sigma_frac', settings['sigma_frac']),
            'char_time_us': override.get('char_time_us',
                                         settings['char_time_us']),
        }
        for name in ('sigma_eV', 'sigma_frac'):
            if config[name] is not None:
                config[name] = _validate_finite_number(
                    f'smearing.{name}', config[name]
                )
                if config[name] < 0:
                    raise ValueError(
                        f'smearing.{name} must be nonnegative'
                    )
        if config['char_time_us'] is not None:
            config['char_time_us'] = _validate_finite_number(
                'smearing.char_time_us', config['char_time_us'],
                strictly_positive=True,
            )
        if config['mode'] is None:
            config['mode'] = 'relative'
        if config['mode'] not in SMEARING_MODES:
            raise ValueError(
                f'{channel_name}: smearing.mode must be one of '
                f'{SMEARING_MODES}, got {config["mode"]!r}'
            )
        if settings['enabled']:
            sigma_name = ('sigma_eV' if config['mode'] == 'absolute'
                          else 'sigma_frac')
            if config[sigma_name] is None:
                raise ValueError(
                    f'{channel_name}: smearing.{sigma_name} is required '
                    f'when smearing.mode is {config["mode"]}'
                )
            if config['char_time_us'] is None:
                raise ValueError(
                    f'{channel_name}: smearing.char_time_us is required'
                )
        resolved.append(config)
    return resolved


LEE_TRUTH_DTYPES = {
    'global_event_idx': 'u8',
    'series_num': 'u8',
    'event_in_series': 'u4',
    'channel_idx': 'u2',
    'onset_sample': 'i8',
    'energy_eV': 'f8',
    'event_start_epoch_s': 'f8',
}


class _TruthTableWriter:
    """
    Base class for extensible per-pulse HDF5 truth tables written during
    generation. Subclasses define FILE_NAME, GROUP_NAME, DTYPES, and
    ONSET_CONVENTION, and pass equal-length column dicts to _write_rows.
    """

    FILE_NAME = None
    GROUP_NAME = None
    DTYPES = None
    ONSET_CONVENTION = None

    def __init__(self, save_path, channel_names, fs, n_samples,
                 n_events_per_series, pretrigger_samples, extra_attrs=None):
        salting_path = os.path.join(save_path, 'salting')
        os.makedirs(salting_path, exist_ok=True)
        self.path = os.path.join(salting_path, self.FILE_NAME)
        self._file = h5py.File(self.path, 'x')
        self._group = self._file.create_group(self.GROUP_NAME)
        self._n_rows = 0

        self._file.attrs['schema_version'] = 1
        self._file.attrs['fs_Hz'] = float(fs)
        self._file.attrs['event_length_samples'] = int(n_samples)
        self._file.attrs['n_events_per_series'] = int(n_events_per_series)
        self._file.attrs['pretrigger_samples'] = int(pretrigger_samples)
        self._file.attrs['onset_convention'] = self.ONSET_CONVENTION
        self._file.attrs.create(
            'channel_names', np.asarray(channel_names, dtype=object),
            dtype=h5py.string_dtype('utf-8')
        )
        for name, value in (extra_attrs or {}).items():
            self._file.attrs[name] = value
        for name, dtype in self.DTYPES.items():
            self._group.create_dataset(
                name, shape=(0,), maxshape=(None,), chunks=True, dtype=dtype
            )

    @property
    def n_rows(self):
        return self._n_rows

    def _write_rows(self, row_data):
        """Append one dict of equal-length 1D value arrays to the table."""
        n_rows = int(next(iter(row_data.values())).size)
        if n_rows == 0:
            return 0
        first = self._n_rows
        stop = first + n_rows
        for name, values in row_data.items():
            self._group[name].resize(stop, axis=0)
            self._group[name][first:stop] = values
        self._n_rows = stop
        return n_rows

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class LEETruthWriter(_TruthTableWriter):
    """Write one extensible, per-pulse LEE truth table during generation."""

    FILE_NAME = 'lee_truth.hdf5'
    GROUP_NAME = 'lee_truth'
    DTYPES = LEE_TRUTH_DTYPES
    ONSET_CONVENTION = (
        'sampled onset sample before template pretrigger subtraction'
    )

    def __init__(self, save_path, channel_names, fs, n_samples,
                 n_events_per_series, pretrigger_samples):
        super().__init__(save_path, channel_names, fs, n_samples,
                         n_events_per_series, pretrigger_samples)

    def append(self, global_event_idx, series_num, event_in_series,
               event_start_epoch_s, events):
        """Append all per-channel events for one generated waveform event."""
        channel_data = []
        for channel_idx, channel_events in enumerate(events):
            onsets = np.asarray(
                channel_events['onset_samples'], dtype=np.int64
            )
            energies = np.asarray(
                channel_events['energies_eV'], dtype=np.float64
            )
            if onsets.ndim != 1 or energies.shape != onsets.shape:
                raise ValueError('LEE onset and energy arrays must be aligned 1D arrays')
            channel_data.append((channel_idx, onsets, energies))

        counts = np.array([len(onsets) for _, onsets, _ in channel_data])
        n_rows = int(np.sum(counts))
        if n_rows == 0:
            return 0

        channel_indices = np.concatenate([
            np.full(count, channel_idx, dtype=np.uint16)
            for (channel_idx, _, _), count in zip(channel_data, counts)
        ])
        row_data = {
            'global_event_idx': np.full(n_rows, global_event_idx, dtype=np.uint64),
            'series_num': np.full(n_rows, series_num, dtype=np.uint64),
            'event_in_series': np.full(n_rows, event_in_series, dtype=np.uint32),
            'channel_idx': channel_indices,
            'onset_sample': np.concatenate([
                onsets for _, onsets, _ in channel_data
            ]),
            'energy_eV': np.concatenate([
                energies for _, _, energies in channel_data
            ]),
            'event_start_epoch_s': np.full(
                n_rows, event_start_epoch_s, dtype=np.float64
            ),
        }
        return self._write_rows(row_data)


PULSE_TRUTH_DTYPES = {
    'global_event_idx': 'u8',
    'series_num': 'u8',
    'event_in_series': 'u4',
    'channel_idx': 'u2',
    'onset_sample': 'i8',
    'energy_smeared_eV': 'f8',
    'energy_raw_eV': 'f8',
    'n_quanta': 'u4',
    'event_start_epoch_s': 'f8',
}


class PulseTruthWriter(_TruthTableWriter):
    """
    Truth table of the grouped+smeared HeRM pulses actually injected.

    One row per cluster record returned by inject_pulses (with a smearer):
    the smeared energy added to the trace, the pre-smear summed quanta
    energy, and the stored quanta count (weighted downsampled QPs count
    once each). HeRM-derived clustered pulses only; native LEE pulses are
    recorded separately in lee_truth.hdf5.
    """

    FILE_NAME = 'pulse_truth.hdf5'
    GROUP_NAME = 'pulse_truth'
    DTYPES = PULSE_TRUTH_DTYPES
    ONSET_CONVENTION = (
        'HeRM arrival onset sample + trigger_offset, '
        'before template pretrigger subtraction'
    )

    def __init__(self, save_path, channel_names, fs, n_samples,
                 n_events_per_series, pretrigger_samples,
                 trigger_offset_samples, smearing_config=None):
        extra_attrs = {
            'trigger_offset_samples': int(trigger_offset_samples),
            'smearing_config_json': json.dumps(
                smearing_config if smearing_config is not None else []
            ),
        }
        super().__init__(save_path, channel_names, fs, n_samples,
                         n_events_per_series, pretrigger_samples,
                         extra_attrs=extra_attrs)

    def append(self, global_event_idx, series_num, event_in_series,
               event_start_epoch_s, clusters):
        """
        Append the cluster records of one generated waveform event.

        ``clusters`` is the list of dicts returned by inject_pulses. Rows
        are sorted by (channel_idx, onset_sample) for deterministic output.
        Returns the number of rows added.
        """
        if len(clusters) == 0:
            return 0
        channel_indices = np.array(
            [cluster['channel_idx'] for cluster in clusters], dtype=np.uint16
        )
        onset_samples = np.array(
            [cluster['onset_sample'] for cluster in clusters], dtype=np.int64
        )
        order = np.lexsort((onset_samples, channel_indices))

        def column(name, dtype):
            values = np.array(
                [cluster[name] for cluster in clusters], dtype=dtype
            )
            return values[order]

        row_data = {
            'global_event_idx': np.full(
                len(clusters), global_event_idx, dtype=np.uint64
            ),
            'series_num': np.full(
                len(clusters), series_num, dtype=np.uint64
            ),
            'event_in_series': np.full(
                len(clusters), event_in_series, dtype=np.uint32
            ),
            'channel_idx': channel_indices[order],
            'onset_sample': onset_samples[order],
            'energy_smeared_eV': column('energy_smeared_eV', np.float64),
            'energy_raw_eV': column('energy_raw_eV', np.float64),
            'n_quanta': column('n_quanta', np.uint32),
            'event_start_epoch_s': np.full(
                len(clusters), event_start_epoch_s, dtype=np.float64
            ),
        }
        return self._write_rows(row_data)


EVENT_TRUTH_DTYPES = {
    'global_event_idx': 'u8',
    'series_num': 'u8',
    'event_in_series': 'u4',
    'channel_idx': 'u2',
    'onset_sample': 'i8',
    'energy_raw_eV': 'f8',
    'energy_smeared_eV': 'f8',
    'event_start_epoch_s': 'f8',
    'population': h5py.special_dtype(vlen=str),
    'position_x_mm': 'f8',
    'position_y_mm': 'f8',
    'position_z_mm': 'f8',
}

EVENT_POPULATIONS = ('signal', 'signal_light', 'lee_shared', 'lee_single')


class EventTruthWriter(_TruthTableWriter):
    """
    Per-pulse truth table for continuous spectrum-sampled generation.

    One row per injected pulse (population x channel): the raw and smeared
    energy, the sampled onset, and — when a ``device:`` section is
    configured — the uniform-in-cuboid event position (identical for every
    channel of one event; NaN otherwise). The ``population`` column is one
    of EVENT_POPULATIONS: 'signal', 'lee_shared', or 'lee_single'.
    """

    FILE_NAME = 'event_truth.hdf5'
    GROUP_NAME = 'event_truth'
    DTYPES = EVENT_TRUTH_DTYPES
    ONSET_CONVENTION = (
        'sampled onset sample before template pretrigger subtraction'
    )

    def __init__(self, save_path, channel_names, fs, n_samples,
                 n_events_per_series, pretrigger_samples, *,
                 config_json=None, device_json=None):
        extra_attrs = {'trigger_offset_samples': 0}
        if config_json is not None:
            extra_attrs['config_json'] = config_json
        if device_json is not None:
            extra_attrs['device_json'] = device_json
        super().__init__(save_path, channel_names, fs, n_samples,
                         n_events_per_series, pretrigger_samples,
                         extra_attrs=extra_attrs)

    def append(self, global_event_idx, series_num, event_in_series,
               event_start_epoch_s, rows):
        """
        Append the pulse rows of one generated waveform event.

        ``rows`` is a list of dicts with keys 'population' (one of
        EVENT_POPULATIONS), 'channel_idx', 'onset_sample',
        'energy_raw_eV', 'energy_smeared_eV', and optional 'position_mm'
        (length-3 sequence). Rows are sorted by (channel_idx,
        onset_sample) for deterministic output. Returns the number of rows
        added.
        """
        if len(rows) == 0:
            return 0

        for row in rows:
            if row.get('population') not in EVENT_POPULATIONS:
                raise ValueError(
                    f"population must be one of {EVENT_POPULATIONS}, "
                    f"got {row.get('population')!r}"
                )

        channel_indices = np.array(
            [row['channel_idx'] for row in rows], dtype=np.uint16
        )
        onset_samples = np.array(
            [row['onset_sample'] for row in rows], dtype=np.int64
        )
        order = np.lexsort((onset_samples, channel_indices))

        positions = np.full((len(rows), 3), np.nan, dtype=np.float64)
        for row_idx, row in enumerate(rows):
            position = row.get('position_mm')
            if position is not None:
                position = np.asarray(position, dtype=np.float64)
                if position.shape != (3,):
                    raise ValueError(
                        'position_mm must have exactly three components'
                    )
                positions[row_idx] = position

        populations = np.array(
            [row['population'] for row in rows], dtype=object
        )

        def column(name, dtype):
            values = np.array([row[name] for row in rows], dtype=dtype)
            return values[order]

        row_data = {
            'global_event_idx': np.full(
                len(rows), global_event_idx, dtype=np.uint64
            ),
            'series_num': np.full(len(rows), series_num, dtype=np.uint64),
            'event_in_series': np.full(
                len(rows), event_in_series, dtype=np.uint32
            ),
            'channel_idx': channel_indices[order],
            'onset_sample': onset_samples[order],
            'energy_raw_eV': column('energy_raw_eV', np.float64),
            'energy_smeared_eV': column('energy_smeared_eV', np.float64),
            'event_start_epoch_s': np.full(
                len(rows), event_start_epoch_s, dtype=np.float64
            ),
            'population': populations[order],
            'position_x_mm': positions[:, 0][order],
            'position_y_mm': positions[:, 1][order],
            'position_z_mm': positions[:, 2][order],
        }
        return self._write_rows(row_data)


def traces_to_adc(traces):
    """Convert TES current traces to int16 ADC counts."""
    traces *= 1e6
    traces /= 10
    traces *= 2**16
    return np.clip(traces, -32768, 32767).astype(np.int16)


__all__ = [
    'SMEARING_MODES',
    'SMEAR_YAML_TO_CLI',
    'SMEAR_CHANNEL_FIELDS',
    'LEE_TRUTH_DTYPES',
    'PULSE_TRUTH_DTYPES',
    'EVENT_TRUTH_DTYPES',
    'EVENT_POPULATIONS',
    'ChannelSmearer',
    'LEETruthWriter',
    'PulseTruthWriter',
    'EventTruthWriter',
    '_TruthTableWriter',
    '_validate_finite_number',
    'add_scaled_pulse',
    'generate_lee_events',
    'group_quanta_clusters',
    'inject_lee_events',
    'load_scaled_templates',
    'resolve_channel_smearing',
    'resolve_fixed_onset',
    'resolve_smearing_settings',
    'sample_bounded_power_law',
    'sample_device_positions',
    'sample_event_times',
    'traces_to_adc',
]


# ---------------------------------------------------------------------------
# Continuous-data output (shared by every generator)
# ---------------------------------------------------------------------------

MIN_SERIES_LENGTH_SEC = 1.0


def resolve_events_per_series(series_length_sec, event_length_sec):
    """Events per series, validating the series length.

    Series are named from their start time at whole-second resolution
    (``I9_D%Y%m%d_T%H%M%S``), so series shorter than 1 s would share a name
    and pytesdaq would silently overwrite the earlier series' files while
    the truth sidecars kept rows for the lost events. Such lengths are
    rejected, as is a series length the event length does not divide.
    """
    if not series_length_sec >= MIN_SERIES_LENGTH_SEC:
        raise ValueError(
            f'series length ({series_length_sec:g} s) must be at least '
            f'{MIN_SERIES_LENGTH_SEC:g} s: series are named by their start '
            f'time to the second, so shorter series would overwrite each '
            f'other')
    ratio = series_length_sec / event_length_sec
    if not np.isclose(ratio, round(ratio)) or round(ratio) < 1:
        raise ValueError(
            f'Event length ({event_length_sec:g} s) does not evenly divide '
            f'series length ({series_length_sec:g} s)')
    return int(round(ratio))


def make_run_dir(save_root):
    """Create ``<save_root>/continuous_I9_<now>`` and return
    (save_path, start_time). start_time (now + 1 s, at whole-second
    resolution) is the epoch origin of the first trace."""
    stamp = time_to_string(datetime.datetime.now())
    save_path = save_root.rstrip('/') + '/continuous_I9_' + stamp
    os.makedirs(save_path, exist_ok=True)
    start_time = string_to_time(stamp) + datetime.timedelta(seconds=1)
    return save_path, start_time


class ContinuousSeriesWriter:
    """Write traces as continuous-acquisition pytesdaq data.

    A new series (``I9_<timestamp>``) starts every ``n_events_per_series``
    events, and a new dump within the series once the current dump holds
    more than ``filesize_lim_GB`` of trace data. Every file is named
    ``cont_I9_<series>_F<dump>.hdf5`` and, like real data, stores the
    absolute ``<save_path>/cont`` path in ``attrs['prefix']``. Each event
    carries ``event_time``: the epoch at the start of its trace, increasing
    by the event length across dumps and series (detprocess requires it).

    pytesdaq's H5Writer has no public API for two things done here, so they
    go through its private members (checked in __init__ so a pytesdaq
    change fails loudly instead of writing bad files):

    * ``_nb_events_per_dump_max``: H5Writer re-opens a file on its own after
      1000 events with prefix=None, which drops the 'cont_' file prefix and
      crashes h5py on attrs['prefix'] = None. The cap is raised to the
      series length so every dump goes through ``_start_dump`` below.
    * ``_open_file`` / ``_current_file``: needed to open a dump eagerly and
      overwrite attrs['prefix'] with the absolute path.
    """

    PREFIX = 'cont'
    _PRIVATE_API = ('_nb_events_per_dump_max', '_open_file', '_current_file')

    def __init__(self, save_path, start_time, *, n_channels, fs, comment,
                 event_length_sec, series_length_sec, n_events_per_series,
                 filesize_lim_GB):
        self._writer = H5Writer()
        resolve_events_per_series(series_length_sec, event_length_sec)
        missing = [a for a in self._PRIVATE_API if not hasattr(self._writer, a)]
        if missing:
            raise RuntimeError(
                'pytesdaq H5Writer no longer has ' + ', '.join(missing)
                + '; update ContinuousSeriesWriter in pytessim/core/tracegen.py')
        self._writer._nb_events_per_dump_max = n_events_per_series
        self.save_path = save_path
        self.start_time = start_time
        self.start_epoch = start_time.timestamp()
        self._n_channels = n_channels
        self._fs = fs
        self._comment = comment
        self._event_length_sec = event_length_sec
        self._series_length_sec = series_length_sec
        self._n_events_per_series = n_events_per_series
        self._dump_limit_bytes = filesize_lim_GB * 1e9
        self._dump_bytes = 0
        self.file_metadata = self._adc_metadata = self._det_metadata = None

    @property
    def series_num(self):
        return int(self.file_metadata['series_num'])

    def write_event(self, event_idx, time_offset_sec, data):
        """Write event ``event_idx`` whose trace starts ``time_offset_sec``
        after start_time; opens new series/dumps as needed."""
        if event_idx % self._n_events_per_series == 0:
            if event_idx > 0:
                self._writer.close()
            series_string = time_to_string(
                self.start_time + datetime.timedelta(seconds=time_offset_sec))
            self._writer.initialize('I9_' + series_string,
                                    data_path=self.save_path)
            (self.file_metadata, self._adc_metadata,
             self._det_metadata) = gen_metadata(
                self._n_channels, comment=self._comment, fs=self._fs,
                sec_per_event=self._event_length_sec,
                sec_per_series=self._series_length_sec,
                dataset_start_epoch=self.start_epoch,
                series_string=series_string,
                group_name=os.path.basename(self.save_path))
            self.file_metadata['series_start'] = int(
                self.start_epoch + time_offset_sec)
            self._start_dump(time_offset_sec)
        elif self._dump_bytes > self._dump_limit_bytes:
            self._writer.close()
            self.file_metadata['dump_num'] += 1
            self._start_dump(time_offset_sec)
        self._writer.write_event(data, dataset_metadata={
            'event_time': int(self.start_epoch + time_offset_sec)})
        self._dump_bytes += data.nbytes

    def _start_dump(self, time_offset_sec):
        self.file_metadata['timestamp'] = int(
            self.start_epoch + time_offset_sec)
        self._writer.set_metadata(
            file_metadata=self.file_metadata, adc_config=self._adc_metadata,
            detector_config=self._det_metadata)
        self._writer._open_file(prefix=self.PREFIX)
        self._writer._current_file.attrs['prefix'] = os.path.join(
            self.save_path, self.PREFIX)
        self._dump_bytes = 0

    def close(self):
        self._writer.close()
