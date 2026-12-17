#!/usr/bin/env python3
"""
Continuous trace generation for a scintillating GaAs substrate (1-2
phonon channels) with 1-2 coincident photon detectors (PPDs, 1-2 channels
each) above and/or below it.

Same machinery as continuous_trace_generation.py (Al2O3/Si): the signal:,
smearing:, and per-device lee_populations: YAML sections use the identical
schema and resolvers. Additions:

  - Each device (GaAs, PPD top, PPD bottom) has its own filter file
    (templates, PSD/CSD, dP/dI); noise is independent between devices and
    CSD-correlated within a 2-channel device.
  - Every signal event emits scintillation light (pytessim.core.scintillation):
    Poisson photon count from the light yield, escape from the crystal,
    per-event solid angle of each PPD from the sampled event position,
    PPD absorption, photon energies from the GaAs emission spectrum.
  - GaAs phonon energy = E - escaped light energy; PPD energy = absorbed
    photon energy, split by the PPD's collection_efficiency. PPD pulses
    share the signal onset (population 'signal_light' in event_truth).

All channels are written into one pytesdaq file in the order GaAs, top
PPD, bottom PPD. Truth: salting/event_truth.hdf5 (per pulse) and
salting/scintillation_truth.hdf5 (per signal event).

Example:
    python scripts/create_filter_file_GaAs_PPD.py
    python scripts/gaas_ppd_trace_generation.py \\
        --processing-setup inputs/run_config_GaAs.yaml \\
        --save-path ./outputs --event-length-sec 0.01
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
from pytessim.core.populations import (
    CHANNEL_NAME_RE, default_population_args, population_summary,
    resolve_lee_populations, resolve_signal_settings,
)
from pytessim.core.scintillation import (
    PPD_SIDES, ScintillationModel, ScintillationTruthWriter,
)
from pytessim.core.tracegen import (
    ChannelSmearer, EventTruthWriter, _validate_finite_number,
    add_scaled_pulse, load_scaled_templates, resolve_channel_smearing,
    resolve_fixed_onset, resolve_smearing_settings, sample_device_positions,
    sample_event_times, traces_to_adc,
)
from pytessim.utils import (
    gen_metadata, load_yaml_config, string_to_time, time_to_string,
)

TOP_KEYS = {'detectors', 'scintillation', 'signal', 'smearing'}
GAAS_FIELDS = {'filter_file', 'size_x_mm', 'size_y_mm', 'size_z_mm',
               'lee_populations'}
PPD_FIELDS = {'filter_file', 'size_x_mm', 'size_y_mm', 'gap_mm',
              'offset_x_mm', 'offset_y_mm', 'absorption_efficiency',
              'collection_efficiency', 'lee_populations'}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--processing-setup', dest='processing_setup', required=True)
    p.add_argument('--save-path', dest='save_path', required=True)
    p.add_argument('--time', dest='time', type=float, default=None,
                   help='run time [s]; exclusive with signal.n_events')
    p.add_argument('--signal-n-events', dest='signal_n_events', type=int,
                   default=None, help='overrides YAML signal.n_events')
    p.add_argument('--event-length-sec', dest='event_length_sec', type=float,
                   default=10)
    p.add_argument('--series-length-sec', dest='series_length_sec',
                   type=float, default=600)
    p.add_argument('--fs', dest='fs', type=float, default=1.25e6)
    p.add_argument('--max-events', dest='max_events', type=int, default=None)
    p.add_argument('--dpdi-poles', dest='dpdi_poles', type=int, default=2)
    p.add_argument('--no-noise', dest='no_noise', action='store_true')
    p.add_argument('--noise-seed', dest='noise_seed', type=int, default=None)
    p.add_argument('--filesize-lim-GB', dest='filesize_lim_GB', type=float,
                   default=1)
    p.add_argument('--comment', '-c', dest='comment',
                   default='GaAs + PPD scintillation trace generation')
    return p


def _check_keys(section, allowed, label):
    if not isinstance(section, dict):
        raise ValueError(f'{label} must be a mapping')
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f'Unknown {label} key(s): ' + ', '.join(sorted(unknown)))


def _read_filter_channels(path):
    with h5py.File(path, 'r') as h5:
        names = sorted(k for k in h5.keys() if CHANNEL_NAME_RE.match(k))
        shared_rate = h5.attrs.get('shared_lee_rate_hz')
    if not 1 <= len(names) <= 2:
        raise ValueError(f'{path}: need 1-2 channel_XX groups, found {names}')
    return names, shared_rate


def resolve_devices(yaml_config):
    """Return (gaas, ppds): dicts with filter info + geometry."""
    det = yaml_config.get('detectors')
    _check_keys(det, {'gaas', 'ppds'}, 'detectors')
    gaas_cfg = det.get('gaas')
    _check_keys(gaas_cfg, GAAS_FIELDS, 'detectors.gaas')
    size = [_validate_finite_number(f'detectors.gaas.size_{a}_mm',
                                    gaas_cfg.get(f'size_{a}_mm'), True)
            for a in 'xyz']
    names, shared = _read_filter_channels(gaas_cfg['filter_file'])
    gaas = {'name': 'gaas', 'filter_file': gaas_cfg['filter_file'],
            'channels': names, 'shared_rate': shared,
            'lee_populations': gaas_cfg.get('lee_populations') or {},
            'size_xyz_mm': size}

    ppds_cfg = det.get('ppds') or {}
    _check_keys(ppds_cfg, set(PPD_SIDES), 'detectors.ppds')
    if not ppds_cfg:
        raise ValueError('detectors.ppds needs a top and/or bottom PPD')
    ppds = []
    for side in PPD_SIDES:
        if side not in ppds_cfg:
            continue
        cfg = ppds_cfg[side]
        label = f'detectors.ppds.{side}'
        _check_keys(cfg, PPD_FIELDS, label)
        names, shared = _read_filter_channels(cfg['filter_file'])
        ppd = {'name': f'ppd_{side}', 'side': side,
               'filter_file': cfg['filter_file'], 'channels': names,
               'shared_rate': shared,
               'lee_populations': cfg.get('lee_populations') or {}}
        for key in ('size_x_mm', 'size_y_mm', 'gap_mm'):
            ppd[key] = _validate_finite_number(f'{label}.{key}', cfg.get(key), True)
        for key in ('offset_x_mm', 'offset_y_mm'):
            ppd[key] = _validate_finite_number(f'{label}.{key}', cfg.get(key, 0.0))
        ppd['absorption_efficiency'] = _validate_finite_number(
            f'{label}.absorption_efficiency', cfg.get('absorption_efficiency', 1.0))
        if not 0 <= ppd['absorption_efficiency'] <= 1:
            raise ValueError(f'{label}.absorption_efficiency must be in [0, 1]')
        ce = cfg.get('collection_efficiency',
                     [1.0 / len(names)] * len(names))
        ce = np.asarray(ce, dtype=float)
        if ce.shape != (len(names),) or np.any(ce < 0) or not np.isclose(ce.sum(), 1):
            raise ValueError(f'{label}.collection_efficiency must have one '
                             f'nonnegative entry per channel summing to 1')
        ppd['collection_efficiency'] = ce.tolist()
        ppds.append(ppd)
    return gaas, ppds


def main():
    args = build_parser().parse_args()
    yaml_config = load_yaml_config(args.processing_setup) or {}
    _check_keys(yaml_config, TOP_KEYS, 'processing YAML top-level')

    gaas, ppds = resolve_devices(yaml_config)
    devices = [gaas] + ppds
    offset = 0
    channel_map = {}
    for dev in devices:
        dev['offset'] = offset
        dev['global_idx'] = list(range(offset, offset + len(dev['channels'])))
        for local, g in zip(dev['channels'], dev['global_idx']):
            channel_map[f'channel_{g:02d}'] = f'{dev["name"]}/{local}'
        offset += len(dev['channels'])
    n_channels = offset
    channel_names = [f'channel_{i:02d}' for i in range(n_channels)]

    # --- timing ---
    sig_sec = yaml_config.get('signal') or {}
    n_fixed = (args.signal_n_events if args.signal_n_events is not None
               else sig_sec.get('n_events'))
    if (args.time is None) == (n_fixed is None):
        raise ValueError('give exactly one of --time or signal.n_events')
    n_samples = int(args.fs * args.event_length_sec)
    if n_fixed is not None:
        n_events = int(n_fixed)
    else:
        n_events = max(1, int(round(args.time / args.event_length_sec)))
        if args.max_events is not None:
            n_events = min(n_events, args.max_events)
    per_series = args.series_length_sec / args.event_length_sec
    if not np.isclose(per_series, round(per_series)):
        raise ValueError('event length must evenly divide series length')
    n_events_per_series = round(per_series)
    run_seconds = n_events * args.event_length_sec

    # --- populations (shared resolvers, per device; YAML only) ---
    yaml_args = default_population_args(
        processing_setup=args.processing_setup,
        signal_n_events=args.signal_n_events)
    signal_pop = resolve_signal_settings(
        yaml_args, {'signal': sig_sec},
        len(gaas['channels']), run_seconds)
    lee_pops = []   # (device, pop) with LOCAL channel indices
    for dev in devices:
        shared, singles = resolve_lee_populations(
            yaml_args,
            {'lee_populations': dev['lee_populations']},
            len(dev['channels']), run_seconds, dev['shared_rate'])
        for pop in ([shared] if shared else []) + singles:
            pop['label'] = f'{dev["name"]}.{pop["label"]}'
            lee_pops.append((dev, pop))

    scint = None
    if signal_pop is not None:
        scint = ScintillationModel(yaml_config.get('scintillation') or {},
                                   gaas['size_xyz_mm'], ppds)

    smear_settings = resolve_smearing_settings(yaml_args)
    resolved_smearing = resolve_channel_smearing(smear_settings, channel_names)
    smearer = smear_rng = None
    if smear_settings['enabled']:
        smearer = ChannelSmearer(resolved_smearing)
        smear_rng = np.random.default_rng(smear_settings['seed'])

    if args.noise_seed is not None:
        np.random.seed(args.noise_seed)

    # --- templates + noise per device ---
    templates = [None] * n_channels
    pretrig = [0] * n_channels
    for dev in devices:
        fd = FilterData()
        fd.load_hdf5(dev['filter_file'])
        tmpl, pre = load_scaled_templates(
            fd, dev['channels'], None, None, args.dpdi_poles, args.fs,
            len(dev['channels']))
        for k, g in enumerate(dev['global_idx']):
            templates[g] = tmpl[k]
            pretrig[g] = pre
        if not args.no_noise:
            nf = Noise_Factory(dev['filter_file'],
                               event_length_sec=args.event_length_sec, fs=args.fs)
            key = None
            if len(dev['channels']) == 2:
                key = '|'.join(dev['channels'])
                try:
                    nf.get_csd(key)
                    nf.initialize_factory(key)
                except Exception:
                    key = None
            if key is None:
                for ch in dev['channels']:
                    nf.initialize_factory(ch)
            dev['noise'] = (nf, key)

    fixed_onset = None
    if signal_pop is not None and signal_pop['timing'] == 'fixed':
        fixed_onset = resolve_fixed_onset(signal_pop['onset_fraction'],
                                          n_samples, max(pretrig))

    # --- output ---
    stamp = time_to_string(dt.datetime.now())
    save_path = args.save_path.rstrip('/') + '/continuous_I9_' + stamp
    os.makedirs(save_path, exist_ok=True)
    start_time = string_to_time(stamp) + dt.timedelta(seconds=1)
    start_epoch = start_time.timestamp()
    time_counter = 0.0

    summary = {
        'processing_setup': args.processing_setup, 'fs': args.fs,
        'event_length_sec': args.event_length_sec, 'n_events': n_events,
        'run_seconds': run_seconds, 'noise_enabled': not args.no_noise,
        'channel_map': channel_map,
        'devices': [{k: v for k, v in d.items()
                     if k not in ('noise', 'lee_populations')} for d in devices],
        'signal': (population_summary(signal_pop) if signal_pop else None),
        'lee': {pop['label']: population_summary(pop) for _, pop in lee_pops},
        'scintillation': scint.summary() if scint else None,
        'smearing': resolved_smearing if smearer else None,
    }
    config_json = json.dumps(summary, sort_keys=True, default=str)

    print(f'Generating {n_events} events for {n_channels} channels:')
    for name, src in channel_map.items():
        print(f'  {name} <- {src}')
    if scint:
        print(f'  Scintillation: {scint.light_yield_per_kev:g} ph/keV, '
              f'extraction {scint.extraction_efficiency:g}, '
              f'<E_gamma> = {scint.spectrum.mean_energy_ev:.3f} eV')

    writer = H5Writer()
    writer._nb_events_per_dump_max = n_events_per_series
    event_truth = EventTruthWriter(
        save_path, channel_names, args.fs, n_samples, n_events_per_series,
        pretrig[0], config_json=config_json,
        device_json=json.dumps({'geometry': 'cuboid',
                                'size_xyz_mm': gaas['size_xyz_mm']}))
    event_truth._file.attrs['channel_map_json'] = json.dumps(channel_map)
    event_truth._file.attrs['pretrigger_samples_per_channel'] = np.array(pretrig)
    scint_truth = None
    if scint:
        scint_truth = ScintillationTruthWriter(
            save_path, channel_names, args.fs, n_samples, n_events_per_series,
            pretrig[0], [p['side'] for p in ppds], config_json=config_json)
    total_pulses = total_clips = 0

    def inject(rows, g, onsets, raw, population, positions=None):
        energies = raw
        if smearer is not None:
            energies = smearer.smear(g, smear_rng, raw)
        for i, onset in enumerate(onsets):
            add_scaled_pulse(traces[g], templates[g],
                             int(onset) - pretrig[g], float(energies[i]))
            rows.append({'population': population, 'channel_idx': g,
                         'onset_sample': int(onset),
                         'energy_raw_eV': float(raw[i]),
                         'energy_smeared_eV': float(energies[i]),
                         'position_mm': None if positions is None else positions[i]})

    try:
        for event_idx in tqdm(range(n_events)):
            if event_idx % n_events_per_series == 0 or (
                    os.path.getsize(writer._current_file_name) / 1e9
                    > args.filesize_lim_GB):
                new_series = event_idx % n_events_per_series == 0
                if event_idx > 0:
                    writer._close_file()
                if new_series:
                    series_string = time_to_string(
                        start_time + dt.timedelta(seconds=time_counter))
                    writer.initialize('I9_' + series_string, data_path=save_path)
                    file_md, adc_md, det_md = gen_metadata(
                        n_channels, comment=args.comment, fs=args.fs,
                        sec_per_event=args.event_length_sec,
                        sec_per_series=args.series_length_sec,
                        dataset_start_epoch=start_epoch,
                        series_string=series_string,
                        group_name=os.path.basename(save_path))
                    file_md['series_start'] = int(start_epoch + time_counter)
                else:
                    file_md['dump_num'] += 1
                file_md['timestamp'] = int(start_epoch + time_counter)
                writer.set_metadata(file_metadata=file_md, adc_config=adc_md,
                                    detector_config=det_md)
                writer._open_file(prefix='cont')
                writer._current_file.attrs['prefix'] = os.path.join(save_path, 'cont')

            # noise: device order, then channel order
            traces = np.zeros((n_channels, n_samples))
            if not args.no_noise:
                for dev in devices:
                    nf, key = dev['noise']
                    g = dev['global_idx']
                    if key is not None:
                        traces[g[0]:g[-1] + 1] = np.asarray(nf.sample_noise(key))
                    else:
                        for ch, gi in zip(dev['channels'], g):
                            traces[gi] = nf.sample_noise(ch)

            rows = []
            if signal_pop is not None:
                pop = signal_pop
                onsets = (np.array([fixed_onset]) if pop['timing'] == 'fixed'
                          else sample_event_times(pop['rng'], pop['rate_hz'],
                                                  n_samples, args.fs))
                if onsets.size:
                    energies = pop['sampler'](pop['rng'], onsets.size)
                    positions = sample_device_positions(
                        pop['rng'], onsets.size, gaas['size_xyz_mm'])
                    light = scint.transport(energies, positions)
                    phonon = energies - light['escaped_energy_ev']
                    for k, frac in enumerate(pop['collection_efficiency']):
                        inject(rows, gaas['global_idx'][k], onsets,
                               phonon * frac, 'signal', positions)
                    for p_idx, ppd in enumerate(ppds):
                        for k, frac in enumerate(ppd['collection_efficiency']):
                            inject(rows, ppd['global_idx'][k], onsets,
                                   light['ppd_energy_ev'][:, p_idx] * frac,
                                   'signal_light', positions)
                    scint_truth.append(event_idx, onsets, energies,
                                       positions, light)

            for dev, pop in lee_pops:
                onsets = sample_event_times(pop['rng'], pop['rate_hz'],
                                            n_samples, args.fs)
                if not onsets.size:
                    continue
                if pop['population'] == 'lee_shared':
                    for k in pop['channels']:
                        inject(rows, dev['global_idx'][k], onsets,
                               pop['samplers'][k](pop['rng'], onsets.size),
                               'lee_shared')
                else:
                    inject(rows, dev['global_idx'][pop['channel_idx']], onsets,
                           pop['sampler'](pop['rng'], onsets.size), 'lee_single')

            data = traces_to_adc(traces)
            total_clips += int(np.count_nonzero((data == 32767) | (data == -32768)))
            writer.write_event(data, dataset_metadata={
                'event_time': int(start_epoch + time_counter)})
            total_pulses += event_truth.append(
                global_event_idx=event_idx,
                series_num=int(file_md['series_num']),
                event_in_series=event_idx % n_events_per_series,
                event_start_epoch_s=start_epoch + time_counter, rows=rows)
            time_counter += args.event_length_sec
    finally:
        event_truth.close()
        if scint_truth is not None:
            scint_truth.close()
    writer._close_file()

    if total_clips:
        print(f'WARNING: {total_clips} ADC samples clipped')
    print(f'  Injected pulses: {total_pulses}')
    print(f'Done. Output written to: {save_path}')


if __name__ == '__main__':
    main()
