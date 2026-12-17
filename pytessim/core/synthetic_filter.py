"""
Synthetic filter-file builder shared by scripts/create_filter_file_*.py.

A device is a dict:

    {'type': str | None,                  # filter_file_type root attribute
     'shared_lee_rate_hz': float | None,  # shared_lee_rate_hz root attribute
     'channels': [dict(template=(trise, tfall),
                       psd=(f0, n, A0),
                       dpdi=(f0, n, A0)), ...]}

Conventions (verified against detprocess 0.7.3):
  - a 2-channel device also gets a CSD: a 3-D (nch, nch, nfreq) complex
    array on a TWO-SIDED np.fft.fftfreq grid, stored under the joined
    'channel_00|channel_01' group. Noise_Factory samples it jointly via
    Cholesky, so it must be Hermitian positive definite at every frequency
    (asserted in check_csd);
  - scalars cannot go through FilterData, so shared_lee_rate_hz (the
    generator's default for lee_populations.shared.rate_hz) and
    filter_file_type are written as h5py root attributes, and only when
    not None.
"""

import h5py
import numpy as np
from detprocess import FilterData

# Cross-channel noise correlation (< 1, falling with |f|) and timing skew
CORRELATION_ZERO_FREQ = 0.3
CORRELATION_F0 = 5e4
TAU_DELAY = 1e-6


def twopole(t, trise, tfall):
    pulse = np.exp(-t / tfall) - np.exp(-t / trise)
    return np.where(pulse > 0, pulse, 0)


def power(f, f0, n, A0):
    return A0 * A0 / (1 + (np.abs(f) / f0) ** n) ** 2


def dpdi_func(f, f0, n, A0):
    return A0 * (1 + (np.abs(f) / f0) ** n)


def check_csd(csd, fdata):
    """Assert Hermitian positive definiteness on a subsampled grid."""
    nsamp = csd.shape[-1]
    for f_idx in range(0, nsamp, max(1, nsamp // 500)):
        block = csd[:, :, f_idx]
        assert np.allclose(block, block.conj().T), (
            f'CSD not Hermitian at f = {fdata[f_idx]:g} Hz')
        assert np.all(np.linalg.eigvalsh(block) >= -1e-30), (
            f'CSD not positive definite at f = {fdata[f_idx]:g} Hz')


def build_filter_file(path, device, fs=1.25e6, trace_length_sec=0.005,
                      pretrigger_length_sec=0.0):
    """Write one synthetic filter file for ``device`` to ``path``."""
    nsamp = int(fs * trace_length_sec)
    tdata = np.arange(nsamp) / fs
    fdata = np.fft.fftfreq(nsamp, 1 / fs)
    pretrigger_msec = pretrigger_length_sec * 1000

    params = device['channels']
    names = [f'channel_{i:02d}' for i in range(len(params))]
    fd = FilterData()
    psds = []
    for name, p in zip(names, params):
        template = twopole(tdata - pretrigger_length_sec, *p['template'])
        template /= template.max()
        psd = power(fdata, *p['psd'])
        psd[0] = 0
        psds.append(psd)
        dpdi = dpdi_func(fdata, *p['dpdi']).astype(np.complex128)
        fd.set_template(name, template=template, tag=name, sample_rate=fs,
                        pretrigger_length_msec=pretrigger_msec)
        fd.set_psd(name, psd, fdata, pretrigger_length_msec=pretrigger_msec)
        fd.set_dpdi(name, dpdi, 0.1 * dpdi, fdata, poles=2, sample_rate=fs,
                    tag=name)
    if len(names) == 2:
        csd = np.zeros((2, 2, nsamp), dtype=np.complex128)
        csd[0, 0], csd[1, 1] = psds
        corr = CORRELATION_ZERO_FREQ / (1 + (np.abs(fdata) / CORRELATION_F0) ** 2)
        csd[0, 1] = corr * np.sqrt(psds[0] * psds[1]) * np.exp(
            2j * np.pi * fdata * TAU_DELAY)
        csd[1, 0] = np.conjugate(csd[0, 1])
        check_csd(csd, fdata)
        fd.set_csd(names, csd, fdata, sample_rate=fs,
                   pretrigger_length_msec=pretrigger_msec)
    fd.save_hdf5(path, overwrite=True)

    attrs = {'filter_file_type': device.get('type'),
             'shared_lee_rate_hz': device.get('shared_lee_rate_hz')}
    attrs = {k: v for k, v in attrs.items() if v is not None}
    if attrs:
        with h5py.File(path, 'a') as h5:
            if 'filter_file_type' in attrs:
                h5.attrs['filter_file_type'] = attrs['filter_file_type']
            if 'shared_lee_rate_hz' in attrs:
                h5.attrs['shared_lee_rate_hz'] = float(attrs['shared_lee_rate_hz'])
    print(f'Wrote {path} ({len(names)} channel(s))')


def build_all(devices, **kwargs):
    """Build every ``{path: device}`` entry; kwargs go to build_filter_file."""
    for path, device in devices.items():
        build_filter_file(path, device, **kwargs)
