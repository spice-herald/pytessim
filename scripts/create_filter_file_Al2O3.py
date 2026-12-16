"""
Synthetic two-channel sapphire (Al2O3) filter file: templates, PSDs, a
2x2 CSD, dP/dI, and the shared-LEE rate.

Produces inputs/al2o3_filter.hdf5 for use with
scripts/continuous_trace_generation.py (with
inputs/run_config_Al2O3.yaml). This is a single substrate with two
channels on it, so the cross-channel noise CSD is stored alongside the
per-channel PSDs; Noise_Factory samples the pair jointly via a Cholesky
decomposition, which requires the CSD to be Hermitian positive definite
at every frequency — enforced below by construction (correlation < 1
falling with |f|, diagonals equal to the per-channel PSDs, smooth phase).

Conventions verified against detprocess 0.7.3:
  - the CSD is a 3-D (nch, nch, nfreq) complex array on a TWO-SIDED
    np.fft.fftfreq grid (folded frequency grids are rejected) and is
    stored under the joined 'channel_00|channel_01' group with the
    default tag;
  - scalars cannot be stored through FilterData, so the shared LEE rate
    is written as h5py root attributes after saving (they round-trip
    invisibly through FilterData.load_hdf5).

The PSD/template/dPdI parameter values are synthetic examples (chosen to
give a sane pulse height with the two-pole templates), not measured
physics.
"""

import h5py
import numpy as np
from detprocess import FilterData

# Sampling and trace parameters (mirroring create_filter_file_Si.py)
fs = 1.25e6
trace_length_sec = 0.005       # 5 ms: >= 33 fall-time constants of the
                               # slowest channel (tfall = 150 us); the tail
                               # is < 1e-14 of peak at the window end, so
                               # 10 ms generation traces fit a full pulse
pretrigger_length_sec = 0.000  # 0 ms
nsamp = int(fs * trace_length_sec)  # 6250 samples

tdata = np.arange(nsamp) / fs
fdata = np.fft.fftfreq(nsamp, 1 / fs)   # two-sided frequency grid

# Shared-LEE default rate [events/s], stored as a root attribute. The
# generator uses it when lee_populations.shared.rate_hz is omitted.
SHARED_LEE_RATE_HZ = 0.05

channels = ['channel_00', 'channel_01']

# Templates — two-pole pulses with per-channel time constants, onset at
# t0 = pretrigger, peak-normalized (energy normalization happens at load
# time via dP/dI).
def twopole(t, trise, tfall, A, t0):
    pulse = A * (np.exp(-(t - t0) / tfall) - np.exp(-(t - t0) / trise))
    return np.where(pulse > 0, pulse, 0)

# Per-channel (trise, tfall) and PSD (f0, n, A0) parameters.
TEMPLATE_PARAMS = {
    'channel_00': (10e-6, 100e-6),
    'channel_01': (15e-6, 150e-6),
}
PSD_PARAMS = {
    'channel_00': (1e4, 2, 1e-10),
    'channel_01': (1.2e4, 2, 1.1e-10),
}
DPDI_PARAMS = {
    'channel_00': (2e4, 1.9, 1e-7),
    'channel_01': (2.2e4, 1.9, 1.1e-7),
}


def power(f, f0, n, A0):
    return A0 * A0 / (1 + (f / f0) ** n) ** 2


def dpdi_func(f, f0, n, A0):
    return A0 * (1 + (np.abs(f) / f0) ** n)


# Correlation between the two channels' noise: < 1 everywhere, falling
# with |f|, symmetric in +/-f (keeps the CSD Hermitian positive definite).
CORRELATION_ZERO_FREQ = 0.3
CORRELATION_F0 = 5e4


def corr_coeff(f):
    return CORRELATION_ZERO_FREQ / (1 + (np.abs(f) / CORRELATION_F0) ** 2)


# Small inter-channel timing skew [s] of the correlated component.
TAU_DELAY = 1e-6

psds = {}
for chan in channels:
    f0, n, A0 = PSD_PARAMS[chan]
    psd = power(fdata, f0, n, A0)
    psd[0] = 0
    psds[chan] = psd

# Build the 2x2 two-sided CSD from the per-channel PSDs. Diagonals equal
# the PSDs by construction; the off-diagonal magnitude is
# corr(f) * sqrt(psd0 * psd1) < sqrt(psd0 * psd1) for every f (corr < 1),
# which guarantees positive definiteness of the 2x2 matrix.
csd = np.zeros((2, 2, nsamp), dtype=np.complex128)
csd[0, 0] = psds['channel_00']
csd[1, 1] = psds['channel_01']
offdiag = corr_coeff(fdata) * np.sqrt(
    psds['channel_00'] * psds['channel_01']
)
csd[0, 1] = offdiag * np.exp(2j * np.pi * fdata * TAU_DELAY)
csd[1, 0] = np.conjugate(csd[0, 1])

# Assert Hermitian positive definiteness on a subsampled frequency grid
# (all eigenvalues of each 2x2 Hermitian matrix must be >= 0).
for f_idx in range(0, nsamp, max(1, nsamp // 500)):
    block = csd[:, :, f_idx]
    assert np.allclose(block, block.conj().T), (
        f'CSD not Hermitian at f = {fdata[f_idx]:g} Hz')
    eigenvalues = np.linalg.eigvalsh(block)
    assert np.all(eigenvalues >= -1e-30), (
        f'CSD not positive definite at f = {fdata[f_idx]:g} Hz: '
        f'{eigenvalues}')

# Build the filter file
fd = FilterData()

for chan in channels:
    trise, tfall = TEMPLATE_PARAMS[chan]
    template = twopole(tdata, trise, tfall, 1, pretrigger_length_sec)
    template /= np.max(template)

    f0, n, A0 = DPDI_PARAMS[chan]
    dpdi = dpdi_func(fdata, f0, n, A0).astype(np.complex128)
    dpdi_err = 0.1 * dpdi

    fd.set_template(chan, template=template, tag=chan,
                    sample_rate=fs,
                    pretrigger_length_msec=pretrigger_length_sec * 1000)
    fd.set_psd(chan, psds[chan], fdata,
               pretrigger_length_msec=pretrigger_length_sec * 1000)
    fd.set_dpdi(chan, dpdi, dpdi_err, fdata, poles=2, sample_rate=fs,
                tag=chan)

fd.set_csd(channels, csd, fdata, sample_rate=fs,
           pretrigger_length_msec=pretrigger_length_sec * 1000)

fd.save_hdf5('inputs/al2o3_filter.hdf5', overwrite=True)

# Shared-LEE rate + file-type marker as h5py root attributes (scalars
# cannot be stored through FilterData.save_hdf5).
with h5py.File('inputs/al2o3_filter.hdf5', 'a') as filter_h5:
    filter_h5.attrs['shared_lee_rate_hz'] = float(SHARED_LEE_RATE_HZ)
    filter_h5.attrs['filter_file_type'] = 'al2o3_2ch_synthetic'

print(f"Wrote inputs/al2o3_filter.hdf5 "
      f"(shared_lee_rate_hz = {SHARED_LEE_RATE_HZ} Hz)")
