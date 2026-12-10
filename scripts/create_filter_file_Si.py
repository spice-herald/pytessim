"""
Synthetic one-channel (Si) filter file: template, PSD, dP/dI.

Produces inputs/herald_filter.hdf5 for use with
scripts/herm_trace_generation.py and
scripts/continuous_trace_generation.py (with inputs/run_config_Si.yaml).

The parameter values are synthetic examples (chosen to give a sane pulse
height with the two-pole template), not measured physics.
"""

import numpy as np
from detprocess import FilterData

# Sampling and trace parameters (mirroring create_filter_file_Al2O3.py)
fs = 1.25e6
trace_length_sec = 0.020       # 20 ms
pretrigger_length_sec = 0.000  # 0 ms
nsamp = int(fs * trace_length_sec)  # 25000 samples

tdata = np.arange(nsamp) / fs
fdata = np.fft.fftfreq(nsamp, 1 / fs)

CHANNELS = ['channel_00']

# Template — two-pole pulse, onset at t0 = pretrigger, peak-normalized
# (energy normalization happens at load time via dP/dI).
def twopole(t, trise, tfall, A, t0):
    pulse = A * (np.exp(-(t - t0) / tfall) - np.exp(-(t - t0) / trise))
    return np.where(pulse > 0, pulse, 0)

# Per-channel (trise, tfall), PSD (f0, n, A0), and dP/dI (f0, n, A0)
# parameters.
TEMPLATE_PARAMS = {
    'channel_00': (10e-6, 100e-6),
}
PSD_PARAMS = {
    'channel_00': (1e4, 2, 1e-10),
}
DPDI_PARAMS = {
    'channel_00': (2e4, 1.9, 1e-7),
}


def power(f, f0, n, A0):
    return A0 * A0 / (1 + (f / f0) ** n) ** 2


def dpdi_func(f, f0, n, A0):
    return A0 * (1 + (np.abs(f) / f0) ** n)


# Build the filter file
fd = FilterData()

for chan in CHANNELS:
    trise, tfall = TEMPLATE_PARAMS[chan]
    template = twopole(tdata, trise, tfall, 1, pretrigger_length_sec)
    template /= np.max(template)

    f0, n, A0 = PSD_PARAMS[chan]
    psd = power(fdata, f0, n, A0)
    psd[0] = 0

    f0, n, A0 = DPDI_PARAMS[chan]
    dpdi = dpdi_func(fdata, f0, n, A0).astype(np.complex128)
    dpdi_err = 0.1 * dpdi

    fd.set_template(chan, template=template, tag=chan,
                    sample_rate=fs,
                    pretrigger_length_msec=pretrigger_length_sec * 1000)
    fd.set_psd(chan, psd, fdata,
               pretrigger_length_msec=pretrigger_length_sec * 1000)
    fd.set_dpdi(chan, dpdi, dpdi_err, fdata, poles=2, sample_rate=fs,
                tag=chan)

fd.save_hdf5('inputs/herald_filter.hdf5')

print('Wrote inputs/herald_filter.hdf5 (1 channel: channel_00)')
