"""
Synthetic filter files for the GaAs + PPD scintillation setup:

  inputs/gaas_filter.hdf5        2 channels (GaAs substrate, with 2x2 CSD)
  inputs/ppd_top_filter.hdf5     2 channels (Ge PPD above, with CSD)
  inputs/ppd_bottom_filter.hdf5  2 channels (Ge PPD below, with CSD)

Each device has its own templates/PSDs/dP/dI and is used by
scripts/gaas_ppd_trace_generation.py (inputs/run_config_GaAs.yaml).
Builder: pytessim/core/synthetic_filter.py. Parameter values
are synthetic examples, not measurements; edit DEVICES to change the
channel count of a PPD (1 or 2).
"""

from pytessim.core.synthetic_filter import build_all

trace_length_sec = 0.005

# per device: list of per-channel dicts
#   (GaAs dP/dI is 20x the PPDs so 5.9 keV fits the int16 ADC)
#   template (trise, tfall), psd (f0, n, A0), dpdi (f0, n, A0)
DEVICES = {
    'inputs/gaas_filter.hdf5': {
        'type': 'gaas_2ch_synthetic', 'shared_lee_rate_hz': 0.05,
        'channels': [
            dict(template=(10e-6, 120e-6), psd=(1e4, 2, 1e-10), dpdi=(2e4, 1.9, 2e-6)),
            dict(template=(12e-6, 140e-6), psd=(1.1e4, 2, 1.05e-10), dpdi=(2.1e4, 1.9, 2.1e-6)),
        ]},
    'inputs/ppd_top_filter.hdf5': {
        'type': 'ppd_2ch_synthetic', 'shared_lee_rate_hz': 0.02,
        'channels': [
            dict(template=(5e-6, 60e-6), psd=(2e4, 2, 5e-11), dpdi=(3e4, 1.9, 1e-7)),
            dict(template=(5e-6, 65e-6), psd=(2e4, 2, 5.5e-11), dpdi=(3e4, 1.9, 1e-7)),
        ]},
    'inputs/ppd_bottom_filter.hdf5': {
        'type': 'ppd_2ch_synthetic', 'shared_lee_rate_hz': 0.02,
        'channels': [
            dict(template=(5e-6, 60e-6), psd=(2e4, 2, 5e-11), dpdi=(3e4, 1.9, 1e-7)),
            dict(template=(5e-6, 65e-6), psd=(2e4, 2, 5.5e-11), dpdi=(3e4, 1.9, 1e-7)),
        ]},
}


if __name__ == '__main__':
    build_all(DEVICES, trace_length_sec=trace_length_sec)
