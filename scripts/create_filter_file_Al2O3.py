"""
Synthetic filter file for the two-channel sapphire (Al2O3) substrate:

  inputs/al2o3_filter.hdf5   2 channels (one substrate, with 2x2 CSD)

Used by scripts/continuous_trace_generation.py (inputs/run_config_Al2O3.yaml)
and scripts/scans/run_scan_Al2O3.py. Parameter values are synthetic
examples, not measurements.

CSD / root-attribute conventions: see pytessim/core/synthetic_filter.py.
"""

from pytessim.core.synthetic_filter import build_all

trace_length_sec = 0.005       # >= 33 fall times of the slowest channel

# per device: list of per-channel dicts
#   template (trise, tfall), psd (f0, n, A0), dpdi (f0, n, A0)
DEVICES = {
    'inputs/al2o3_filter.hdf5': {
        'type': 'al2o3_2ch_synthetic', 'shared_lee_rate_hz': 0.05,
        'channels': [
            dict(template=(10e-6, 100e-6), psd=(1e4, 2, 1e-10), dpdi=(2e4, 1.9, 1e-7)),
            dict(template=(15e-6, 150e-6), psd=(1.2e4, 2, 1.1e-10), dpdi=(2.2e4, 1.9, 1.1e-7)),
        ]},
}


if __name__ == '__main__':
    build_all(DEVICES, trace_length_sec=trace_length_sec)
