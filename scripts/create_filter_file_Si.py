"""
Synthetic filter file for the one-channel silicon (Si) substrate:

  inputs/herald_filter.hdf5   1 channel

Used by scripts/herm_trace_generation.py and
scripts/continuous_trace_generation.py (inputs/run_config_Si.yaml).
Add a second
channel dict to get a 2-channel device (a CSD is then built automatically,
by pytessim/core/synthetic_filter.py). Parameter values are synthetic
examples, not measurements.
"""

from pytessim.core.synthetic_filter import build_all

trace_length_sec = 0.020       # 20 ms

# per device: list of per-channel dicts
#   template (trise, tfall), psd (f0, n, A0), dpdi (f0, n, A0)
# 'type' None => no filter_file_type attribute (herald_filter.hdf5 has never
# carried one); a 1-channel device has no shared LEE rate.
DEVICES = {
    'inputs/herald_filter.hdf5': {
        'type': None, 'shared_lee_rate_hz': None,
        'channels': [
            dict(template=(10e-6, 100e-6), psd=(1e4, 2, 1e-10), dpdi=(2e4, 1.9, 1e-7)),
        ]},
}


if __name__ == '__main__':
    build_all(DEVICES, trace_length_sec=trace_length_sec)
