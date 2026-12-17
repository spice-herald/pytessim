# `inputs/` reference

Run-config YAMLs (`--processing-setup`) and synthetic filter files. Every
value is an example, not a physics default. The YAMLs are commented in
place; this page summarizes the schema.

| file | script | device |
|---|---|---|
| `run_config_Si.yaml` | `continuous_trace_generation.py`, `herm_trace_generation.py` | 1-ch Si |
| `run_config_Al2O3.yaml` | `continuous_trace_generation.py`, `scans/run_scan_Al2O3.py` | 2-ch sapphire |
| `run_config_GaAs.yaml` | `gaas_ppd_trace_generation.py`, `scans/run_scan_GaAs.py` | 2-ch scintillating GaAs + 1–2 Ge PPDs (2 ch each) |
| `herald_filter.hdf5` | Si | 1 ch |
| `al2o3_filter.hdf5` | Al2O3 | 2 ch + CSD |
| `gaas_filter.hdf5`, `ppd_top_filter.hdf5`, `ppd_bottom_filter.hdf5` | GaAs | 2 ch + CSD each |

## Layout

All three configs share one layout:

```yaml
detectors:            # device(s): filter file, geometry, LEE
  <name>: {filter_file, size_x_mm, size_y_mm, size_z_mm, lee_populations}
  ppds: {top: {...}, bottom: {...}}   # GaAs only
scintillation: {...}  # GaAs only
signal: {...}
smearing: {...}
lee: {...}            # Si only, herm_trace_generation.py
```

- Si/Al2O3 must have exactly one detector. `--filter-file` overrides
  `filter_file`. Geometry affects truth positions only. Flat top-level
  `device:` / `lee_populations:` still work.
- Unknown keys are rejected. CLI values override YAML, except in the GaAs
  script, which has no per-population flags.

## `signal:`

| key | meaning |
|---|---|
| `enabled` | master switch |
| `spectrum` | see [Spectra](#spectra) |
| `rate_hz` | events/s. Required for analytic spectra; `null` + `wimp`/`custom` ⇒ `total_rate × exposure_kg_day / run_seconds` |
| `exposure_kg_day` | used only when `rate_hz` is null |
| `n_events` | fixed timing: exactly N traces, one pulse each at `onset_fraction` (omit `--time`; LEE stays Poisson). `null` ⇒ Poisson |
| `onset_fraction` | in [0, 1); must clear the template pretrigger |
| `collection_efficiency` | per-channel energy split, sums to 1 |
| `seed` | times, energies, positions |

Each event has one true energy and the same onset in every channel.

## `lee_populations:` (per detector)

- `shared` (2-ch only): one Poisson stream, coincident in both channels, with
  independent per-channel energies. Takes one `spectrum` or
  `spectrum: {channels: {channel_00: ..., channel_01: ...}}`. If `rate_hz` is
  omitted, the filter-file attribute `shared_lee_rate_hz` is used.
- `singles.channel_XX`: one stream per channel.
- Every population takes `rate_hz`, `spectrum`, `seed`, `exposure_kg_day`.
  `rate_hz: 0` disables it cleanly.
- In GaAs configs, channel names are local to each device, and LEE does not
  scintillate.

## Spectra

| type | parameters |
|---|---|
| `power_law` | `energy_min_ev`, `energy_max_ev`, `power_law_index` (dN/dE ∝ E^−α) |
| `mono` | `energy_ev` |
| `flat` | `energy_min_ev`, `energy_max_ev` |
| `exponential` | `energy_min_ev`, `energy_max_ev`, `scale_ev` |
| `custom` | `file`: two columns, energy [eV] and rate [events/kg/day/eV], ascending |
| `wimp` | `target` (`Si`, `Al2O3`, or an isotope such as `Si-28`), `mass_gev`, `sigma_cm2`, `energy_min_ev`, `energy_max_ev` |

## `smearing:` (shared by all scripts)

`mode: relative` gives E(1+N(0,`sigma_frac`)); `mode: absolute` gives
E+N(0,`sigma_eV`), clamped ≥ 0. Also takes `seed` and optional per-channel
overrides in `channels`.
- Continuous/GaAs scripts: one draw per injected pulse; `char_time_us` is
  required but unused.
- HeRM script: groups quanta within `char_time_us`, then smears each cluster.
- GaAs: `channels` keys are global output names (`channel_00…`).

## GaAs + PPD (`run_config_GaAs.yaml`)

For a signal event of energy E at position r:
1. N ~ Poisson(`light_yield_per_kev` · E) photons are emitted.
2. Each photon escapes with probability `extraction_efficiency`; trapped
   photons are reabsorbed in the GaAs.
3. An escaped photon hits PPD k with probability Ω_k(r)/4π. Ω is exact for a
   rectangle `size_x_mm × size_y_mm` offset by `offset_*_mm`, at `gap_mm`
   above the top face or below the bottom face.
4. A photon that hits is absorbed with probability `absorption_efficiency`.
5. Photon energies come from `photon_spectrum`: either `lines` (Gaussian
   bands given by `energy_ev` or `wavelength_nm`, with `sigma_ev` and
   `weight`) or `file` (two columns, `units: eV|nm`).

The GaAs phonon channels get E − (escaped light), split by
`signal.collection_efficiency`. PPD k gets its absorbed light, split by its own
`collection_efficiency`. Output channels are GaAs, then top PPD, then bottom PPD.
Each device has its own noise (CSD within a device, independent between
devices). Truth is written to `salting/event_truth.hdf5` (per pulse;
population `signal_light` for PPD pulses) and
`salting/scintillation_truth.hdf5` (per event: photon counts, Ω, energies,
position).

## Filter files

```bash
python scripts/create_filter_file_Si.py        # herald_filter.hdf5
python scripts/create_filter_file_Al2O3.py     # al2o3_filter.hdf5
python scripts/create_filter_file_GaAs_PPD.py  # gaas/ppd_top/ppd_bottom_filter.hdf5
```

- Each script holds a `DEVICES` dict (path → per-channel two-pole template,
  PSD, and dP/dI parameters).
- 2-channel devices get a 2×2 CSD (`channel_00|channel_01`), sampled jointly
  via Cholesky.
- Root attributes: `filter_file_type` and, where set, `shared_lee_rate_hz`.
- Noise comes from the filter file unless `--no-noise`; `--noise-seed` makes
  it reproducible.
