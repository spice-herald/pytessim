# `inputs/` reference

Everything the generators read besides CLI flags: the run-config YAMLs (passed
with `--processing-setup`) and the synthetic filter files (passed with
`--filter-file`). Every YAML value here is an example, not a built-in physics
default — edit them for your device.

| file | consumed by | purpose |
|---|---|---|
| `run_config_Si.yaml` | `herm_trace_generation.py` (flat `lee:`, `smearing:`) and `continuous_trace_generation.py` (`signal:`, `lee_populations:`, `smearing:`, `device:`) | 1-channel Si device |
| `run_config_Al2O3.yaml` | `continuous_trace_generation.py` | 2-channel sapphire device (fully annotated schema) |
| `herald_filter.hdf5` | both generators | 1-channel filter file: template, PSD, dP/dI |
| `al2o3_filter.hdf5` | `continuous_trace_generation.py` | 2-channel filter file: templates, PSDs, dP/dI, 2×2 CSD, `shared_lee_rate_hz` attribute |

## YAML sections by script

| YAML section | `herm_trace_generation.py` | `continuous_trace_generation.py` |
|---|---|---|
| `lee:` (flat) | native LEE injection | ignored (NOTE printed) |
| `signal:` | — | signal population |
| `lee_populations:` | — | shared + per-channel single LEE |
| `smearing:` | quanta grouping + smearing | one resolution draw per pulse |
| `device:` | — | cuboid geometry (truth positions) |

Unknown keys in any section are rejected (the error names them), and a
`salting:` section is rejected by `continuous_trace_generation.py`. An
explicitly passed CLI value overrides the YAML everywhere (full flag list in
the repository README); passing a parameter alone never enables a disabled
population, and `--disable-*` beats YAML `enabled: true`.

---

## `lee:` — native LEE injection (`herm_trace_generation.py` only)

| key | type | meaning |
|---|---|---|
| `enabled` | bool | master switch for native LEE |
| `rate_hz` | float | LEE events per second **per channel** |
| `energy_min_ev` | float | lower bound of the power-law window [eV] |
| `energy_max_ev` | float | upper bound [eV]; must exceed `energy_min_ev` |
| `power_law_index` | float | spectral index α; dN/dE ∝ E^(−α) |
| `seed` | int | seeds the LEE stream only (noise is drawn independently) |

All four rate/spectrum values are required when `enabled: true`. Each channel
gets an independent Poisson stream; onsets are uniform over each trace's
duration, so pulses may overlap and clip at trace edges.

## `signal:` — signal population (`continuous_trace_generation.py`)

| key | type | meaning |
|---|---|---|
| `enabled` | bool | master switch |
| `spectrum` | mapping | one of the six types below |
| `rate_hz` | float / null | events/s. Required for `mono`/`flat`/`power_law`/`exponential`; if `null` with `wimp`/`custom`, derived from the exposure (below) |
| `exposure_kg_day` | float | physics exposure [kg·day]; used only when `rate_hz` is null |
| `n_events` | int / null | **Fixed timing**: exactly N traces, each with ONE signal pulse at the same onset sample (`run_seconds = N × event_length_sec`, so omit `--time`; `rate_hz`/`exposure_kg_day` are ignored with a NOTE; `--max-events` rejected). `null` => Poisson timing via `rate_hz` |
| `onset_fraction` | float | fixed-timing pulse onset as a fraction of the trace, in [0, 1) (default 0.5 = mid-trace; must leave the template pretrigger intact) |
| `collection_efficiency` | list of float | one fraction per channel, each in [0, 1], summing to 1: `[1.0]` (1-channel) or `[0.5, 0.5]` (2-channel). Channel energy = fraction × true energy |
| `seed` | int | seeds signal times, energies, and positions |

Every signal event is present in **every** channel with an identical onset;
only the per-channel energy differs (the collection split).

## `lee_populations:` — LEE populations (`continuous_trace_generation.py`)

```yaml
lee_populations:
  shared:                    # 2-channel devices only: COINCIDENT in both channels
    rate_hz: 0.05            # events/s; 0.0 disables. If omitted, the filter-file
                             # attribute shared_lee_rate_hz is used
    spectrum: {...}          # single block => same spectrum for both channels, or
                             # per-channel spectra (identical onsets, independent
                             # energy draws):
                             #   spectrum:
                             #     channels:
                             #       channel_00: {...}
                             #       channel_01: {...}
    seed: 42                 # seeds times + all channel energy draws
  singles:                   # single-channel LEE, one block per channel
    channel_00: {rate_hz: 0.5, spectrum: {...}, seed: 43}
    channel_01: {rate_hz: 0.0, spectrum: {...}, seed: 44}   # 0 Hz => OFF
```

`rate_hz: 0` cleanly disables any population (no events, no RNG draws
consumed). A 1-channel device must omit `shared`.

## Spectrum types (used by `signal:` and every LEE population)

| type | parameters | shape |
|---|---|---|
| `power_law` | `energy_min_ev`, `energy_max_ev`, `power_law_index` | dN/dE ∝ E^(−α) on the window |
| `mono` | `energy_ev` | delta function at one energy |
| `flat` | `energy_min_ev`, `energy_max_ev` | uniform on the window |
| `exponential` | `energy_min_ev`, `energy_max_ev`, `scale_ev` | dN/dE ∝ exp(−E/τ), truncated to the window |
| `custom` | `file` | two-column text file sampled through its CDF |
| `wimp` | `mass_gev`, `sigma_cm2`, `target`, `energy_min_ev`, `energy_max_ev` | standard-halo-model recoil spectrum |

- **Rate derivation** (`wimp`/`custom` with `rate_hz: null`):
  `rate_hz = total_rate[events/kg/day] × exposure_kg_day / run_seconds`, where
  `run_seconds` is the `--time` value (or `n_events × event_length_sec` in
  fixed-timing mode, where rates are unused). The derived expected count is
  printed at startup. The analytic types require an explicit `rate_hz`.
- **`wimp` targets**: `'Si'`, `'Al2O3'` (abundance-weighted isotope sums), or a
  single isotope (e.g. `'Si-28'`, `'Al-27'`, `'O-16'`). Rates are in
  events/kg/day/eV (native port of HeRM's `WIMP_Generation.py`). A window with
  zero total rate raises an error naming the mass/target/window.
- **`custom` file format**: two whitespace-separated columns — energy [eV],
  rate [events/kg/day/eV] — with ≥ 2 rows, finite values, rates ≥ 0, and
  strictly ascending energies. Sampling mirrors HeRM:
  `np.interp(u, cumsum(rates)/cumsum(rates)[-1], energies)`.

## `smearing:` (both scripts; identical schema)

| key | type | meaning |
|---|---|---|
| `enabled` | bool | master switch |
| `mode` | str | `'relative'`: E × (1 + N(0, `sigma_frac`)); `'absolute'`: E + N(0, `sigma_eV`), clamped ≥ 0 |
| `sigma_frac` | float | used when `mode: relative` |
| `sigma_eV` | float | used when `mode: absolute` |
| `char_time_us` | float | quanta-clustering window in µs (`herm` script); required for schema compatibility but **unused** by the continuous generator |
| `seed` | int | reproducible smearing stream only |
| `channels` | mapping | optional per-channel overrides (`mode`, `sigma_frac`, `sigma_eV`, `char_time_us`; no per-channel seed) |

Enabling requires σ matching the mode and `char_time_us`, globally or per
channel — there are no built-in physics defaults. In `herm_trace_generation.py`
this stage also groups quanta into pulses; `continuous_trace_generation.py`
injects one pulse per population event and applies one resolution draw per
injected pulse.

## `device:` — geometry (`continuous_trace_generation.py`, optional)

| key | type | meaning |
|---|---|---|
| `geometry` | str | `'cuboid'` (only supported value) |
| `size_x_mm` / `size_y_mm` / `size_z_mm` | float | cuboid dimensions; signal positions are uniform inside |

Affects truth positions only — the simulated response has no position
dependence. Without this section the position columns are NaN in the truth
file.

## Filter files

Rebuild with (deterministic, no arguments):

```bash
python scripts/create_filter_file_Si.py      # -> inputs/herald_filter.hdf5 (1 channel)
python scripts/create_filter_file_Al2O3.py   # -> inputs/al2o3_filter.hdf5 (2 channels)
```

Contents: per-channel two-pole pulse templates (tags `channel_00`,
`channel_01`), per-channel PSDs, per-channel 2-pole dP/dI, and for Al2O3 a 2×2
CSD (detprocess channel pair `channel_00|channel_01` — the two channels share
one sapphire substrate, so their noise is correlated and is sampled jointly
through the CSD's Cholesky decomposition). The Al2O3 file also carries the root
attributes `shared_lee_rate_hz` (default shared-LEE rate) and
`filter_file_type='al2o3_2ch_synthetic'`.

Noise is always drawn from the filter file (PSD path for 1 channel, CSD path
for 2) unless `--no-noise`; `--noise-seed` makes it reproducible. The channel
set comes from the filter file's channel keys — more than 2 channels is
rejected, and `--uniform-channel channel_XX` applies one channel's
template/PSD/dP/dI to all channels.
