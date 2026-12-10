# pytessim

Simulation of TES (Transition Edge Sensor) datastreams for TESSERACT dark matter sensitivity projections. Generates realistic fake TES data by layering noise (from PSDs/CSDs), low-energy excess (LEE) pulses, and signal populations sampled from physics spectra or HeRM simulations, then writes continuous-acquisition HDF5 files in pytesdaq format compatible with `detprocess` and `qetpy`.

## Installation

Requires TESSERACT-internal packages: [detprocess](https://github.com/spice-herald/detprocess), [pytesdaq](https://github.com/spice-herald/pytesdaq), [pytesio](https://github.com/spice-herald/pytesio), [qetpy](https://github.com/spice-herald/qetpy). Also needs `numpy`, `scipy`, `pandas`, `pyyaml`, `uproot`, `vaex`, `matplotlib`, `tqdm`, `cloudpickle`.

```bash
cd pytessim
pip install -e .
```

Pure Python — no compiled code.

## Helium Trace Generation (`herm_trace_generation.py`)

Converts HeRM simulation output (per-quanta arrival times and energies on each sensor) into realistic TES traces: convolves hits with the energy-normalized impulse template selected per channel from `--filter-file`, applies HeRM quantum weights, optionally adds noise from the filter PSD, injects LEE pulses, groups quanta into pulses with per-channel energy smearing, and writes pytesdaq-format HDF5.

### Quick Start

**1. Create a filter file** with `scripts/create_filter_file_Si.py` (or provide your own):

```bash
python scripts/create_filter_file_Si.py   # writes inputs/herald_filter.hdf5 (2-pole dP/dI)
```

The dP/dI prefactor (`A0`) controls pulse height. Verify with:

```python
import qetpy as qp
energy_norm = qp.get_energy_normalization(time_array, template, dpdi=dpdi, lgc_ev=True)
print(f'16 eV singlet peak: {16 / energy_norm * 1e6:.4f} µA')  # target 0.5–2 µA; ADC clips at ±5 µA
```

**2. Run HeRM** (in the HeRM repository) to produce the per-quanta truth H5: `events/{i}/{channel}/{sensor}/arrival_times` (µs) and `energies` (eV), where `channel` is `singlet`, `triplet`, `ir`, or `qp`.

**3. Generate traces:**

```bash
python scripts/herm_trace_generation.py \
    --herm-file /path/to/Spectrum_Mono_ER_...h5 \
    --filter-file inputs/herald_filter.hdf5 \
    --save-path ./traces_out/ \
    --event-length-sec 10 \
    --uniform-channel channel_00 \
    --dpdi-poles 2
```

Key options: `--no-noise` for signal-only traces, `--max-events N` to limit events, and `--uniform-channel channel_00` to apply one channel's template/PSD to all sensors.

### LEE injection

Native LEE pulses are injected in floating-point current before the single ADC conversion: for an event of energy **E eV**, the added current is **E × (current/eV template)**. HeRM quantum weights and legacy collection efficiency are not applied to LEE.

Add a top-level `lee:` section to the YAML supplied with `--processing-setup` (see `inputs/run_config_Si.yaml`, which also carries the sections for `continuous_trace_generation.py`):

```yaml
lee:
  enabled: true
  rate_hz: 100.0        # events/second/channel
  energy_min_ev: 1.0
  energy_max_ev: 100.0
  power_law_index: 2.0  # dN/dE ∝ E^(-power_law_index)
  seed: 42
```

These are example values, not built-in physics defaults. An independent Poisson stream is generated for every channel; onsets are uniform over each trace's duration and pulses may overlap and clip at trace edges. All parameters can also be set on the CLI (`--enable-LEE --lee-rate-hz 100 --lee-energy-min-ev 1 ...`); explicit CLI values override YAML, `--disable-LEE` overrides YAML `enabled: true`, and `--lee-*` parameters alone do not enable injection. All four rate/spectrum parameters are required when native injection is enabled. The LEE seed controls LEE reproducibly but does not seed the noise generator.

### Quanta grouping and energy smearing

By default each quanta becomes one template pulse. Real TESs measuring athermal phonons integrate quanta arriving within roughly the template rise time into a **single pulse**, and the measured energy carries detector resolution. The optional smearing stage models both: it groups each sensor's quanta (across `singlet`/`triplet`/`ir`/`qp`, with HeRM weights applied) into clusters and smears each cluster energy once.

- **Grouping is gap-based (sliding):** quanta are sorted per sensor and a cluster continues while the gap between consecutive quanta is ≤ `char_time_us` (choose on the order of the template rise time, e.g. 10 µs). Each cluster is injected as ONE pulse at its first-quanta onset with the summed energy; a gap of exactly `char_time_us` stays merged. Pile-up on a pulse tail (gap ≫ rise time) correctly remains separate resolvable pulses.
- **Smearing modes** (applied once per cluster):
  - `relative` (default): `E_smeared = E_sum × (1 + N(0, sigma_frac))` — multiplicative, e.g. position dependence of athermal phonon collection in the silicon substrate.
  - `absolute`: `E_smeared = E_sum + N(0, sigma_eV)`, clamped ≥ 0 — a fixed eV baseline resolution.
- **Resolution vs. noise:** the filter-PSD noise alone produces a reconstructable energy resolution. Choose σ for contributions **not** already in that noise, or keep the PSD noise low and put the full resolution budget in σ.

Configuration lives in the `smearing:` section of the same run-config YAML as `lee:`, with the same CLI-over-YAML precedence (`--enable-smearing/--disable-smearing`, `--smear-mode`, `--smear-sigma-frac`, `--smear-sigma-ev`, `--smear-char-time-us`, `--smear-seed`):

```yaml
smearing:
  enabled: false          # flip to true to group + smear HeRM pulses
  mode: relative          # 'relative' | 'absolute'
  sigma_frac: 0.02        # used when mode: relative
  sigma_eV: 0.05          # used when mode: absolute
  char_time_us: 10.0      # clustering window in microseconds
  seed: 7                 # reproducible smearing stream only
  channels:               # optional per-channel overrides; omit for uniform settings
    channel_00:
      sigma_frac: 0.03
      char_time_us: 12.0
```

Enabling requires explicitly configuring σ (matching the mode) and `char_time_us` — globally or per channel; there are no built-in physics defaults. Smearing settings are keyed by real channels and are not collapsed under `--uniform-channel`. Native LEE power-law pulses are **not** smeared or grouped: their energies are already post-smearing.

### Truth sidecars

Native LEE writes per-pulse truth to `<save-path>/salting/lee_truth.hdf5` and smearing writes every grouped+smeared pulse to `salting/pulse_truth.hdf5`, one row per pulse and channel. `global_event_idx` is the zero-based viewer event index; `series_num` and `event_in_series` identify the raw series and position within it. `onset_sample` is the sampled pulse onset **before** subtracting the template pretrigger for insertion. Pulse truth adds `energy_smeared_eV` (what the trace contains), `energy_raw_eV` (pre-smear cluster sum), and `n_quanta`. A zero-pulse run still creates a valid empty truth file; disabled stages create no sidecar. Same seed + same inputs reproduce identical truth tables; the smearing RNG is independent of the LEE RNG and the noise generator.

**Dynamic range and clipping.** All injection is linear in floating-point current, bounded only by the single int16 ADC conversion (±5 µA full scale); the optional LEE-salting and background stages re-open the written files and re-quantize (a second/third ADC pass). Samples beyond full scale flatten at the rails, and the run prints a WARNING with the total clipped-sample count. This is digitizer saturation only — the TES response is modeled as perfectly linear, with no TES-level saturation, so keep expected pulse heights (checkable via the energy normalization above) within the physically linear regime.

## Continuous Spectrum-Sampled Generation (`continuous_trace_generation.py`)

Generates TES traces for **phonon-recoil devices whose signals are fully characterized by an energy spectrum** — 1-channel Si and 2-channel sapphire (Al2O3) — by sampling event energies directly from a physics spectrum. No HeRM file is required. The helium workflow above is unchanged: helium signals need HeRM's quantum microphysics (singlet/triplet/IR/qp arrival structure), which a spectrum sampler cannot replace.

### Devices and filter files

| filter file | built by | channels | correlated noise |
|---|---|---|---|
| `inputs/herald_filter.hdf5` | `scripts/create_filter_file_Si.py` | 1 (Si substrate) | — |
| `inputs/al2o3_filter.hdf5` | `scripts/create_filter_file_Al2O3.py` | 2 (one sapphire substrate) | 2×2 CSD |

The Al2O3 filter file stores per-channel templates, PSDs, dP/dI, a 2×2 noise CSD (the two channels share one substrate, so their noise is correlated), and the default shared-LEE rate as the `shared_lee_rate_hz` root attribute. The generator samples the channel pair jointly through the CSD's Cholesky decomposition; 1-channel runs use the per-channel PSD path.

Every simulated event has one true energy, deposited uniformly in a **cuboid** volume (`device:` section, e.g. 10 × 10 × 1 mm for the Al2O3 example). Positions are saved as truth only — the response has no position dependence. Signal energy is split across channels by `collection_efficiency` fractions (default 0.5/0.5 for 2 channels, [1.0] for 1); every signal is present in **every** channel of the device.

### Energy spectra

Every population — the signal and each LEE population — picks one spectrum type; the menu is identical everywhere:

| type | parameters | shape |
|---|---|---|
| `power_law` | `energy_min_ev`, `energy_max_ev`, `power_law_index` (α) | dN/dE ∝ E^−α on [min, max] |
| `mono` | `energy_ev` | delta function at one energy |
| `flat` | `energy_min_ev`, `energy_max_ev` | uniform on [min, max] |
| `exponential` | `energy_min_ev`, `energy_max_ev`, `scale_ev` (τ) | dN/dE ∝ exp(−E/τ), truncated to the window |
| `custom` | `file` | HeRM-style two-column text file (energy [eV], rate [events/kg/day/eV]) sampled through its CDF: `np.interp(u, cumsum(rates)/cumsum(rates)[-1], energies)` |
| `wimp` | `mass_gev`, `sigma_cm2`, `target`, `energy_min_ev`, `energy_max_ev` | standard-halo-model recoil spectrum on `Si`, `Al2O3`, or a single isotope (e.g. `Si-28`); native port of HeRM's `WIMP_Generation.py`, output in events/kg/day/eV |

For `wimp` and `custom` spectra, `rate_hz: null` derives the event rate from the physics exposure: `rate_hz = total_rate[events/kg/day] × exposure_kg_day / run_seconds` (the derivation is printed). The analytic types (`mono`/`flat`/`power_law`/`exponential`) require an explicit `rate_hz`.

### LEE populations

LEE is configured in a top-level `lee_populations:` section as independent populations, each with its own rate, spectrum, and seed:

- **`shared`** — LEE coincident in both channels of a 2-channel device: one Poisson stream; the **identical onset sample** in each channel; **independent per-channel energy draws**. A single `spectrum:` block broadcasts to both channels, or give per-channel spectra with `spectrum: {channels: {channel_00: {...}, channel_01: {...}}}`. If `rate_hz` is omitted, the filter file's `shared_lee_rate_hz` attribute is used (YAML/CLI override it).
- **`singles.channel_XX`** — single-channel LEE, one block per channel.

`rate_hz: 0` cleanly disables any population (no events, no RNG draws consumed).

### Configuration and CLI precedence

Full annotated schema with per-key comments: `inputs/run_config_Al2O3.yaml`; every key of every section is tabulated in `inputs/README.md`. `inputs/run_config_Si.yaml` carries the same sections for Si (omit `lee_populations.shared`, use `collection_efficiency: [1.0]`); its flat `lee:` section belongs to the helium script and is ignored here with a NOTE (a `salting:` section is rejected). Compact schema:

```yaml
signal:                        # spectrum-sampled events in ALL channels
  enabled: true
  spectrum: {...}              # one of the six types above
  rate_hz: null                # or events/s; null + wimp/custom derives from exposure
  exposure_kg_day: 0.01        # used only when rate_hz is null (wimp/custom)
  collection_efficiency: [0.5, 0.5]
  seed: 123
lee_populations:
  shared:   {rate_hz: ..., spectrum: {...}, seed: ...}
  singles:
    channel_XX: {rate_hz: ..., spectrum: {...}, seed: ...}
smearing:                      # identical schema to the helium pipeline; one
  enabled: true                # resolution draw per injected pulse, all populations
  mode: relative               # 'relative' | 'absolute'
  sigma_frac: 0.02             # or sigma_eV; char_time_us required but unused
  seed: 45
device:                        # optional; affects truth positions only
  geometry: cuboid             # with size_x_mm / size_y_mm / size_z_mm
```

Precedence (HeRM-style): explicit CLI values override YAML; `--enable-*`/`--disable-*` beat YAML `enabled:` (`--disable-*` wins over YAML `enabled: true`); passing a population parameter alone never enables a disabled population (a NOTE prints instead). Every population parameter is on the CLI, in dash or underscore form: `--signal-rate-hz`, `--signal-seed`, `--signal-exposure-kg-day`, `--signal-collection-efficiency 0.3 0.7`, and spectrum parameters `--signal-spectrum-type`, `--signal-energy-min-ev`, `--signal-energy-max-ev`, `--signal-energy-ev`, `--signal-power-law-index`, `--signal-exp-scale-ev`, `--signal-mass-gev`, `--signal-sigma-cm2`, `--signal-target`, `--signal-file` — plus `--enable-signal/--disable-signal` and the identical set for each LEE population (`--lee-shared-*`, `--lee-single-00-*`, `--lee-single-01-*`). When CLI spectrum parameters are given for a population, they replace that population's YAML spectrum definition (merged type + params).

### Generating Al2O3 waveforms from spectra

1. **Build the filter file** (once, deterministic):

   ```bash
   python scripts/create_filter_file_Al2O3.py   # writes inputs/al2o3_filter.hdf5
   ```

   Contains the per-channel templates, PSDs, dP/dI, the 2×2 correlated-noise CSD (the two channels share one sapphire substrate), and the default shared-LEE rate (`shared_lee_rate_hz` attribute).

2. **Configure the run** in `inputs/run_config_Al2O3.yaml`: signal spectrum + rate/exposure (`signal:`), LEE populations (`lee_populations:`), energy resolution (`smearing:`), and crystal dimensions (`device:`, e.g. 10 × 10 × 1 mm). Every key in every section is documented in `inputs/README.md`.

3. **Generate traces**:

   ```bash
   python scripts/continuous_trace_generation.py \
       --filter-file inputs/al2o3_filter.hdf5 \
       --processing-setup inputs/run_config_Al2O3.yaml \
       --save-path ./outputs/ --time 600
   ```

   Any YAML value can be overridden on the CLI, e.g. replacing the WIMP signal with a 100 eV monoenergetic line at 0.1 Hz:

   ```bash
   python scripts/continuous_trace_generation.py \
       --filter-file inputs/al2o3_filter.hdf5 \
       --processing-setup inputs/run_config_Al2O3.yaml \
       --save-path ./outputs/ --time 600 \
       --signal-spectrum-type mono --signal-energy-ev 100 --signal-rate-hz 0.1
   ```

4. **Inspect** with `scripts/event_viewer.ipynb`: set `TRACE_PATH` to the new `outputs/continuous_I9_<timestamp>/` directory; the per-population truth markers are auto-discovered from `salting/event_truth.hdf5`.

1-channel Si is the same recipe with `scripts/create_filter_file_Si.py` + `inputs/run_config_Si.yaml` (omit `lee_populations.shared`, use `collection_efficiency: [1.0]`).

Base flags mirror the helium script: `--event-length-sec` (10), `--series-length-sec` (600), `--fs` (1.25e6), `--max-events`, `--filesize-lim-GB` (1), `--comment`, `--no-noise`, `--noise-seed`, `--template-tag`, `--dpdi-tag`, `--dpdi-poles` (2), `--uniform-channel`, and the smearing flags (`--enable-smearing/--disable-smearing`, `--smear-mode`, ...).

### Truth sidecar and behavior notes

Per-event truth is written to `<save-path>/salting/event_truth.hdf5`: one row per (population, channel) pulse with `population` (`signal` | `lee_shared` | `lee_single`), `global_event_idx`, `series_num`, `event_in_series`, `onset_sample` (before pretrigger subtraction), `energy_raw_eV`, `energy_smeared_eV`, `event_start_epoch_s`, and uniform-in-cuboid `position_x/y/z_mm` for signal rows (NaN for LEE). Rows are sorted by (channel_idx, onset_sample). Same seeds + same config reproduce identical truth and traces (noise additionally needs `--noise-seed`; the wall-clock epoch/series fields differ between runs by construction, as in the helium pipeline).

There is no dead-time model: pulses overlap and superpose intentionally before the single ADC conversion. Coincident shared pulses and signal pile-up add linearly and clip silently at the ADC rails; the run prints a warning with the total clipped-sample count, and truth rows identify the overlaps. As in the helium pipeline, this is digitizer saturation only (±5 µA int16 full scale) — the TES response is modeled as perfectly linear.

## Event Viewer (`scripts/event_viewer.ipynb`)

Interactive Jupyter notebook for inspecting generated traces alongside HeRM truth data:

- **All-channels grid** — 24-panel trace overview with recoil info, interactive event slider
- **Single sensor with truth** — zoomed trace with truth hit table (channel, count, energy, timing) and arrival-time markers
- **Sensor heatmap** — pulse amplitude or truth energy on the physical HeRALD v1 hex-packed layout

Set `TRACE_PATH` and `HERM_H5_PATH` (optional, for truth overlay) in the config cell. `LEE_H5_PATH = None` auto-discovers `<TRACE_PATH>/salting/lee_truth.hdf5` (and `pulse_truth.hdf5`); `SHOW_LEE`/`SHOW_PULSES` toggle the onset markers (exact stored onsets, independent of downsampling, without the trigger offset; a mismatched sampling rate, invalid schema, or inconsistent raw-series identity raises an error rather than misaligning markers). Continuous-generation runs are viewed the same way: `EVENT_H5_PATH = None` auto-discovers `salting/event_truth.hdf5` and `SHOW_EVENTS` toggles per-population onset markers (`signal`, `lee_shared`, `lee_single`, each with count + energy in the legend) and the onset/energy table. The selected-channel view also prints onset sample, time in ms, and energy. The energy heat map remains HeRM truth only and does not include LEE energy.

## Project Structure

```
pytessim/
  pytessim/
    core/
      backgrounds/           # Background_Manager, Background_Factory, per-topology factories
      noise/Noise_Factory.py  # Noise generation from PSDs/CSDs
      tracegen.py             # Shared trace-generation helpers (templates, smearing,
                              #   LEE machinery, truth writers, ADC, EventTruthWriter)
      spectra.py              # Energy-spectrum samplers (WIMP, mono, flat, exponential,
                              #   power_law, custom)
    utils/                    # Metadata generation, YAML config, time conversion
  scripts/
    herm_trace_generation.py  # HeRM → TES traces pipeline (helium)
    continuous_trace_generation.py  # Spectrum-sampled generation (Si, Al2O3)
    create_filter_file_Si.py  # Synthetic 1-channel Si filter file
    create_filter_file_Al2O3.py  # Synthetic 2-channel sapphire filter file (CSD)
    event_viewer.ipynb        # Interactive trace + truth viewer
  inputs/
    run_config_Si.yaml        # Run config: herm + continuous (1-ch Si)
    run_config_Al2O3.yaml     # Run config: continuous (2-ch Al2O3)
    README.md                 # Reference for every YAML key and filter file
    herald_filter.hdf5        # Synthetic 1-channel Si filter file
    al2o3_filter.hdf5         # Synthetic 2-channel sapphire filter file (CSD)
```
