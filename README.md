# pytessim

TES (Transition Edge Sensor) datastream simulation for TESSERACT dark matter
sensitivity projections: layers filter-file noise (PSD/CSD), low-energy-excess
(LEE) pulses, and signal populations sampled from physics spectra or HeRM
output, writing continuous-acquisition pytesdaq HDF5 compatible with
`detprocess` and `qetpy`.

## Contents

- [Installation](#installation)
- [Which generator?](#which-generator)
- [Part 1 — Spectrum-sampled substrates: Si, Al2O3, GaAs + PPD](#part-1--spectrum-sampled-substrates-si-al2o3-gaas--ppd)
- [Part 2 — HeRM (helium) generation](#part-2--herm-helium-generation)
- [Common to all generators](#common-to-all-generators)
- [Project structure](#project-structure)

## Installation

Requires the TESSERACT-internal packages [detprocess](https://github.com/spice-herald/detprocess), [pytesdaq](https://github.com/spice-herald/pytesdaq), [pytesio](https://github.com/spice-herald/pytesio), [qetpy](https://github.com/spice-herald/qetpy), plus `numpy`, `scipy`, `pandas`, `pyyaml`, `uproot`, `vaex`, `matplotlib`, `tqdm`.

```bash
cd pytessim && pip install -e .          # pure Python
pip install -e '.[dev]'                  # + pytest
```

### Running tests

```bash
python -m unittest discover -s tests     # or: python -m pytest tests
```

The tests are self-contained: they write temporary filter files and outputs
and need neither `inputs/*.hdf5` nor HeRM files. They take about a minute.

## Which generator?

| Detector | Signal model | Script | Run config |
|---|---|---|---|
| Si (1 channel) | energy spectrum | `continuous_trace_generation.py` | `inputs/run_config_Si.yaml` |
| Al2O3 (2 channels, one substrate) | energy spectrum | `continuous_trace_generation.py` | `inputs/run_config_Al2O3.yaml` |
| GaAs (1–2 ch) + PPDs above/below | energy spectrum + scintillation light | `gaas_ppd_trace_generation.py` | `inputs/run_config_GaAs.yaml` |
| Helium (HeRALD) | HeRM per-quanta microphysics | `herm_trace_generation.py` | `inputs/run_config_Si.yaml` (`lee:`, `smearing:`) |

**Part 1** covers the three solid substrates. Their signal is fully described
by an energy spectrum, and they share one schema (`signal:`,
`lee_populations:`, `smearing:`, `device:`) and one set of resolvers
(`pytessim.core.populations`). **Part 2** covers helium, which needs HeRM's
per-quanta arrival structure (singlet/triplet/IR/qp) and has its own `lee:`
section and quanta clustering. All generators share templates, noise, ADC
conversion and file writing (`pytessim.core.tracegen`); every YAML key is
listed in [`inputs/README.md`](inputs/README.md).

The original `file_generation.py` workflow (noise + LEE + Geant4 backgrounds
for TESSERACT PPD/GaAs modules) and its examples are in `legacy/` (see
`legacy/README.md`).

---

# Part 1 — Spectrum-sampled substrates: Si, Al2O3, GaAs + PPD

Event energies are sampled directly from a physics spectrum and layered with
independent LEE populations, PSD/CSD noise, and optional per-pulse energy
smearing. No HeRM file is needed.

## Devices and filter files

| Device | Filter file(s) | Built by | Channels | Correlated noise |
|---|---|---|---|---|
| Si | `inputs/herald_filter.hdf5` | `scripts/create_filter_file_Si.py` | 1 | — |
| Al2O3 | `inputs/al2o3_filter.hdf5` | `scripts/create_filter_file_Al2O3.py` | 2 | 2×2 CSD |
| GaAs + PPD | `inputs/gaas_filter.hdf5`, `ppd_top_filter.hdf5`, `ppd_bottom_filter.hdf5` | `scripts/create_filter_file_GaAs_PPD.py` | 2 + 2 + 2 | CSD within each device, independent between devices |

The filter-file scripts are deterministic, and all three use
`pytessim.core.synthetic_filter`: two-pole templates, PSD and dP/dI per
channel, and a CSD (sampled jointly via Cholesky) for 2-channel devices. The
`filter_file_type` and `shared_lee_rate_hz` root attributes are written when
set.

**Device model.** Each signal event deposits ONE true energy, split across a
device's channels by `collection_efficiency` (default an equal split, `[1.0]`
for one channel), with the identical onset in every channel. Response has no
position dependence. With a `device:` section (or GaAs `size_*_mm`), a
uniform-in-cuboid position is drawn per signal event: it is stored in truth
for Si/Al2O3, and drives the light solid angles for GaAs.

## Energy spectra

Identical menu for the signal and every LEE population:

| type | parameters | shape |
|---|---|---|
| `power_law` | `energy_min_ev`, `energy_max_ev`, `power_law_index` | dN/dE ∝ E^−α on the window |
| `mono` | `energy_ev` | delta function |
| `flat` | `energy_min_ev`, `energy_max_ev` | uniform |
| `exponential` | `energy_min_ev`, `energy_max_ev`, `scale_ev` | dN/dE ∝ exp(−E/τ), truncated |
| `custom` | `file` | two-column text (energy [eV], rate [events/kg/day/eV]) sampled via CDF |
| `wimp` | `mass_gev`, `sigma_cm2`, `target`, `energy_min_ev`, `energy_max_ev` | standard-halo recoils on `Si`/`Al2O3`/single isotope |

For `wimp`/`custom`, `rate_hz: null` derives the rate from the exposure:
`rate_hz = total_rate[kg/day] × exposure_kg_day / run_seconds` (printed). The
analytic types require an explicit `rate_hz`.

## Signal timing: Poisson (default) or fixed pulse train

- **Poisson** (default, `--time T`): per trace, the event count is
  Poisson(`rate × T_event`) with uniform onsets. The expected count is
  `rate_hz × run_seconds` (or `total_rate × exposure_kg_day`), never exact.
- **Fixed** (`--signal-n-events N` or YAML `signal.n_events`): exactly N
  traces (`run_seconds = N × event_length_sec`, so `--time` is **not**
  passed), each with ONE signal pulse at the same onset sample,
  `onset_fraction` of the trace (default 0.5 = mid-trace; validated against
  the template pretrigger). `rate_hz`/`exposure_kg_day` are ignored (NOTE
  printed) and `--max-events` is rejected (the count is exact). Energies,
  smearing, positions and noise are unchanged, and **LEE stays Poisson**, so
  LEE sometimes overlaps the signal pulse and sometimes does not.

## LEE populations (`lee_populations:`)

Independent populations, each with its own rate, spectrum and seed (per
device for GaAs + PPD, under `detectors.<device>.lee_populations`):

- **`shared`** (2-channel devices only): one Poisson stream, identical onsets
  in both channels, independent per-channel energy draws. One `spectrum:`
  block broadcasts to both channels, or use `spectrum: {channels:
  {channel_00: {...}, channel_01: {...}}}`. Omitted `rate_hz` falls back to
  the filter file's `shared_lee_rate_hz` attribute.
- **`singles.channel_XX`**: single-channel LEE, one block per channel.

`rate_hz: 0` cleanly disables any population (no events, no RNG draws).

## Smearing (`smearing:`)

Same schema as the HeRM pipeline (see [Part 2](#quanta-grouping--energy-smearing-smearing)),
but with one smearing draw per injected pulse and no quanta clustering
(`char_time_us` is accepted for schema compatibility and unused):

- `relative` (default): `E × (1 + N(0, sigma_frac))`.
- `absolute`: `E + N(0, sigma_eV)`, clamped ≥ 0.

## Si and Al2O3 (`continuous_trace_generation.py`)

Annotated schema: `inputs/run_config_Al2O3.yaml` (Si variant:
`run_config_Si.yaml`: omit `shared`, use `[1.0]`). Precedence: explicit CLI >
YAML; `--disable-*` beats YAML `enabled: true`; parameters alone never enable
a population (NOTE printed). Every key has a dash/underscore CLI twin:
`--signal-rate-hz`, `--signal-spectrum-type`, `--lee-shared-*`,
`--lee-single-00-*`, `--smear-*`, `--enable-signal/--disable-signal`, ...

```yaml
signal:                        # spectrum-sampled events in ALL channels
  enabled: true
  spectrum: {...}              # one of the six types above
  rate_hz: null                # or events/s; null + wimp/custom derives from exposure
  n_events: null               # fixed timing: exact count, one pulse per trace
  onset_fraction: 0.5          # fixed-mode onset as a fraction of the trace
  collection_efficiency: [0.5, 0.5]
  seed: 123
lee_populations:
  shared:   {rate_hz: ..., spectrum: {...}, seed: ...}
  singles:
    channel_XX: {rate_hz: ..., spectrum: {...}, seed: ...}
smearing:
  {enabled, mode, sigma_frac|sigma_eV, char_time_us, seed}
device:                        # optional; truth positions only
  {geometry: cuboid, size_x_mm, size_y_mm, size_z_mm}
```

```bash
python scripts/create_filter_file_Al2O3.py        # once
python scripts/continuous_trace_generation.py \
    --filter-file inputs/al2o3_filter.hdf5 \
    --processing-setup inputs/run_config_Al2O3.yaml \
    --save-path ./outputs/ --time 600          # Poisson signal
# or, for 100k evenly spaced single-pulse traces (10 ms each):
#   ... --signal-n-events 100000 --event-length-sec 0.01
```

Any YAML value can be overridden on the CLI, e.g. a 100 eV mono line at
0.1 Hz: `--signal-spectrum-type mono --signal-energy-ev 100
--signal-rate-hz 0.1`. Other flags: `--uniform-channel`, `--dpdi-poles`,
plus the [common run flags](#common-run-flags).

## GaAs + PPD (`gaas_ppd_trace_generation.py`)

A scintillating GaAs substrate (1–2 phonon channels) read out with 1–2
photon detectors (PPDs, 1–2 channels each) above and/or below it. It uses the
same `signal:`, `smearing:` and per-device `lee_populations:` sections as
Si/Al2O3, and adds:

- **Per-device filter files.** `detectors.gaas` and each entry of
  `detectors.ppds` (`top`, `bottom`) point at their own filter file.
- **Scintillation light** (`scintillation:` section,
  `pytessim.core.scintillation`). Each signal event of energy E emits
  Poisson(light yield · E) photons. Each photon escapes the crystal with
  probability `extraction_efficiency`. It reaches PPD k with the exact solid
  angle Ω_k(r)/4π from the sampled event position, and is absorbed with
  `absorption_efficiency`. Photon energies come from the emission spectrum
  (`lines` or `file`).
- **Energy bookkeeping.** The GaAs phonon channels get E minus the escaped
  light, split by `signal.collection_efficiency`. Each PPD gets its absorbed
  light, split by its own `collection_efficiency`, at the same onset as the
  signal.

All channels are written into one pytesdaq file in the order GaAs, top PPD,
bottom PPD. Physics comes from the YAML only; the CLI covers run control
(`--time` or `--signal-n-events`, `--dpdi-poles`, and the
[common run flags](#common-run-flags)). Full parameter reference:
[`inputs/README.md`](inputs/README.md#gaas--ppd-run_config_gaasyaml).

```bash
python scripts/create_filter_file_GaAs_PPD.py     # once
python scripts/gaas_ppd_trace_generation.py \
    --processing-setup inputs/run_config_GaAs.yaml \
    --save-path ./outputs --signal-n-events 1000 --event-length-sec 0.01
```

## Truth sidecars

`<save-path>/salting/event_truth.hdf5`: one row per (population, channel)
pulse:
- `population` (`signal` | `lee_shared` | `lee_single`, plus `signal_light`
  for GaAs PPD pulses);
- `global_event_idx`, `series_num`, `event_in_series`;
- `onset_sample` (before pretrigger subtraction);
- `energy_raw_eV`, `energy_smeared_eV`;
- `event_start_epoch_s`;
- `position_x/y/z_mm` for signal rows (NaN for LEE).

Rows are sorted by (channel, onset).

GaAs + PPD also writes `salting/scintillation_truth.hdf5`, with one row per
signal event: `energy_true_eV`, `energy_gaas_phonon_eV`,
`n_photons_emitted` and `n_photons_escaped`, `escaped_energy_eV`, position,
and per PPD side `omega_<side>_sr`, `n_photons_absorbed_<side>` and
`energy_ppd_<side>_eV`.

## Scans

Two drivers in `scripts/scans/` share `scan_common.py`. They cross scan
dimensions with mono energies [eV] or WIMP masses [GeV], use fixed timing
(`--n-events` single-pulse traces per run), and write one folder per point
plus `scan_manifest.json`. Defaults are in the CONFIG block at the top of each
script; `--dry-run` prints the commands, and re-running resumes (finished
points are skipped unless `--overwrite`).

| Driver | Scan dimensions | How values reach the generator |
|---|---|---|
| `run_scan_Al2O3.py` | filter files, shared-LEE rate, resolution | CLI overrides on one shared base YAML |
| `run_scan_GaAs.py` | light yield, GaAs shared-LEE rate, resolution | a per-run copy of the base YAML (`run_config.yaml` in the run folder) |

```bash
python scripts/scans/run_scan_Al2O3.py --spectrum wimp --n-events 10000 \
    --lee-rates-hz 0 0.5 --resolutions 0.05
python scripts/scans/run_scan_GaAs.py --light-yields 10 30 100 --energies-ev 5900
```

---

# Part 2 — HeRM (helium) generation

`scripts/herm_trace_generation.py` converts HeRM output (per-quanta arrival
times and energies per sensor: `singlet`/`triplet`/`ir`/`qp`) into TES
traces. It convolves templates with the HeRM weights, then adds optional
noise, LEE injection, quanta grouping + smearing, and Geant4 backgrounds, and
writes pytesdaq HDF5. It does not use `signal:` or `lee_populations:`; the
number of channels comes from the HeRM file's `n_sensors`.

## Quick start

1. **Filter file** (or bring your own):

   ```bash
   python scripts/create_filter_file_Si.py   # -> inputs/herald_filter.hdf5 (2-pole dP/dI)
   ```

   The dP/dI prefactor sets pulse height; check with
   `qp.get_energy_normalization(time_array, template, dpdi=dpdi, lgc_ev=True)`
   (target 0.5–2 µA peak per 16 eV; int16 ADC clips at ±5 µA).

2. **Run HeRM** to produce the per-quanta truth H5.

3. **Generate traces:**

   ```bash
   python scripts/herm_trace_generation.py \
       --herm-file /path/to/Spectrum_Mono_ER_...h5 \
       --filter-file inputs/herald_filter.hdf5 \
       --save-path ./traces_out/ \
       --event-length-sec 10 \
       --uniform-channel channel_00 \
       --dpdi-poles 2
   ```

   Useful flags: `--max-events N`, `--uniform-channel` (one channel's
   template/PSD for all sensors), `--processing-setup` (for `lee:` and
   `smearing:`), plus the [common run flags](#common-run-flags).

## LEE injection (`lee:`)

A single flat section, separate from Part 1's `lee_populations:`. LEE pulses
add `E eV × (current/eV template)` in floating-point current before the
single ADC conversion. HeRM weights and the legacy collection efficiency are
not applied to LEE.

```yaml
lee:
  enabled: true
  rate_hz: 100.0        # events/second/channel (example, not a default)
  energy_min_ev: 1.0
  energy_max_ev: 100.0
  power_law_index: 2.0  # dN/dE ∝ E^(-α)
  seed: 42
```

Each channel gets an independent Poisson stream. Onsets are uniform per
trace, so pulses can overlap and get clipped at trace edges. CLI flags mirror
the keys (`--lee-rate-hz`, ...):
- CLI values override YAML, and `--disable-LEE` beats `enabled: true`.
- Passing parameters alone never enables injection.
- When enabled, all four rate/spectrum values are required.
- The LEE seed does not seed noise.

## Quanta grouping + energy smearing (`smearing:`)

This models TES resolvability and detector resolution. Quanta are sorted per
sensor and clustered while consecutive gaps are ≤ `char_time_us` (of order
the template rise time, e.g. 10 µs). Each cluster becomes ONE pulse at its
first-quantum onset with the summed energy, and gets one smearing draw:

- `relative` (default): `E × (1 + N(0, sigma_frac))`, a multiplicative term
  (e.g. phonon-collection position dependence).
- `absolute`: `E + N(0, sigma_eV)`, clamped ≥ 0, a fixed eV baseline
  resolution.

Filter-PSD noise alone already gives a reconstructable resolution, so put
only the *extra* contributions in σ (or keep PSD noise low and budget the full
resolution in σ).
- Enabling requires σ (matching the mode) and `char_time_us`, set globally or
  per `channels:` override; there are no built-in defaults.
- Settings are keyed by real channels and are not collapsed under
  `--uniform-channel`.
- Native LEE pulses are already post-smearing and are not smeared again.

## Truth sidecars

`<save-path>/salting/lee_truth.hdf5` (native LEE) and
`salting/pulse_truth.hdf5` (grouped + smeared pulses) have one row per pulse
and channel:
- `global_event_idx`, `series_num`, `event_in_series`;
- `onset_sample` (**before** template pretrigger subtraction);
- `energy_smeared_eV` (what the trace contains), `energy_raw_eV` (the
  pre-smear sum), and `n_quanta`.

Empty runs still write a valid empty file; disabled stages write none.

## Backgrounds

`--enable-background --topology-setup PATH` adds Geant4 backgrounds after
generation using `pytessim.core.backgrounds` (factory per `target_type` in the
topology YAML). Background stages re-quantize the written files, which adds
ADC passes.

---

# Common to all generators

## Common run flags

| Flag | Default | Notes |
|---|---|---|
| `--event-length-sec` | 10 | trace length |
| `--series-length-sec` | 600 | must be a multiple of the event length and ≥ 1 s (enforced; series are named to the second) |
| `--fs` | 1.25e6 | sampling rate [Hz] |
| `--no-noise` | off | pulse-only traces |
| `--noise-seed` | none | seeds NumPy's global RNG used by Noise_Factory (Part 1 generators) |
| `--filesize-lim-GB` | 1 | start a new dump within a series beyond this much trace data |
| `--comment` | per script | stored in file metadata |

Output goes to `<save-path>/continuous_I9_<timestamp>/` as
`cont_I9_<series>_F<dump>.hdf5`, with truth under `salting/`. Every event
carries `event_time`, which increases by the event length across dumps and
series as in real continuous data.

## Reproducibility and dynamic range

Same seeds + inputs reproduce identical truth and traces. Each population,
smearing and LEE stream has its own RNG; noise needs `--noise-seed` (or
`--no-noise`). Wall-clock epoch and series fields differ between runs by
construction.

All injection is linear floating-point current, followed by one int16 ADC
conversion (±5 µA); there is no dead-time model. Saturation flattens at the
rails and prints a WARNING with the clipped-sample count. That is digitizer
saturation only: the TES response itself is modeled as perfectly linear.

## Event viewer (`notebooks/event_viewer.ipynb`)

Interactive trace + truth inspection for both parts:
- an all-channels grid with an event slider;
- a single-sensor view with a truth table and onset markers;
- a HeRALD v1 hex-layout heatmap (HeRM truth energy only).

Set `TRACE_PATH` to the `continuous_I9_<timestamp>/` folder, plus
`HERM_H5_PATH` for helium truth. With `LEE_H5_PATH`/`EVENT_H5_PATH` = None,
the truth sidecars are found automatically. `SHOW_LEE`/`SHOW_PULSES`/
`SHOW_EVENTS` toggle the onset markers. Markers use the stored onsets, so
they are exact regardless of downsampling; mismatched sampling or an
inconsistent series identity raises an error rather than misaligning.

# Project structure

```
pytessim/
  pytessim/core/
    tracegen.py           # shared: templates, smearing, samplers, truth
                          #   writers, ADC, ContinuousSeriesWriter
    populations.py        # Part 1: signal/LEE YAML + CLI resolvers
    spectra.py            # Part 1: energy spectra (incl. WIMP)
    scintillation.py      # Part 1: GaAs light transport
    synthetic_filter.py   # Part 1: filter-file builder
    noise/                # Noise_Factory (PSD/CSD sampling)
    backgrounds/          # Part 2: Geant4 background factories
  pytessim/utils/         # metadata, YAML, time conversion
  scripts/
    continuous_trace_generation.py   # Part 1: Si, Al2O3
    gaas_ppd_trace_generation.py     # Part 1: GaAs + PPD
    create_filter_file_Si.py / _Al2O3.py / _GaAs_PPD.py
    scans/                           # Part 1: run_scan_Al2O3.py,
                                     #   run_scan_GaAs.py, scan_common.py
    herm_trace_generation.py         # Part 2: HeRM -> TES traces (helium)
    event_viewer_funcs.py            # EventLoader (notebooks + tests)
  notebooks/
    event_viewer.ipynb               # trace + truth inspection
    check_filterFile.ipynb           # filter-file sanity checks
  inputs/                 # run configs, synthetic filter files, README.md
  legacy/                 # original file_generation.py workflow + examples
  tests/                  # python -m unittest discover -s tests
```
