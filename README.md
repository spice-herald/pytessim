# pytessim

TES (Transition Edge Sensor) datastream simulation for TESSERACT dark matter
sensitivity projections: layers filter-file noise (PSD/CSD), low-energy-excess
(LEE) pulses, and signal populations sampled from physics spectra or HeRM
output, writing continuous-acquisition pytesdaq HDF5 compatible with
`detprocess` and `qetpy`.

## Installation

Requires the TESSERACT-internal packages [detprocess](https://github.com/spice-herald/detprocess), [pytesdaq](https://github.com/spice-herald/pytesdaq), [pytesio](https://github.com/spice-herald/pytesio), [qetpy](https://github.com/spice-herald/qetpy), plus `numpy`, `scipy`, `pandas`, `pyyaml`, `uproot`, `vaex`, `matplotlib`, `tqdm`, `cloudpickle`.

```bash
cd pytessim && pip install -e .          # pure Python
pip install -e '.[dev]'                  # + pytest
```

`cloudpickle` is needed only by the notebooks in `legacy/examples/`.

### Running tests

```bash
python -m unittest discover -s tests     # or: python -m pytest tests
```

The tests are self-contained: they write temporary filter files and outputs
and need neither `inputs/*.hdf5` nor HeRM files. They take about a minute.

Three generators share infrastructure (`pytessim/core/tracegen.py`). The
helium pipeline needs HeRM's per-quanta microphysics. Simple substrates
(Si, Al2O3) use the spectrum sampler with no HeRM file, and GaAs + PPD adds
scintillation light on top of it. Run-config YAMLs are shared; see
`inputs/README.md` for every key. The original `file_generation.py` workflow (noise + LEE + Geant4 backgrounds
for TESSERACT PPD/GaAs modules) and its examples are in `legacy/` (see
`legacy/README.md`).

## Helium Trace Generation (`herm_trace_generation.py`)

Converts HeRM output (per-quanta arrival times/energies per sensor:
`singlet`/`triplet`/`ir`/`qp`) into TES traces — template convolution with HeRM
weights, optional noise, LEE injection, quanta grouping + smearing — and writes
pytesdaq HDF5.

### Quick start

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

   Useful flags: `--no-noise`, `--max-events N`, `--uniform-channel` (one
   channel's template/PSD for all sensors).

### LEE injection (`lee:` section, helium script)

LEE pulses add `E eV × (current/eV template)` in floating-point current before
the single ADC conversion (HeRM weights / legacy collection efficiency are not
applied to LEE):

```yaml
lee:
  enabled: true
  rate_hz: 100.0        # events/second/channel (example, not a default)
  energy_min_ev: 1.0
  energy_max_ev: 100.0
  power_law_index: 2.0  # dN/dE ∝ E^(-α)
  seed: 42
```

Independent Poisson stream per channel; onsets uniform per trace, so pulses
overlap and clip at trace edges. CLI flags mirror the keys (`--lee-rate-hz`,
...); CLI overrides YAML, `--disable-LEE` beats `enabled: true`, parameters
alone never enable injection, all four rate/spectrum values are required when
enabled, and the LEE seed does not seed noise.

### Quanta grouping + energy smearing (`smearing:` section, both scripts)

Models TES resolvability and detector resolution: quanta are sorted per sensor
and clustered while consecutive gaps are ≤ `char_time_us` (order of the
template rise time, e.g. 10 µs); each cluster is ONE pulse at its first-quanta
onset with the summed energy, and each cluster energy gets one smearing draw:

- `relative` (default): `E × (1 + N(0, sigma_frac))` — multiplicative
  (e.g. phonon-collection position dependence).
- `absolute`: `E + N(0, sigma_eV)`, clamped ≥ 0 — fixed eV baseline resolution.

Filter-PSD noise alone already gives a reconstructable resolution: put only the
*extra* contributions in σ (or keep PSD noise low and budget full resolution in
σ). Enabling requires σ (matching the mode) and `char_time_us`, globally or per
`channels:` override — no built-in defaults; settings are keyed by real
channels and not collapsed under `--uniform-channel`. Native LEE pulses are
already post-smearing and are not smeared again. The continuous generator
applies one draw per injected pulse and does not cluster (its
`char_time_us` is schema-only).

### Truth sidecars (helium script)

`<save-path>/salting/lee_truth.hdf5` (native LEE) and `salting/pulse_truth.hdf5`
(grouped+smeared pulses): one row per pulse and channel with
`global_event_idx`/`series_num`/`event_in_series`, `onset_sample` (**before**
template pretrigger subtraction), energies (`energy_smeared_eV` = what the
trace contains, `energy_raw_eV` = pre-smear sum, `n_quanta`). Empty runs still
write a valid empty file; disabled stages write none. Same seeds + inputs
reproduce identical truth (smearing/LEE/noise RNGs independent).

**Dynamic range.** All injection is linear floating-point current bounded by
one int16 ADC conversion (±5 µA); salting/background stages re-quantize the
written files (extra ADC passes). Saturation flattens at the rails and prints a
WARNING with the clipped-sample count — digitizer saturation only; the TES
response itself is modeled as perfectly linear.

## Continuous Spectrum-Sampled Generation (`continuous_trace_generation.py`)

For phonon-recoil devices whose signal is fully characterized by an energy
spectrum — 1-channel Si and 2-channel sapphire (Al2O3). One true energy per
event, split across channels by `collection_efficiency` (default 0.5/0.5, or
[1.0] for 1 channel), identical onset in every channel. With a `device:`
section, uniform-in-cuboid positions are drawn for truth only (response has no
position dependence).

| filter file | built by | channels | correlated noise |
|---|---|---|---|
| `inputs/herald_filter.hdf5` | `scripts/create_filter_file_Si.py` | 1 (Si) | — |
| `inputs/al2o3_filter.hdf5` | `scripts/create_filter_file_Al2O3.py` | 2 (one substrate) | 2×2 CSD (sampled jointly via Cholesky) |

### Energy spectra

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

### Signal timing: Poisson (default) or fixed pulse train

- **Poisson** (default, `--time T`): per trace, the event count is
  Poisson(`rate × T_event`) with uniform onsets — the expected count is
  `rate_hz × run_seconds` (or `total_rate × exposure_kg_day`), never exact.
- **Fixed** (`--signal-n-events N` or YAML `signal.n_events`): exactly N
  traces (`run_seconds = N × event_length_sec`, so `--time` is **not**
  passed), each with ONE signal pulse at the same onset sample,
  `onset_fraction` of the trace (default 0.5 = mid-trace; validated against
  the template pretrigger). `rate_hz`/`exposure_kg_day` are ignored (NOTE
  printed) and `--max-events` is rejected (the count is exact). Energies,
  smearing, positions, and noise are unchanged and **LEE stays Poisson** — so
  LEE sometimes overlaps the signal pulse and sometimes does not.

### LEE populations (`lee_populations:` section)

Independent populations, each with its own rate, spectrum, and seed:

- **`shared`** (2-channel only): one Poisson stream, identical onsets in both
  channels, independent per-channel energy draws. One `spectrum:` block
  broadcasts to both channels, or use `spectrum: {channels: {channel_00:
  {...}, channel_01: {...}}}`. Omitted `rate_hz` falls back to the filter
  file's `shared_lee_rate_hz` attribute.
- **`singles.channel_XX`**: single-channel LEE, one block per channel.

`rate_hz: 0` cleanly disables any population (no events, no RNG draws).

### Configuration, CLI, and recipe

Annotated schema: `inputs/run_config_Al2O3.yaml` (Si variant:
`run_config_Si.yaml` — omit `shared`, use `[1.0]`); every key tabulated in
`inputs/README.md`. Precedence: explicit CLI > YAML; `--disable-*` beats YAML
`enabled: true`; parameters alone never enable a population (NOTE printed).
Every key has a dash/underscore CLI twin: `--signal-rate-hz`,
`--signal-spectrum-type`, `--lee-shared-*`, `--lee-single-00-*`, `--smear-*`,
`--enable-signal/--disable-signal`, ...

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
smearing:                      # identical schema to the helium pipeline
  {enabled, mode, sigma_frac|sigma_eV, char_time_us, seed}
device:                        # optional; truth positions only
  {geometry: cuboid, size_x_mm, size_y_mm, size_z_mm}
```

1. Build the filter file (once, deterministic).
2. Configure `inputs/run_config_Al2O3.yaml`.
3. Generate:

   ```bash
   python scripts/continuous_trace_generation.py \
       --filter-file inputs/al2o3_filter.hdf5 \
       --processing-setup inputs/run_config_Al2O3.yaml \
       --save-path ./outputs/ --time 600          # Poisson signal
   # or, for 100k evenly spaced single-pulse traces (10 ms each):
   #   ... --signal-n-events 100000 --event-length-sec 0.01
   ```

   Any YAML value can be overridden on the CLI, e.g. a 100 eV mono line at
   0.1 Hz: `--signal-spectrum-type mono --signal-energy-ev 100
   --signal-rate-hz 0.1`. Base flags mirror the helium script
   (`--event-length-sec` 10, `--series-length-sec` 600 — must be ≥ 1 s (enforced), series
   names are second-resolution — `--fs` 1.25e6, `--no-noise`, `--noise-seed`,
   `--uniform-channel`, `--smear-*`, ...).

4. Inspect with `notebooks/event_viewer.ipynb` (`TRACE_PATH` = the
   `continuous_I9_<timestamp>/` dir; per-population truth markers
   auto-discovered from `salting/event_truth.hdf5`).

### Truth sidecar and behavior notes

`<save-path>/salting/event_truth.hdf5`: one row per (population, channel)
pulse — `population` (`signal` | `lee_shared` | `lee_single`),
`global_event_idx`, `series_num`, `event_in_series`, `onset_sample` (before
pretrigger subtraction), `energy_raw_eV`, `energy_smeared_eV`,
`event_start_epoch_s`, and `position_x/y/z_mm` for signal rows (NaN for LEE);
sorted by (channel, onset). Same seeds + config reproduce identical truth and
traces (noise also needs `--noise-seed`; wall-clock epoch/series fields differ
between runs by construction). No dead-time model: pulses superpose linearly
before the single int16 conversion and clip at the rails (WARNING printed with
the count) — digitizer saturation only.

## GaAs + PPD Scintillation Generation (`gaas_ppd_trace_generation.py`)

Spectrum-sampled generation for a scintillating GaAs substrate (1–2 phonon
channels) read out together with 1–2 photon detectors (PPDs, 1–2 channels
each) above and/or below it. It uses the same `signal:`, `smearing:`, and
per-device `lee_populations:` schema and resolvers as
`continuous_trace_generation.py` (shared via `pytessim.core.populations`),
and adds:

- **Per-device filter files.** `detectors.gaas` and each entry of
  `detectors.ppds` (`top`, `bottom`) point at their own filter file. Noise is
  independent between devices and CSD-correlated within a 2-channel device.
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
bottom PPD. Physics comes from the YAML only. The CLI covers run control
(`--time` or `--signal-n-events`, `--event-length-sec`, `--fs`,
`--noise-seed`, `--no-noise`, `--dpdi-poles`, ...).

```bash
python scripts/create_filter_file_GaAs_PPD.py   # gaas/ppd_top/ppd_bottom_filter.hdf5
python scripts/gaas_ppd_trace_generation.py \
    --processing-setup inputs/run_config_GaAs.yaml \
    --save-path ./outputs --signal-n-events 1000 --event-length-sec 0.01
```

Truth sidecars:

- `salting/event_truth.hdf5`: one row per pulse, same columns as above. PPD
  pulses use population `signal_light`.
- `salting/scintillation_truth.hdf5`: one row per signal event, with
  `energy_true_eV`, `energy_gaas_phonon_eV`, `n_photons_emitted` and
  `n_photons_escaped`, `escaped_energy_eV`, position, and per PPD side
  `omega_<side>_sr`, `n_photons_absorbed_<side>` and `energy_ppd_<side>_eV`.

The full parameter reference is in
[`inputs/README.md`](inputs/README.md#gaas--ppd-run_config_gaasyaml).

**Scans.** `scripts/scans/run_scan_GaAs.py` crosses light yield, GaAs
shared-LEE rate, and resolution with mono energies or WIMP masses. Because
the generator takes physics only from YAML, each run gets its own copy of
the base YAML (`run_config.yaml` in the run folder) with the scan values
written in. Defaults are in the CONFIG block at the top of the script, and
each run uses fixed timing (`--n-events` single-pulse traces).

```bash
python scripts/scans/run_scan_GaAs.py --light-yields 10 30 100 --energies-ev 5900
python scripts/scans/run_scan_GaAs.py --spectrum wimp --masses-gev 0.5 1 --dry-run
```

## Event Viewer (`notebooks/event_viewer.ipynb`)

Interactive trace + truth inspection: all-channels grid with event slider,
single-sensor view with truth table and onset markers, and a HeRALD v1
hex-layout heatmap (HeRM truth energy only). Set `TRACE_PATH` (+
`HERM_H5_PATH` for helium truth); `LEE_H5_PATH`/`EVENT_H5_PATH` = None
auto-discovers the truth sidecars, and `SHOW_LEE`/`SHOW_PULSES`/`SHOW_EVENTS`
toggle the onset markers (stored onsets, exact regardless of downsampling;
mismatched sampling or inconsistent series identity raises rather than
misaligning).

## Project Structure

```
pytessim/
  pytessim/core/          # tracegen.py (shared helpers: templates, smearing,
                          #   samplers, truth writers, ADC), spectra.py,
                          #   populations.py (signal/LEE YAML + CLI resolvers),
                          #   scintillation.py (GaAs light transport),
                          #   synthetic_filter.py (filter-file builder),
                          #   noise/Noise_Factory.py, backgrounds/
  pytessim/utils/         # metadata, YAML, time conversion
  scripts/
    herm_trace_generation.py      # HeRM -> TES traces (helium)
    continuous_trace_generation.py  # spectrum-sampled generation (Si, Al2O3)
    gaas_ppd_trace_generation.py    # GaAs + PPD scintillation generation
    create_filter_file_Si.py / _Al2O3.py / _GaAs_PPD.py  # synthetic filter files
    event_viewer_funcs.py         # EventLoader used by the notebooks + tests
    scans/                        # run_scan_GaAs.py (GaAs+PPD: light yield,
                                  #   LEE, resolution, energies/masses);
                                  #   run_scan_Al2O3.py (Al2O3: filter files,
                                  #   LEE, resolution, energies/masses);
                                  #   defaults in each CONFIG block;
                                  #   scan_common.py (shared plumbing)
  notebooks/
    event_viewer.ipynb            # trace + truth inspection
    check_filterFile.ipynb        # filter-file sanity checks
  inputs/                 # run configs, synthetic filter files, README.md
  legacy/                 # original file_generation.py workflow + examples
  tests/                  # python -m unittest discover -s tests
```
