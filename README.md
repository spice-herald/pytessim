# pytessim

Simulation of TES (Transition Edge Sensor) datastreams for TESSERACT dark matter sensitivity projections. Generates realistic fake TES data by layering noise (from PSDs/CSDs), low-energy excess (LEE) pulses, and Geant4 signal backgrounds, then writes continuous-acquisition HDF5 files in pytesdaq format compatible with `detprocess` and `qetpy`.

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

**1. Create a filter file** with `scripts/create_filterFile.py` (or provide your own):

```bash
python scripts/create_filterFile.py   # writes inputs/herald_filter.hdf5 (2-pole dP/dI)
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

Add a top-level `lee:` section to the YAML supplied with `--processing-setup` (see `inputs/run_config.yaml`):

```yaml
lee:
  enabled: true
  rate_hz: 100.0        # events/second/channel
  energy_min_ev: 1.0
  energy_max_ev: 100.0
  power_law_index: 2.0  # dN/dE ∝ E^(-power_law_index)
  seed: 42
```

These are example values, not built-in physics defaults. An independent Poisson stream is generated for every channel; onsets are uniform over each trace's duration and pulses may overlap and clip at trace edges. All parameters can also be set on the CLI (`--enable-LEE --lee-rate-hz 100 --lee-energy-min-ev 1 ...`); explicit CLI values override YAML, `--disable-LEE` overrides YAML `enabled: true`, and `--lee-*` parameters alone do not enable injection. All four rate/spectrum parameters are required when native injection is enabled. The LEE seed controls LEE reproducibly but does not seed the noise generator. If `--enable-LEE` is used without a native `lee:` section or `--lee-*` parameters, the legacy PDF `salting:` workflow is selected instead; a present `lee:` section always selects native mode.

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

## Event Viewer (`scripts/event_viewer.ipynb`)

Interactive Jupyter notebook for inspecting generated traces alongside HeRM truth data:

- **All-channels grid** — 24-panel trace overview with recoil info, interactive event slider
- **Single sensor with truth** — zoomed trace with truth hit table (channel, count, energy, timing) and arrival-time markers
- **Sensor heatmap** — pulse amplitude or truth energy on the physical HeRALD v1 hex-packed layout

Set `TRACE_PATH` and `HERM_H5_PATH` (optional, for truth overlay) in the config cell. `LEE_H5_PATH = None` auto-discovers `<TRACE_PATH>/salting/lee_truth.hdf5` (and `pulse_truth.hdf5`); `SHOW_LEE`/`SHOW_PULSES` toggle the onset markers (exact stored onsets, independent of downsampling, without the trigger offset; a mismatched sampling rate, invalid schema, or inconsistent raw-series identity raises an error rather than misaligning markers). The selected-channel view also prints onset sample, time in ms, and energy. The energy heat map remains HeRM truth only and does not include LEE energy.

## Generic PPD Data Generation (`file_generation.py`)

Generates noise + LEE + Geant4 background traces for any supported topology. Requires a filter file (template, PSD, dP/dI) and processing/topology YAML configs.

```bash
# 1. Create filter file + LEE distributions: run examples/<topology>/ffgen.ipynb

# 2. Generate data
python scripts/file_generation.py \
    --time 180 --nchannels 1 \
    --event-length-sec 10 --series-length-sec 60 \
    --processing-setup examples/1ch_PPD/PPD_1ch.yaml \
    --template-file 1channel_ppd.hdf5 \
    --save-path ./output/ --comment test \
    --enable-noise --enable-LEE --enable-background \
    --topology-setup examples/1ch_PPD/PPD_1ch_topo.yaml
```

Worked examples in `examples/`: 1-channel PPD, 2-channel PPD, and GaAs sandwich.

**Processing YAML** — controls noise and LEE injection:

```yaml
filter_file: 1channel_ppd.hdf5
LEE_PDF_file: LEE_distributions.pkl
noise:
  channel_00:
    noise_tag: channel_00
salting:
  channel_00:
    template_tag: channel_00
    collection_efficiency: 1.0
    pdf_tag: singles
    pdf_bounds: [0, 100]
    dpdi_tag: channel_00
    dpdi_poles: 1
    rate: 0.5
```

**Topology YAML** — maps Geant4 volumes to detector factories:

```yaml
filter_file: 1channel_ppd.hdf5
background_file: Copper_Co57_germanium_reduced.root
topology:
  target_0:
    target_type: PPD_1ch
    G4ID: 0
    channel:
      channel_name: channel_00
      template_tag: channel_00
      dpdi_tag: channel_00
      dpdi_npoles: 1
      collection_efficiency: 1.0
```

## Project Structure

```
pytessim/
  pytessim/
    core/
      backgrounds/           # Background_Manager, Background_Factory, per-topology factories
      noise/Noise_Factory.py  # Noise generation from PSDs/CSDs
    utils/                    # Metadata generation, YAML config, time conversion
  scripts/
    file_generation.py        # Generic data generation (noise + LEE + backgrounds)
    herm_trace_generation.py  # HeRM → TES traces pipeline
    create_filterFile.py      # Synthetic filter file for HeRALD
    event_viewer.ipynb        # Interactive trace + truth viewer
  examples/
    1ch_PPD/                  # 1-channel PPD example (ffgen.ipynb + configs)
    2ch_PPD/                  # 2-channel PPD example
    1ch_GaAs/                 # GaAs sandwich example
```
