# Legacy workflow

The original pytessim generator, kept for reference and for reproducing older
datasets. It is not maintained alongside the generators in `scripts/`.

| Path | What it is |
|---|---|
| `file_generation.py` | Noise + LEE (from `.pkl` distributions) + Geant4 background injection into continuous pytesdaq data, for TESSERACT PPD / GaAs modules |
| `examples/1ch_PPD`, `examples/2ch_PPD`, `examples/1ch_GaAs` | Processing YAML, topology YAML, and a filter-file notebook (`ffgen.ipynb` / `ff_gen.ipynb`) per setup; see each `README.txt` |
| `examples/data/Copper_Co57_germanium_reduced.root` | Geant4 background file shared by the examples |

Run an example from inside its folder; topology paths are relative to it:

```bash
cd legacy/examples/1ch_PPD
# run ffgen.ipynb first to write 1channel_ppd.hdf5 and LEE_distributions.pkl
python ../../file_generation.py --enable-noise --enable-LEE --enable-background \
    --event-length-sec 10 --series-length-sec 60 --time 180 \
    --processing-setup PPD_1ch.yaml --nchannels 1 --template-file 1channel_ppd.hdf5 \
    --save-path ./generated/ --comment test --topology-setup PPD_1ch_topo.yaml
```

Still in the package (not legacy): `pytessim/core/backgrounds/` and
`pytessim.utils.YamlTopConfig`. `scripts/herm_trace_generation.py
--enable-background --topology-setup` also uses them.

Known issue: `examples/2ch_PPD/PPD_2ch_topo.yaml` sets `target_type:
PPD_2lsch`, which is not a valid factory name (`PPD_1ch`, `PPD_2ch`,
`GaAs_1ch`, `HeRALD_Modane`). Background injection fails for that example
until it is changed to `PPD_2ch`.

`cloudpickle` (not a pytessim dependency) is needed only by the example
notebooks.
