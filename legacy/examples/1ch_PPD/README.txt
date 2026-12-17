LEGACY WORKFLOW: these examples use legacy/file_generation.py (noise + LEE +
Geant4 background injection). For spectrum-sampled signal generation see
scripts/continuous_trace_generation.py and scripts/gaas_ppd_trace_generation.py
(main README.md and legacy/README.md).

In this example, we're simulating an example datastream from a 1-channel PPD. This includes noise, singles/shared LEE (differentiated by pulse shape, rate, and energy), and backgrounds from direct strikes. The following files are relevant:
- ffgen.ipynb : used to generate the filter file (containing signal/noise templates) and LEE .pkl file (containing LEE distributions)
- PPD_1ch.yaml : manages noise + LEE injection
- PPD_1ch_topo..yaml : manages background injection

Running ffgen.ipynb should create the following files: 
- 1channel_ppd.hdf5 
- LEE_distributions.pkl

In order to generate the data, the following code can be run:

python path/to/pytessim/legacy/file_generation.py --enable-noise --enable-LEE --enable-background --event-length-sec 10 --series-length-sec 60 --time 180 --processing-setup PPD_1ch.yaml --nchannels 1 --template-file 1channel_ppd.hdf5 --save-path ./generated/ --comment test --topology-setup PPD_1ch_topo.yaml

Run the command from inside this example directory: the paths in the *_topo.yaml file
(filter_file, background_file -> ../data/Copper_Co57_germanium_reduced.root) are relative to it.
