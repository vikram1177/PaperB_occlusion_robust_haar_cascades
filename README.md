# Code and data for: Raising the occlusion robustness of boosted Haar cascades without occluded training data: candidate feature pools and feature location

Inderjeet Singh Gill and Vikram Mutneja, Department of ECE, Shaheed Bhagat Singh State University, Ferozepur, India.
Contact: vikram.mutneja@sbssu.ac.in

## Contents
- `code/paperB_features.py` - all experiments of the paper:
  - PART 1: per-feature analysis of the 63,960 Haar-like features (threshold windows, good-classifier rule, Youden retention, estimated occluder masks and coverage) -> `pb1_*` files.
  - PART 2: cascades from the Normal, Random, Robust-mean and Robust-worst pools and the unseen-occluder check, 5 splits -> `pb2_*` files.
  - PART 3: Normal, Stratified, three random pools, Robust-worst and the full feature search, 5 splits -> `pb3_*` files.
- `code/PaperB_Features_Run.ipynb` - Google Colab notebook that runs the script (CPU, High-RAM).
- `code/make_tables.py`, `code/make_figs.py` - rebuild the tables and Figures 1-3 of the paper from `results/`.
- `results/` - the result files used for every number in the paper (in the short names used by `make_tables.py`, e.g. `pb3_eq.csv` = `pb3_equal_fpr.csv`; the mask and heat-map arrays that the script saves as `pb1_mean_masks.npy` and `pb1_heatmaps.npz` are given here as `pb1_mean_masks.csv` and `pb1_heatmaps.csv`).
- `figures/` - Figures 1-3, written by `make_figs.py` (PDF, EPS and PNG).

## Data
Pure faces and non-faces are from the MIT CBCL Face Database #1 (public). The script reads one file, `pa_data.npz`, holding the 19 x 19 images after normalisation: 2,429 faces, 4,547 non-faces, one occluded training copy per face and nine occluded test copies per face (eye band, mask and random block at 10, 25 and 50% of the window), with labels and source-face names for the splits. Because the CBCL images remain under the terms of their original distribution, this file is not included here; it is available from the corresponding author on reasonable request. Every number in the paper can be checked from the files in `results/` without it.

## How to run
```
pip install numpy scipy pandas matplotlib
export PB_DATA=/path/to/pa_data.npz PB_ROOT=/path/to/output
PB_PART=12 python code/paperB_features.py     # parts 1 and 2
PB_PART=3  python code/paperB_features.py     # part 3 (full search takes a few hours on one CPU)
# results are written to $PB_ROOT/PaperB_Haar_Occlusion_Robustness/03_Results
python code/make_tables.py && python code/make_figs.py   # tables and Figures 1-3 from results/ (set PB_RESULTS for another folder)
```
The same steps on Google Colab: `code/PaperB_Features_Run.ipynb`.
Seeds 1-5 give the five splits of the paper. All settings are environment variables at the top of the script (PB_ROUNDS=200, PB_K=2000, PB_STEP=1).

## Licence
Code: MIT licence. The MIT CBCL images remain under the terms of their original distribution.
