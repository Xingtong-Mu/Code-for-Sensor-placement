# Sparse Pressure Sensor Placement for Joint Estimation

This repository contains the code and data for the paper **“Sparse pressure sensor placement for angle-of-attack estimation and airfoil surface pressure reconstruction.”**

## Files

- `pressure_layout.py`: Shared implementation of the Matérn pressure surrogate, EnKF, sensor layout search, evaluation metrics and plotting.
- `compare_random.py`: Comparison with random sensor layouts.
- `compare_uniform.py`: Comparison with uniform-index placement.
- `compare_cosine.py`: Comparison with cosine placement.
- `compare_deim.py`: Comparison with DEIM placement.
- `compare_pod_extrema.py`: Comparison with POD mode-extrema placement.
- `compare_mutual_information.py`: Comparison with Gaussian mutual-information placement.
- `compare_marginal_variance.py`: Comparison with marginal-variance placement.
- `compare_e_optimal.py`: Comparison with E-optimal placement.
- `experiment_surrogate.py`: Pressure surrogate validation.
- `experiment_search_ablation.py`: Comparison between covariance shortlisting and full-neighborhood search.
- `experiment_sensitivity.py`: Sensitivity analysis of sensor count, ensemble parameters and measurement disturbances.
- `run_all.py`: Entry point for running the experiments together.
- `requirements.txt`: Python dependencies.
- `data/rae2822.npz`: Processed RAE2822 pressure data, tap coordinates and fixed training, layout-design and test indices.

The original wind-tunnel database is available from the [National Wind Tunnel Facility](https://www.nwtf.ac.uk/dataset/2687/).

## Installation

Use Python 3.10 or newer. Open a terminal in the repository directory and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Code

Run all eight baseline comparisons and the surrogate validation:

```bash
python run_all.py
```

Run all experiments, including search ablation and sensitivity analysis:

```bash
python run_all.py --all-experiments
```

Each comparison can also be run independently. For example:

```bash
python compare_uniform.py
python compare_deim.py
```

Run the additional experiments separately:

```bash
python experiment_surrogate.py
python experiment_search_ablation.py
python experiment_sensitivity.py
```

To specify the data and output locations:

```bash
python compare_uniform.py --data data/rae2822.npz --output my_outputs
```

## Outputs

Results are generated automatically in the `outputs` directory. Depending on the experiment, they include error tables, sensor layout indices, pressure predictions, search histories and vector figures in PDF and SVG formats.

The main configuration is defined in `DEFAULTS` in `pressure_layout.py`.
