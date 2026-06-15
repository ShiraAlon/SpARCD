# SpARCD: Spectral Analysis for Region Connectivity Differences

Official implementation of the **SpARCD** method presented in:

**SpARCD: Spectral Analysis for Region Connectivity Differences**

Preprint: https://arxiv.org/abs/2602.05807

---

## Overview

SpARCD is a graph-based method for identifying groups of features that contribute to connectivity changes between two states. The method was developed with applications to functional connectivity analysis in fMRI data, but it can be applied more broadly to compare networks across conditions.

This repository contains:

* The implementation of the SpARCD algorithm.
* All simulation studies presented in the manuscript.
* Utility functions used throughout the simulations.
* Saved outputs generated during the reported experiments.

All simulations reported in the manuscript can be reproduced using the notebooks provided in this repository.

---

## Repository Structure

```text
.
├── simulations/
│   ├── Simulation_1.ipynb
│   ├── Simulation_2.ipynb
│   ├── ...
│   ├── simulation_1_functions.py
│   ├── simulation_2_functions.py
│   ├── ...
│   └── outputs/
│
├── src/
│   └── simulation_functions.py
│
└── README.md
```

### `simulations/`

Contains Jupyter notebooks reproducing all simulation experiments reported in the manuscript, including:

* Three block-structure simulation settings.
* Two covariance-perturbation simulation settings.

Each notebook includes:

* Data generation.
* Application of SpARCD.
* Performance evaluation.
* Visualization of results.

The folder also contains supporting Python functions and the saved outputs generated during the reported experiments.

### `src/`

Contains reusable source code for the project.

* `simulation_functions.py` includes the core utility functions shared across simulations and can be imported into new experiments.

---

## Requirements

The code was developed and tested using Python 3.

Main dependencies include:

```text
numpy
scipy
pandas
matplotlib
networkx
scikit-learn
jupyter
```

Additional packages may be required depending on the specific notebook.

---

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd <repository-name>
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Alternatively, install the dependencies manually.

---

## Reproducing the Simulations

To reproduce the experiments:

1. Launch Jupyter Notebook:

```bash
jupyter notebook
```

2. Navigate to the `simulations/` directory.

3. Open the desired notebook.

4. Run all cells sequentially.

The notebooks are self-contained and reproduce the simulation results presented in the manuscript.

---

## Outputs

The repository includes saved outputs from all reported simulation runs.

These outputs are provided to:

* Facilitate verification of the reported results.
* Allow comparison with newly generated runs.
* Reduce computation time when reproducing figures and tables.

---

## Citation

If you use this code in your research, please cite:

```text

Yoffe, Shira, et al.
SpARCD: A Spectral Graph Framework for Revealing Differential Functional Connectivity in fMRI Data.
arXiv preprint arXiv:2602.05807 (2026).
```

Preprint available at:

https://arxiv.org/abs/2602.05807

A BibTeX entry will be added upon publication.

---

## Contact

For questions regarding the code or methodology, please contact:

Shira Yoffe
Email: shira.yoffe@mail.huji.ac.il
