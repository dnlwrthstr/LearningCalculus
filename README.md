# Learning Calculus

This repository contains notebooks and materials for learning calculus, specifically focusing on differentiation rules and their implementation in Python.

## Contents

- `my_learning/`: Personal notebooks exploring calculus concepts.
    - `basic_derivatives.ipynb`: Table of common derivatives and SymPy examples.
    - `differentiation_rules.ipynb`: Detailed notes and Python code for differentiation rules (Chain, Product, Quotient).
    - `optimization_of_squared_loss.ipynb`: Derivation and visualization of minimizing Squared Loss.
    - `optimization_of_log_loss.ipynb`: Derivation and visualization of minimizing Log Loss.
- `coursera/`: Labs and assignments from Coursera courses.
    - `C2_W1_Lab_1_differentiation_in_python.ipynb`: Lab on differentiation in Python.

## Setup

To run the notebooks, install the required dependencies:

```bash
pip install -r requirements.txt
```

Notebook outputs are stripped automatically on commit, so running a notebook does not mark it as changed. After cloning, register the git filter once:

```bash
nbstripout --install --attributes .gitattributes
```

## Technologies Used

- Python
- SymPy (Symbolic Mathematics)
- NumPy (Numerical Computing)
- Matplotlib (Plotting)
- Jupyter Notebooks
