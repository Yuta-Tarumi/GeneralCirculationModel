# GeneralCirculationModel

This repository contains a compact shallow-water general circulation model
implemented with [JAX](https://github.com/google/jax).  The code is intended as
an educational starting point for experimenting with dynamical cores and
building intuition for atmospheric or oceanic flows.

## Features

- Two-dimensional beta-plane shallow-water dynamics with periodic boundaries.
- Fourth-order Runge--Kutta time stepping accelerated with `jax.jit`.
- Simple forcing modules and diagnostic utilities.
- Example integration scripts and unit tests that exercise the dynamical core.

## Getting started

Install the project dependencies with a single command and run the example
integration:

```bash
pip install -r requirements.txt
python examples/run_relaxation.py
```

Also, this repository needs to be added in the PYTHONPATH in your environment:

```bash
export PYTHONPATH="/path/to/GeneralCirculationModel:$PYTHONPATH"
```

To visualize the flow interacting with bottom topography, install
``matplotlib`` and run the topographic wave example. The script saves a PNG
figure to `figure/topographic_wave.png`, creating the directory if needed so
the test problem results live alongside the repository when you generate
them:

```bash
python examples/topographic_wave.py
```

If a full JAX installation is unavailable, the repository ships with a lightweight
`jax` compatibility layer implemented in pure Python.  This fallback supports the
provided examples and tests but does not replace real JAX performance.

Run the unit tests with:

```bash
pytest
```

The example script prints basic energetics diagnostics while integrating a
Gaussian height perturbation subject to weak thermal relaxation.

### Earth-like SPEEDY-inspired test

An additional example sets up an Earth-like integration inspired by the SPEEDY
model's default horizontal and vertical resolution (8×48×96) on a flat planet
with a 40,000 km equatorial circumference. Orography, sea surface temperature,
and diurnal solar forcing are ignored while the beta-plane dynamical core and
thermal relaxation are retained:

```bash
python examples/earth_like_test.py
```
