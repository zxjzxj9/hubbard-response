# Hubbard response

Numerical companion to **Charge response and the choice of learning variables in half-filled Hubbard chains** by Victor Zhang.

This repository compares learning the density functional directly with learning the ground energy as a function of the external potential, with or without concavity. It includes an exact-diagonalization solver, a static charge-response calculation, a spin-chain coordinate transformation, and paired error analysis.

## Quick check

Tested on x86-64 Linux with Python 3.12 and g++ 14. Use the Linux fork multiprocessing default of Python 3.12. The C++ build targets the local CPU. Run these commands from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash build.sh
python smoke.py
```

The smoke test uses 40 six-site Hamiltonians, checks the exact response, and trains the three primary models in a temporary directory.

## Full experiment

```bash
bash run.sh full 6
```

The last argument sets the main worker count. Run in a clean checkout. The full CPU sweep generates 115,328 ED examples and thousands of fits, with no external data. It writes datasets under `data/`, neural parameters under `weights/`, metrics under `results/`, and four vector plots under `paper/`. These directories are ignored by Git. Keep them for subsequent runs of `bash run.sh tables 6` (derived tables and plots) or `bash run.sh verify 6` (additional solver checks with the existing models).

## Results and conventions

The [benchmark tables](benchmarks/) contain the numerical summaries used in the manuscript for comparison. In [anchor.csv](benchmarks/anchor.csv) use the rows for 1,024 training potentials at ten sites, interaction 12 and disorder half-width 2. Multiply the energy MAE by one million to obtain 39.907 for F, 32.069 for E, 33.954 for C and 27.544 for H. Floating-point and optimizer differences across machines can change individual fits. Check statistical agreement.

- F and G fit the density functional with signed and nonnegative output weights. E and C fit the negative of the ground energy with signed and nonnegative weights. D, H, T and J apply spin-metric coordinates to F, G, E and C respectively.
- A, B, Q and V represent signed, constrained, quadratic-only and value-only polynomial fits. In the independent repeat, X and Y remove derivative labels from E and C. Suffix 2 doubles the iteration budget.
- E and F errors are whole-chain MAEs in hopping units. Density and potential errors are averaged over sites. The grid uses six paired streams and the anchor uses twelve. The held-out follow-up uses fresh seeds.
- The finite potential domain bounds the conjugate search. The claims cover representable densities on finite, open, half-filled chains.

## Implementation

See `design.py` and `extra_data.py` for sampling, `generate.py` and `ground.cpp` for ED, and `response.py` for susceptibility. The model drivers are `neural.py`, `balanced.py`, `bond.py` and `extra.py`. The local response diagnostic is in `local.py`. The shell driver lists statistical and verification steps in order. Protocol notes distinguish the initial grid and exploratory follow-ups.

OpenAI Codex assisted with experimental design, implementation, analysis and manuscript preparation.
