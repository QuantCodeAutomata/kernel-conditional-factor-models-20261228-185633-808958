# Guide for coding agents and contributors

This repository implements the simulation study of Christophe Beney and Damir Filipović, *Kernel
conditional factor models*, arXiv:2612.39817 (2026): Section 7 with Tables 1 to 4, Appendix C and
Appendix E. All data are simulated.

## Layout

- `src/`: library modules. `src/config.py` holds every parameter with its source in the paper.
- `data/generate_synthetic.py`: the only place that generates the data of the experiments.
- `exp/`: `exp1` to `exp5` and `sensitivity`. They call `src/` and contain no methods of their own.
- `tests/`: all pytest tests. Small fixtures are in `tests/conftest.py`.
- `results/`: tables, figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest                        # all tests
python -m pytest -m "not market_data"   # the same tests; no test loads market data
python -m exp.exp1                      # also exp2, exp3, exp4, exp5, sensitivity
./reproduce.sh                          # tests and all experiments in the required order
```

The commands always run the configuration of the paper; there is no reduced mode. `exp4` reads the
saved results of `exp1` to `exp3`, `exp5` those of `exp1` and `exp2`, and `sensitivity` those of
`exp1` to `exp4`.

## Conventions

- Parameters belong only in `src/config.py`, as module-level constants with meaning, unit and source.
- Random streams are derived from `BASE_SEED`, the model, s, M and the number of the panel. Give a
  new kind of panel its own stream number in `data/generate_synthetic.py`.
- For the kernel k(1)k(2), B_t is a Kronecker product. Use `apply_b` in `src/matrix_problem.py`
  instead of forming the matrix, which is 2025 x 2025 per period.
- Parallel runs use one BLAS thread per process, through `run_parallel` in `src/simulation.py`.
- No API keys are needed. If market data is ever added, load it only in `data/`, mark its tests
  `market_data`, and keep the keys in an uncommitted `.env`.
- Save only aggregate tables and static figures in `results/`.

The experiment commands overwrite the files in `results/`, but not `results/RESULTS.md`. After a
rerun, check its numbers and verdicts against the new files and update them by hand.
