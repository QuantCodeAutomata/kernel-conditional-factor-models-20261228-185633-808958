# Kernel conditional factor models

Replication of the simulation study of

> Christophe Beney and Damir Filipović, *Kernel conditional factor models*,
> [arXiv:2612.39817](https://arxiv.org/abs/2612.39817), 2026.

The kernel factor estimator learns the loadings of a conditional factor model in a reproducing
kernel Hilbert space, jointly with the factors and their number, from a convex problem with a
trace norm penalty. The repository implements the estimator (Algorithm 1 with acceleration and a
duality-gap stopping rule), IPCA by alternating least squares and the simulation of Section 7. All
data are simulated; no market data and no API keys are needed.

## Experiments

| Command | Content | Part of the paper |
|---|---|---|
| `python -m exp.exp1` | Model 1: four factors, loading y(1)y(2) not linear in the characteristics | Table 1 |
| `python -m exp.exp2` | Model 2: return function with infinitely many factors | Table 2 |
| `python -m exp.exp3` | Model 3: common component, kernels k(1)k(2) and k(1) | Table 3 |
| `python -m exp.exp4` | λ equal to the noise level λ\*, bound of Corollary 6.4 | Table 4, Section 7.3, Appendix C |
| `python -m exp.exp5` | Warm start for an expanding window | Appendix E |
| `python -m exp.sensitivity` | Dependence of the results on the random draws and on details the paper leaves open | Tables 1 to 4, Appendix E |

`exp4` reads the saved results of `exp1` to `exp3`, `exp5` those of `exp1` and `exp2`, and
`sensitivity` those of `exp1` to `exp4`, so run them in this order after a change of the design. Each
command takes `--workers N` (default 4). With four processes, all of them together took about 1 hour
45 minutes, of which `exp3` took 50 minutes.

## Usage

```bash
pip install -r requirements.txt
python -m pytest          # tests
python -m exp.exp1        # one experiment
./reproduce.sh            # tests and all experiments
```

## Layout

- `src/config.py`: all parameters with their source in the paper
- `src/kernels.py`, `src/matrix_problem.py`, `src/estimator.py`: Nyström basis, Algorithm 1, estimator
- `src/ipca.py`: IPCA and the regression on the true loadings
- `src/noise_level.py`, `src/warm_start.py`: Corollary 6.4 and Appendix E
- `src/simulation.py`, `src/evaluation.py`, `src/reporting.py`, `src/paper_values.py`: shared
  simulation pipeline, error measure, result files and the values printed in the paper
- `data/generate_synthetic.py`: the three simulated models
- `exp/`: experiment scripts; `tests/`: pytest tests
- `results/`: tables and figures; findings are in `results/RESULTS.md`
