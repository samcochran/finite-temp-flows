# Invertibility and the variational bound in neural canonical transformations for fermions at finite temperature

Neural canonical transformations represent thermal states of interacting fermions by applying a learned coordinate map
to a set of orthonormal base states. The variational bound on the free energy is guaranteed only if this map is
invertible. This repository contains the code to train and compare three coordinate maps, for electrons in a 2D
harmonic trap:

- **Residual map:** `f(x) = x + g(x)`, where `g` is a neural network. Not guaranteed to be invertible.
- **Continuous normalizing flow (CNF):** `f` is the time-one map of `dy/dt = g(y)`, with the same network `g` as the
  vector field. Always invertible.
- **Pair map:** an invertible map with two parameters that provides the Coulomb hole and the electron-electron cusp
  for two electrons. Combined with either of the above.

For simplicity, the code refers to all of these as flows.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Everything runs on CPU in double precision.

```bash
uv sync
uv run --group dev pytest        # about 2 minutes
```

## Code

| module | contents |
|---|---|
| `system.py` | 2D trap, product base states (spin-up times spin-down Slater determinants), exact N = 2 reference |
| `fields.py` | the learned vector field (adapted from the Xie-Zhang-Wang residual electron map) |
| `flows.py` | coordinate maps: residual map, CNF (augmented dynamics), pair map |
| `energy.py` | log Psi and local energies |
| `sampling.py` | joint Metropolis chain on p(K) \|Psi_K\|^2 (for CNFs, on the fixed base) |
| `model.py` | system and flow from a config |
| `optimization.py` | stochastic reconfiguration, learning-rate schedules |
| `training.py` | training, resume, pre-optimization of the pair map |
| `evaluation.py` | evaluation with frozen parameters, fold search |
| `plotting.py`, `utils.py` | convergence plot of each run, results I/O |

## Saved results

The repository includes the results of every run in `results/`, so the figures and tables can be drawn without
retraining:

```bash
uv run python ftflows/experiments/figures.py
```

This writes the four figures of the paper to `results/figures/` (as `.pdf` and `.png`), and `tables.md` with the
values in Tables I and II and those quoted in the text (further seeds, the CNF without the pair map, the N = 4 training
medians, and the opposite-spin separations of Sec. V C). Energies are in units of omega =
1 / lambda_eff^2. The per-sample evaluation data are not stored, since they are large; the script regenerates the ones
it needs by evaluating the saved models again, which takes about 25 minutes the first time. The evaluation is
deterministic, so on the same platform the results are identical, and elsewhere they agree to within statistical error.

Settings live in `ftflows/experiments/configs/`. Each run directory `results/<tag>/` contains:

| file | contents |
|---|---|
| `config.json` | the run's settings |
| `train.json` | history of every update, fold searches during training, schedule state |
| `state.npz` | final parameters, state probabilities and walkers, and parameter snapshots every 100 updates |
| `eval.json` | evaluation with frozen parameters |
| `search.json` | fold search on the final model |
| `plots/convergence.png` | free energy, variance, learning rate and min det J_f during training |
| `samples.npz`, `positions.npz` | F_loc, det J_f, positions and states at every evaluation sample (not stored) |

The saved models can be loaded at any checkpoint, for example to compute det J_f or draw new samples:

```python
import jax.numpy as jnp
import numpy as np

from ftflows.evaluation import det_f, evaluate
from ftflows.model import build, flatten
from ftflows.utils import RESULTS_DIR, load_json

tag = "N2_1u1d_lam10_residual_plateau_s0"
config = load_json(RESULTS_DIR / tag / "config.json")
state = np.load(RESULTS_DIR / tag / "state.npz")
flow_of = flatten(build(config)[2])[1]
flow = flow_of(jnp.asarray(state["vec"]))                  # final model
early = flow_of(jnp.asarray(state["snapshot_vec"][3]))     # model after state["snapshot_it"][3] updates
print(det_f(flow, jnp.asarray(state["x"][0])))             # det J_f at one of the final walkers
evaluate(tag, seed=1)                                      # new samples: eval_seed1.json, samples_seed1.npz, ...
```

## Training again

To train every model again, run the scripts in `ftflows/experiments/` in the order below, one at a time; together they
take about 17 hours on a laptop CPU. Each run writes to `results/<tag>/` and checkpoints every 100 updates, so an
interrupted script can simply be rerun: finished runs are skipped and an interrupted one resumes exactly. The pair map's
parameters are pre-optimized automatically before the first run that uses them. Since the saved results are skipped as
finished, point `FTFLOWS_RESULTS` to a new directory first, for example `export FTFLOWS_RESULTS=$PWD/rerun`;
`figures.py` then draws from that directory.

| script | runs | paper | time |
|---|---|---|---|
| `ho_toy.py` | a fold in the 1D harmonic oscillator | Fig. 1 | a few minutes |
| `two_particle_models.py` | N = 2, lambda_eff = 6: residual map, residual + pair map, CNF + pair map | Table I, Figs. 2(a) and 3(a) | about 2 h |
| `two_particle_couplings.py` | N = 2, lambda_eff = 10: the same three models; residual map at lambda_eff = 2 | Table I, Figs. 2(b), 3(b) and 3(c), Sec. V A | about 2.5 h |
| `two_particle_seeds.py` | N = 2, residual map with and without the pair map at lambda_eff = 6 and 10, two more seeds | Secs. V A and V B | about 4 h |
| `four_particles.py` | N = 4, residual map at lambda_eff = 2, 6 and 10, 2000 updates | Table II, Fig. 4, Sec. V C | about 3.5 h |
| `cnf_without_pair_map.py` | N = 2, CNF without the pair map at lambda_eff = 6 | Sec. V B | about 4.5 h |

```bash
uv run python ftflows/experiments/ho_toy.py
uv run python ftflows/experiments/two_particle_models.py
uv run python ftflows/experiments/two_particle_couplings.py
uv run python ftflows/experiments/two_particle_seeds.py
uv run python ftflows/experiments/four_particles.py
uv run python ftflows/experiments/cnf_without_pair_map.py
```

The CNF without the pair map needs seven to nine solver steps per solve once det J_f is small, close to the limit of
ten (`max_steps` in `ftflows/flows.py`). On another platform it may exceed the limit and stop with an error; raising
`max_steps` lets it continue at a higher cost.

## Credits and license

This code is released under the MIT license (see `LICENSE`). Parts of it are adapted from the following repositories,
whose licenses are included in `licenses/`:

- [fermiflow/CoulombGas](https://github.com/fermiflow/CoulombGas) (Apache 2.0): the neural network in `fields.py`.
- [sygaldry-tech/cnf-paper](https://github.com/sygaldry-tech/cnf-paper) (MIT): the CNF in `flows.py`, its local energy in
  `energy.py`, and the stochastic reconfiguration in `optimization.py`.
