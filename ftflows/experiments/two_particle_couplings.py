"""N = 2 (one up, one down), plateau schedule, against the exact reference: at lambda_eff = 10 the residual map
folds inside the sampled region, so it is run with and without the pair map and as a CNF with the pair map
(Table I, Figs. 2(b), 3(b) and 3(c)); the residual map at lambda_eff = 2 does not fold.

    uv run python ftflows/experiments/two_particle_couplings.py
"""

from ftflows.experiments.configs.two_particles import get_config, get_preopt_config
from ftflows.training import run_all

EXPERIMENTS = [
    get_config("residual", pair_map=False, coupling=2),
    get_config("residual", pair_map=False, coupling=10),
    get_config("residual", pair_map=True, coupling=10),
    get_config("cnf", pair_map=True, coupling=10),
]

if __name__ == "__main__":
    run_all(EXPERIMENTS, get_preopt_config)
