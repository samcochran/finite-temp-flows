"""N = 2 (one up, one down) at lambda_eff = 6: residual map with and without the pair map, and CNF with the pair map,
against the exact reference, plateau schedule (Table I, Figs. 2(a) and 3(a)).

    uv run python ftflows/experiments/two_particle_models.py
"""

from ftflows.experiments.configs.two_particles import get_config, get_preopt_config
from ftflows.training import run_all

EXPERIMENTS = [
    get_config("residual", pair_map=False, coupling=6),
    get_config("residual", pair_map=True, coupling=6),
    get_config("cnf", pair_map=True, coupling=6),
]

if __name__ == "__main__":
    run_all(EXPERIMENTS, get_preopt_config)
