"""N = 2 (one up, one down), plateau schedule: the residual map with and without the pair map at lambda_eff = 6 and 10,
for two more seeds each, to check that the results of seed 0 (Table I) are reproduced.

    uv run python ftflows/experiments/two_particle_seeds.py
"""

from ftflows.experiments.configs.two_particles import get_config, get_preopt_config
from ftflows.training import run_all

EXPERIMENTS = [get_config("residual", pair_map=pair_map, coupling=coupling, seed=seed)
               for seed in (1, 2) for coupling in (6, 10) for pair_map in (False, True)]

if __name__ == "__main__":
    run_all(EXPERIMENTS, get_preopt_config)
