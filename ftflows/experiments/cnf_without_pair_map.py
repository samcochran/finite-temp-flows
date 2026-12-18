"""N = 2 (one up, one down) at lambda_eff = 6, plateau schedule: the CNF without the pair map (quoted in the text).

As det J_f decreases, the ODE becomes more expensive to solve. In our run the solver needed seven to nine steps per
solve after about 400 updates, close to its limit of ten (max_steps in ftflows/flows.py), and each update took about
five times as long as with the pair map. With another seed or platform the solver may exceed the limit and the run
stop with an error; raising max_steps lets it continue, at a higher cost. The number of steps is recorded as
ode_steps in the history of train.json. Run it last.

    uv run python ftflows/experiments/cnf_without_pair_map.py
"""

from ftflows.experiments.configs.two_particles import get_config
from ftflows.training import run

if __name__ == "__main__":
    run(get_config("cnf", pair_map=False, coupling=6))
