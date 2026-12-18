"""N = 4 (two up, two down): folds forming during training (rate from the warmup, 2000 updates); Figure 4.

    uv run python ftflows/experiments/four_particles.py
"""

from ftflows.experiments.configs.four_particles import get_config
from ftflows.training import run_all

EXPERIMENTS = [get_config(coupling=c) for c in (2, 6, 10)]

if __name__ == "__main__":
    run_all(EXPERIMENTS)
