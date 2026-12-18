"""N = 4 (two up, two down): folds forming during training, residual map without the pair map. The
learning rate is chosen by the same warmup as for N = 2, then held for a fixed number of updates in total."""

from .shared import SHARED, with_tag


def get_config(coupling=6, **overrides):
    cfg = {**SHARED, "N": 4, "n_up": 2, "coupling": coupling, "schedule": "warmup", "steps": 2000,
           **overrides}
    return with_tag(cfg)
