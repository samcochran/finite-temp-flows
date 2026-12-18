"""N = 2 (one up, one down): accuracy against the exact reference, with and without the pair map, residual map
and CNF."""

from .shared import PREOPT, SHARED, with_tag


def preopt_tag(coupling):
    return f"pair_preopt_N2_1u1d_lam{coupling:g}"


def get_preopt_config(coupling):
    return {**PREOPT, "coupling": coupling, "tag": preopt_tag(coupling)}


def get_config(flow="residual", pair_map=False, coupling=6, **overrides):
    cfg = {**SHARED, "N": 2, "n_up": 1, "coupling": coupling, "flow": flow,
           "pair_map": preopt_tag(coupling) if pair_map else None, **overrides}
    return with_tag(cfg)
