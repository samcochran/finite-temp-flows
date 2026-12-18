SHARED = {
    # System: 2D harmonic trap, coupling lambda_eff = lam / sqrt(omega) (lam = 1), temperature T = theta * omega
    "theta": 0.5,
    "shells": 3,
    # Model: f is built from a FermiNetField (depth x width); pair_map = tag of a pair-map pre-optimization, or None
    "flow": "residual",
    "pair_map": None,
    "depth": 2,
    "width": 16,
    "seed": 0,
    # Sampling and optimization
    "batch": 4096,
    "mc_steps": 30,
    "lr": 1e-5,             # flow learning rate (logits: 2x); the warmup's starting rate
    "schedule": "plateau",  # plateau or warmup (see optimization.py)
    "steps": 10_000,        # cap (plateau) or number of updates (warmup)
    "window": 100,
    "warmup": 200,
    "warmup_test": 10,
    "check": 100,           # checkpoint and fold search every this many updates
}

PREOPT = {
    "theta": 0.5,
    "shells": 3,
    "states": 30,
    "samples": 1024,
    "validation_samples": 4096,
    "a0": 2.5,
    "L0_over_wigner": 1.5,
    "maxfev": 80,
}


def with_tag(cfg):
    """Set cfg["tag"] from the settings that distinguish runs, e.g. N2_1u1d_lam6_residual_pair_plateau_s0."""
    spins = f"{cfg['n_up']}u{cfg['N'] - cfg['n_up']}d"
    model = cfg["flow"] + ("_pair" if cfg["pair_map"] else "")
    return {**cfg, "tag": f"N{cfg['N']}_{spins}_lam{cfg['coupling']:g}_{model}_{cfg['schedule']}_s{cfg['seed']}"}
