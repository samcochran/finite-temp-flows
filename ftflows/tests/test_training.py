"""End to end: pre-optimization, training and evaluation, and exact resume."""

import numpy as np

from ftflows.evaluation import evaluate
from ftflows.experiments.configs import four_particles, two_particles
from ftflows.training import preoptimize, train
from ftflows.utils import RESULTS_DIR, load_json

SMALL = dict(batch=64, steps=6, check=3, warmup=2, warmup_test=1, window=1)
PREOPT = {**two_particles.get_preopt_config(6), "states": 4, "samples": 32, "validation_samples": 32, "maxfev": 4}


def test_two_particles_with_pair_map():
    preoptimize(PREOPT)
    for flow in ("residual", "cnf"):
        config = two_particles.get_config(flow, pair_map=True, **SMALL)
        train(config)
        result = evaluate(config["tag"], batches=4, burn=2, blocks=2)
        assert np.isfinite(result["F"]["mean"]) and abs(result["F_minus_exact"]) < 0.1


def test_four_particles():
    config = four_particles.get_config(6, batch=64, steps=6, check=2, warmup=3, warmup_test=1)
    train(config)
    record = load_json(RESULTS_DIR / config["tag"] / "train.json")
    lr = [h["lr"] for h in record["history"]]
    assert len(lr) == 6 and len(record["schedule"]["tests"]) == 3 and lr[3:] == [lr[3]] * 3    # fixed after the warmup
    assert "min_det" in record["checks"][-1]
    assert evaluate(config["tag"], batches=4, burn=2, blocks=2)["samples"] == 256
    samples = np.load(RESULTS_DIR / config["tag"] / "samples.npz")
    assert samples["det"].shape == (256,) and samples["x_low"].shape == (64, 4, 2)
    assert samples["det_low"][0] == samples["det"].min()
    positions = np.load(RESULTS_DIR / config["tag"] / "positions.npz")
    assert positions["x"].shape == (256, 4, 2) and positions["K"].shape == (256,)


def test_resume_reproduces_an_uninterrupted_run():
    full = two_particles.get_config("residual", batch=64, steps=6, check=3, schedule="warmup", lr=1e-3, seed=1,
                                    warmup=4, warmup_test=1)
    train(full)
    part = {**full, "steps": 3, "tag": full["tag"] + "_resumed"}
    train(part)
    train({**part, "steps": 6}, resume=True)
    F = lambda tag: [h["F"] for h in load_json(RESULTS_DIR / tag / "train.json")["history"]]
    assert np.allclose(F(full["tag"]), F(part["tag"]), rtol=0, atol=1e-12)
