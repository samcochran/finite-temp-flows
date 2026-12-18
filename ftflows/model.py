"""System and flow from a run config."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from .fields import FermiNetField
from .flows import CNF, WithPairMap, ResidualMap
from .system import HarmonicTrap
from .utils import RESULTS_DIR, load_json


def make_system(config):
    """(system, temperature) from a config: coupling lambda_eff = 1 / sqrt(omega), T = theta * omega."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError("float64 is required: import ftflows (its __init__ enables jax_enable_x64)")
    omega = (1.0 / config["coupling"]) ** 2
    system = HarmonicTrap(N=config["N"], n_up=config["n_up"], omega=omega, shells=config["shells"])
    return system, config["theta"] * omega


def build(config):
    """(system, temperature, flow) from a run config."""
    system, T = make_system(config)
    field = FermiNetField(jax.random.PRNGKey(config["seed"]), system.omega, system.spins(),
                          depth=config["depth"], width=config["width"])
    flow = ResidualMap(field) if config["flow"] == "residual" else CNF(field)
    if config["pair_map"] is not None:
        a_L = load_json(RESULTS_DIR / config["pair_map"] / "preopt.json")["a_L"]
        flow = WithPairMap(flow, jnp.log(jnp.asarray(a_L, float)))
    return system, T, flow


def flatten(flow):
    """(parameter vector, function vector -> flow)."""
    params, static = eqx.partition(flow, eqx.is_inexact_array)
    vec, unravel = ravel_pytree(params)
    return vec, lambda v: eqx.combine(unravel(v), static)
