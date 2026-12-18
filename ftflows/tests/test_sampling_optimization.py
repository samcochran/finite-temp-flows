"""The Metropolis chain's stationary distribution, the SR solve, the schedules, and antisymmetry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ftflows.energy import log_psi
from ftflows.fields import FermiNetField
from ftflows.flows import CNF, ResidualMap
from ftflows.optimization import PlateauSchedule, WarmupSchedule, sr
from ftflows.sampling import Chain
from ftflows.system import HarmonicTrap
from ftflows.tests.test_flows import random_field


@pytest.mark.parametrize("flow_type", [ResidualMap, CNF])
def test_chain_samples_the_joint_distribution(flow_type):
    """Identity map, no interaction: the chain must reproduce p(K) and the exact <|x_i|^2> of each state."""
    system = HarmonicTrap(N=2, n_up=1, omega=0.25, lam=0.0)
    field = jax.tree.map(lambda w: 0.0 * w if isinstance(w, jax.Array) else w,
                         FermiNetField(jax.random.PRNGKey(0), system.omega, system.spins()))
    flow = flow_type(field)
    states = [3, 17]
    logits = jnp.full(len(system.states()), -jnp.inf).at[jnp.array(states)].set(jnp.array([0.0, np.log(0.5)]))
    chain = Chain(system, flow)
    B = 2048
    walkers = chain.burn_in(flow, (jax.random.normal(jax.random.PRNGKey(1), (B, 2, 2)) * 2.0,
                                   jnp.full(B, states[0]), 1.0), logits, jax.random.PRNGKey(2))
    step = jax.jit(lambda w, k: chain.step(flow, w, logits, k))
    counts, r2 = np.zeros(2), np.zeros((2, 2))
    key = jax.random.PRNGKey(3)
    for _ in range(20):
        key, k = jax.random.split(key)
        walkers, x, idx, _, _, _ = step(walkers, k)
        for j, s in enumerate(states):
            sel = np.asarray(idx) == s
            counts[j] += sel.sum()
            r2[j] += np.asarray(jnp.sum(x[sel] ** 2, -1)).sum(0)
    r2 /= counts[:, None]
    assert np.isclose(counts[0] / counts.sum(), 2 / 3, atol=0.03)
    for j, s in enumerate(states):
        exact = (system.orbitals()[system.states()[s]].sum(1) + 1) / system.omega
        assert np.allclose(r2[j], exact, rtol=0.05)


@pytest.mark.parametrize("shape", [(40, 100), (100, 40)])
def test_sr_solves_the_least_squares_problem(shape):
    O = jax.random.normal(jax.random.PRNGKey(0), shape)
    eps = jax.random.normal(jax.random.PRNGKey(1), shape[:1])
    assert jnp.allclose(sr(O, eps, rcond=1e-12), jnp.linalg.pinv(O) @ eps, rtol=1e-6, atol=1e-9)


def test_plateau_schedule():
    sch = PlateauSchedule(cap=1000, window=10, warmup=40, warmup_test=10, halvings=1)
    rng = np.random.default_rng(0)
    for t in (10, 20):                       # steps linear in the rate: m = g1 / lr constant -> doubles
        g1 = [-1e-3 * sch.lr_factor(u - 1) * (1 + 0.01 * rng.normal()) for u in range(t - 9, t + 1)]
        sch.end_window(t, g1, [0] * 10, [], [])
    assert sch.lr_factor(20) == 4.0
    sch.end_window(30, list(1e-3 + 1e-5 * rng.normal(size=10)), [0] * 10, [], [])   # no descent -> halves
    assert sch.lr_factor(30) == 2.0
    for t in (50, 60, 70, 80, 90):           # flat objective and variance: the first window sets the reference, the
        sch.end_window(t, [], [0] * 10, [1.0] * 10, [0.1] * 10)   # rate halves after two misses, anneals after two more
    assert sch.halved == 1 and sch.trigger == "plateau" and sch.done(100) and sch.lr_factor(100) == 0.0
    fixed = WarmupSchedule(1000)
    assert fixed.is_test(200) and not fixed.is_test(300) and not fixed.done(1000)


@pytest.mark.parametrize("flow_type", [ResidualMap, CNF])
def test_antisymmetry_under_same_spin_exchange(flow_type):
    system = HarmonicTrap(N=4, n_up=2, omega=1 / 36)
    flow = flow_type(random_field(jax.random.PRNGKey(4), system))
    K = jnp.asarray(system.states()[123])
    x = jax.vmap(system.sample_base, (0, None))(jax.random.split(jax.random.PRNGKey(5), 1), K)[0]
    for i, j in ((0, 1), (2, 3)):
        swapped = x.at[jnp.array([i, j])].set(x[jnp.array([j, i])])
        a, b = jax.jit(jax.vmap(lambda y: log_psi(system, flow, K, y)))(jnp.stack([x, swapped]))
        assert jnp.isclose(a.real, b.real, rtol=1e-6) and jnp.isclose(jnp.cos(a.imag - b.imag), -1.0)
