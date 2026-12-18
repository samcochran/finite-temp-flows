"""Coordinate maps and local energies: folx and augmented dynamics against direct autodiff, the pair map's defining
properties, and the exact local energy of the non-interacting oscillator. Networks get random, non-trivial weights;
CNFs use the solver settings of training."""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ftflows.energy import local_energy
from ftflows.evaluation import FoldSearch
from ftflows.fields import FermiNetField
from ftflows.flows import (CNF, ResidualMap, WithPairMap, kato_kappa, log_det_pair_map, pade_u, pair_map_inverse,
                           pair_map)
from ftflows.model import flatten
from ftflows.system import HarmonicTrap

OMEGA = 1 / 36
SYSTEM = HarmonicTrap(N=2, n_up=1, omega=OMEGA)
K = jnp.asarray(SYSTEM.states()[11])
LOG_PAIR_MAP_PARAMS = jnp.log(jnp.array([2.9, 21.0]))


def random_field(key, system=SYSTEM, scale=2.0, shift=0.2):
    """FermiNetField with every weight scaled by `scale` plus Gaussian noise of std `shift`."""
    field = FermiNetField(jax.random.PRNGKey(0), system.omega, system.spins())
    leaves, treedef = jax.tree.flatten(field)
    keys = jax.random.split(key, len(leaves))
    leaves = [leaf * scale + shift * jax.random.normal(k, leaf.shape) if eqx.is_array(leaf) else leaf
              for leaf, k in zip(leaves, keys)]
    return jax.tree.unflatten(treedef, leaves)


def points(key, n=4):
    """Typical configurations: base samples of the state K."""
    return jax.vmap(SYSTEM.sample_base, (0, None))(jax.random.split(key, n), K)


def assert_nontrivial(flow, xs, min_shift=0.5):
    shift = jnp.abs(jax.jit(jax.vmap(flow.map))(xs) - xs).max(axis=(1, 2))
    assert jnp.all(shift > min_shift), "the map should move every point appreciably"


def reference_local_energy(map_logdet, x):
    """Direct forward-mode autodiff of log|Psi| (works through the ODE solver with the ForwardMode adjoint)."""
    def log_abs(q):
        z, lam = map_logdet(q.reshape(x.shape))
        return jnp.real(SYSTEM.log_phi(K, z)) + 0.5 * lam

    q = x.ravel()
    grad = jax.jacfwd(log_abs)(q)
    lap = jnp.trace(jax.jacfwd(jax.jacfwd(log_abs))(q))
    return -0.5 * (lap + grad @ grad) + SYSTEM.potential(x)


def test_field_smooth_at_contact():
    """det J_f at contact does not depend on the direction from which the electrons approach each other."""
    flow = ResidualMap(random_field(jax.random.PRNGKey(1)))
    center = jnp.array([1.0, -2.0])
    angles = jnp.linspace(0, jnp.pi, 8, endpoint=False)
    u = 1e-7 * jnp.stack([jnp.cos(angles), jnp.sin(angles)], -1)
    xs = jnp.stack([center + u, center - u], 1)
    logdet = jax.vmap(lambda x: flow.map_logdet(x)[1])(xs)
    assert jnp.allclose(logdet, flow.map_logdet(jnp.stack([center, center]))[1], atol=1e-6)


@pytest.mark.parametrize("with_pair_map", [False, True])
def test_residual_local_energy(with_pair_map):
    flow = ResidualMap(random_field(jax.random.PRNGKey(1)))
    if with_pair_map:
        flow = WithPairMap(flow, LOG_PAIR_MAP_PARAMS)
    xs = points(jax.random.PRNGKey(2))
    assert_nontrivial(flow, xs)
    E = jax.jit(jax.vmap(lambda x: local_energy(SYSTEM, flow, K, x)[0]))(xs)
    assert jnp.allclose(E, jax.jit(jax.vmap(lambda x: reference_local_energy(flow.map_logdet, x)))(xs), rtol=1e-9)


@pytest.mark.parametrize("with_pair_map", [False, True])
def test_cnf_local_energy(with_pair_map):
    """Augmented dynamics against autodiff through the solver, both at the solver settings used in training."""
    field = random_field(jax.random.PRNGKey(3))
    flow, reference = CNF(field), CNF(field, adjoint=diffrax.ForwardMode())
    if with_pair_map:
        flow, reference = WithPairMap(flow, LOG_PAIR_MAP_PARAMS), WithPairMap(reference, LOG_PAIR_MAP_PARAMS)
    xs = points(jax.random.PRNGKey(4))
    assert_nontrivial(flow, xs)
    E = jax.jit(jax.vmap(lambda x: local_energy(SYSTEM, flow, K, x)[0]))(xs)
    assert jnp.allclose(E, jax.jit(jax.vmap(lambda x: reference_local_energy(reference.map_logdet, x)))(xs), rtol=1e-3)


@pytest.mark.parametrize("with_pair_map", [False, True])
def test_cnf_inverse(with_pair_map):
    flow = CNF(random_field(jax.random.PRNGKey(5)))
    if with_pair_map:
        flow = WithPairMap(flow, LOG_PAIR_MAP_PARAMS)
    zs = points(jax.random.PRNGKey(6))
    round_trip = jax.jit(jax.vmap(lambda z: flow.map(flow.inverse(z)[0])))(zs)
    assert jnp.allclose(round_trip, zs, atol=1e-3 / np.sqrt(OMEGA))


def test_pair_map():
    kappa, a, L = kato_kappa(1.0, 2), 2.9, 21.0
    xs = points(jax.random.PRNGKey(7))
    log_det = jax.jit(jax.vmap(lambda x: jnp.linalg.slogdet(
        jax.jacfwd(lambda q: pair_map(q.reshape(2, 2), kappa, a, L).ravel())(x.ravel()))[1]))(xs)
    assert jnp.allclose(log_det, jax.vmap(lambda x: log_det_pair_map(x, kappa, a, L))(xs), atol=1e-10)
    round_trip = jax.jit(jax.vmap(lambda x: pair_map_inverse(pair_map(x, kappa, a, L), kappa, a, L)))(xs)
    assert jnp.allclose(round_trip, xs, atol=1e-10)
    assert jnp.isclose(jax.grad(lambda r: pade_u(r, kappa, a, L))(0.0), kappa)


def test_non_interacting_local_energy_is_exact():
    """With lam = 0 and the identity map, E_L(x) is the base state's energy at every x."""
    system = HarmonicTrap(N=4, n_up=2, omega=OMEGA, lam=0.0)
    K4 = jnp.asarray(system.states()[37])
    field = jax.tree.map(lambda w: 0.0 * w if eqx.is_array(w) else w,
                         FermiNetField(jax.random.PRNGKey(0), OMEGA, system.spins()))
    x = jax.vmap(system.sample_base, (0, None))(jax.random.split(jax.random.PRNGKey(8), 3), K4)
    exact = system.base_energies()[37]
    for flow in (ResidualMap(field), CNF(field)):
        E = jax.jit(jax.vmap(lambda xi: local_energy(system, flow, K4, xi)[0]))(x)
        assert jnp.allclose(E, exact, rtol=1e-8)


@pytest.mark.parametrize("N", [2, 4])
def test_fold_search(N):
    """The search finds a lower det J than the walkers, inside their radius, and scales with ell: for one field
    rescaled to each ell, the result is the same."""
    xs = 1.5 * np.random.default_rng(0).normal(size=(128, N, 2))
    radius = np.linalg.norm(xs, axis=-1).max()
    vec, field_of = flatten(random_field(jax.random.PRNGKey(1), HarmonicTrap(N=N, n_up=N // 2, omega=1.0)))
    results = []
    for ell in (2.0, 10.0):
        flow_of = lambda v: ResidualMap(lambda x: ell * field_of(v)(x / ell))
        result = FoldSearch(flow_of, N, 2, ell)(vec, ell * xs)
        assert result["min_det"] < result["min_det_walkers"]
        assert np.linalg.norm(np.reshape(result["x_min"], (N, 2)), axis=-1).max() <= ell * radius * (1 + 1e-12)
        results.append(result["min_det"])
    assert np.isclose(*results, rtol=1e-6)
