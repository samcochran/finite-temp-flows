import jax
import jax.numpy as jnp
import numpy as np

from ftflows.system import HarmonicTrap


def test_orbitals_are_orthonormal():
    system = HarmonicTrap(N=2, n_up=1, omega=0.25)
    g = np.linspace(-14, 14, 281)
    grid = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    phi = np.asarray(system._orbital_values(grid))
    overlap = phi.T @ phi * (g[1] - g[0]) ** 2
    assert np.allclose(overlap, np.eye(len(overlap)), atol=1e-8)


def test_base_sampler_matches_exact_moments():
    system = HarmonicTrap(N=2, n_up=1, omega=0.25)
    K = jnp.asarray(system.states()[13])
    x = jax.vmap(system.sample_base, (0, None))(jax.random.split(jax.random.PRNGKey(0), 4000), K)
    r2 = np.asarray(jnp.sum(x ** 2, -1))
    expected = (system.orbitals()[np.asarray(K)].sum(1) + 1) / system.omega
    assert np.all(np.abs(r2.mean(0) - expected) < 4 * r2.std(0) / np.sqrt(len(r2)))


def test_exact_levels_without_interaction():
    system = HarmonicTrap(N=2, n_up=1, omega=1.0, lam=0.0)
    levels = system.exact_levels(e_max=4.5, n_r=2000)
    assert np.allclose(levels, [2] + [3] * 4 + [4] * 10, atol=1e-6)
