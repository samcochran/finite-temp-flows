"""Electrons in a 2D isotropic harmonic trap with bare Coulomb repulsion.

    H = sum_i [-Lap_i / 2 + omega^2 |x_i|^2 / 2] + lam sum_{i<j} 1 / |x_i - x_j|

Particles 0..n_up-1 are spin up, the rest spin down. Base states Phi_K are products of an up and a down
Slater determinant of Cartesian oscillator orbitals with nx + ny <= shells; K lists the occupied orbitals.
"""

import functools
import itertools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh_tridiagonal


def hermite_functions(z, nmax, omega):
    """Oscillator eigenfunctions phi_0..phi_nmax at z (any shape), last axis = n."""
    y = jnp.sqrt(omega) * z
    p0 = (omega / jnp.pi) ** 0.25 * jnp.exp(-y ** 2 / 2)
    ps = [p0, jnp.sqrt(2.0) * y * p0]
    for k in range(2, nmax + 1):
        ps.append(jnp.sqrt(2.0 / k) * y * ps[-1] - jnp.sqrt((k - 1.0) / k) * ps[-2])
    return jnp.stack(ps[: nmax + 1], -1)


@dataclass(frozen=True)
class HarmonicTrap:
    N: int
    n_up: int
    omega: float
    lam: float = 1.0
    shells: int = 3
    tail: float = 6.0       # sampling grid extends this many oscillator lengths beyond the Wigner scale

    def spins(self):
        return (1,) * self.n_up + (-1,) * (self.N - self.n_up)

    def orbitals(self):
        return np.array([(nx, n - nx) for n in range(self.shells + 1) for nx in range(n, -1, -1)])

    def states(self):
        """[n_states, N] occupied orbital indices, up block first."""
        n_orb = len(self.orbitals())
        ups = itertools.combinations(range(n_orb), self.n_up)
        downs = list(itertools.combinations(range(n_orb), self.N - self.n_up))
        return np.array([u + d for u in ups for d in downs])

    def base_energies(self):
        e = self.omega * (self.orbitals().sum(1) + 1.0)
        return e[self.states()].sum(1)

    def _orbital_values(self, x):
        o = self.orbitals()
        hx = hermite_functions(x[..., 0], self.shells, self.omega)
        hy = hermite_functions(x[..., 1], self.shells, self.omega)
        return hx[..., o[:, 0]] * hy[..., o[:, 1]]

    def log_phi(self, K, x):
        """log Phi_K(x) (complex: the phase carries the sign)."""
        nu = self.n_up
        M = self._orbital_values(x)[:, K]
        val = jnp.log(jnp.linalg.det(M[:nu, :nu]).astype(complex)) - 0.5 * math.lgamma(nu + 1)
        if self.N > nu:
            val = val + jnp.log(jnp.linalg.det(M[nu:, nu:]).astype(complex)) - 0.5 * math.lgamma(self.N - nu + 1)
        return val

    def potential(self, x):
        i, j = np.triu_indices(self.N, 1)
        r = jnp.sqrt(jnp.sum((x[i] - x[j]) ** 2, -1))
        return 0.5 * self.omega ** 2 * jnp.sum(x ** 2) + self.lam * jnp.sum(1.0 / r)

    def spacing(self):
        """Interparticle length scale (lam / omega^2)^(1/3)."""
        return (self.lam / self.omega ** 2) ** (1 / 3)

    def extent(self):
        """Half-width of the region holding the samples."""
        return self.spacing() + self.tail / np.sqrt(self.omega)

    def wigner_separation(self):
        """Classical equilibrium separation of two particles."""
        return (2 * self.lam / self.omega ** 2) ** (1 / 3)

    def sample_base(self, key, K, ngrid=160):
        """Exact sample of |Phi_K|^2: each spin block is a projection DPP on a jittered grid."""
        k_up, k_down = jax.random.split(key)
        x = self._dpp(k_up, K[: self.n_up], ngrid)
        if self.N > self.n_up:
            x = jnp.concatenate([x, self._dpp(k_down, K[self.n_up:], ngrid)], 0)
        return x

    def _dpp(self, key, K, ngrid):
        n = len(K)
        X = self.extent()
        h = 2 * X / (ngrid - 1)
        g = jnp.linspace(-X, X, ngrid)
        grid = jnp.stack(jnp.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        U = self._orbital_values(grid)[:, K] * h

        def body(m, carry):
            x, Q, key = carry
            key, k_cell, k_jitter = jax.random.split(key, 3)
            w = jnp.clip(jnp.sum(U ** 2, 1) - jnp.sum((U @ Q.T) ** 2, 1), 0.0, None)
            cdf = jnp.cumsum(w)
            i = jnp.minimum(jnp.searchsorted(cdf, jax.random.uniform(k_cell) * cdf[-1]), grid.shape[0] - 1)
            xi = grid[i] + h * (jax.random.uniform(k_jitter, (2,)) - 0.5)
            u = self._orbital_values(xi)[K]
            v = u - Q.T @ (Q @ u)
            return x.at[m].set(xi), Q.at[m].set(v / jnp.linalg.norm(v)), key

        x, _, _ = jax.lax.fori_loop(0, n, body, (jnp.zeros((n, 2)), jnp.zeros((n, n)), key))
        return x

    def exact_levels(self, e_max, n_r=4000):
        """N = 2 levels up to e_max: centre of mass omega (n + 1) (degeneracy n + 1) plus the relative radial problems
        -u'' + (m^2 / r^2 + omega^2 r^2 / 4 + lam / r) u for every m (each m != 0 twice), by finite differences on
        r_i = (i - 1/2) h, Richardson-extrapolated from n_r and 2 n_r points."""
        assert self.N == 2
        return _exact_levels(self.omega, self.lam, self.extent(), e_max, n_r)

    def exact_free_energy(self, T, window=40.0):
        """Exact F with every level up to `window` T above the ground state (the rest weigh < exp(-window))."""
        e0 = self.exact_levels(e_max=None)[0]
        e = self.exact_levels(e_max=e0 + window * T)
        return float(e0 - T * np.log(np.sum(np.exp(-(e - e0) / T))))


def _radial_operator(omega, lam, R, n, m):
    h = R / n
    r = h * (np.arange(1, n + 1) - 0.5)
    r_half = r + h / 2
    d = (r_half + np.r_[0.0, r_half[:-1]]) / (r * h ** 2) + m ** 2 / r ** 2 + 0.25 * omega ** 2 * r ** 2 + lam / r
    return d, -r_half[:-1] / (np.sqrt(r[:-1] * r[1:]) * h ** 2)


@functools.cache
def _exact_levels(omega, lam, extent, e_max, n_r):
    """All levels <= e_max (e_max None: the ground state only)."""
    R = 2 * extent
    if e_max is None:
        e1, e2 = (eigh_tridiagonal(*_radial_operator(omega, lam, R, n, 0), select="i", select_range=(0, 0))[0]
                  for n in (n_r, 2 * n_r))
        return np.array([omega + e2[0] + (e2[0] - e1[0]) / 3])
    levels = []
    for m in itertools.count():
        fine = eigh_tridiagonal(*_radial_operator(omega, lam, R, 2 * n_r, m), select="v",
                                select_range=(-np.inf, e_max - omega))[0]
        if fine.size == 0:
            break
        coarse = eigh_tridiagonal(*_radial_operator(omega, lam, R, n_r, m), select="i",
                                  select_range=(0, fine.size - 1))[0]
        rel = fine + (fine - coarse) / 3
        for n_com in range(int((e_max - rel.min()) / omega)):
            e = omega * (n_com + 1) + rel
            levels += list(np.repeat(e[e <= e_max], (n_com + 1) * (1 if m == 0 else 2)))
    return np.sort(levels)
