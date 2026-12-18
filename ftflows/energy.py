"""log Psi_K and local energies E_L = -(Lap log|Psi| + |grad log|Psi||^2) / 2 + V.

Explicit maps (residual maps): one folx forward-Laplacian pass through log|Psi_K|. CNFs: the map quantities from
the augmented dynamics, combined with the base state by the chain rule (folx cannot see through the ODE solver).

The CNF local energy is adapted from vmc/energy/kinetic.py in
https://github.com/sygaldry-tech/cnf-paper (MIT, see licenses/cnf-paper-LICENSE).
"""

import jax
import jax.numpy as jnp
from folx import forward_laplacian

from .flows import WithPairMap, is_cnf


def log_psi(system, flow, K, x):
    z, lam = flow.map_logdet(x)
    return system.log_phi(K, z) + 0.5 * lam


def _local_energy_explicit(system, flow, K, x):
    def log_abs(q):
        z, lam = flow.map_logdet(q.reshape(x.shape))
        return jnp.real(system.log_phi(K, z)) + 0.5 * lam

    r = forward_laplacian(log_abs)(x.ravel())
    g = r.jacobian.dense_array.ravel()
    return -0.5 * (r.laplacian + g @ g) + system.potential(x)


def _local_energy_cnf(system, flow, K, x):
    """Also returns log det J_f of the CNF itself (without the pair map), to monitor how far it compresses."""
    z, S, c, lam, gam, ell = flow.quantities(x)
    log_base = lambda p: system.log_phi(K, p.reshape(x.shape))
    g_base = jax.jacfwd(log_base)(z)
    H_base = jax.jacfwd(jax.jacfwd(log_base))(z)
    grad = S.T @ g_base + 0.5 * gam
    lap = jnp.einsum("ab,ai,bi->", H_base, S, S) + g_base @ c + 0.5 * ell
    E = jnp.real(-0.5 * (lap + grad @ grad) + system.potential(x))
    lam_cnf = lam - (flow.pair_map_log_det(x) if isinstance(flow, WithPairMap) else 0.0)
    return E, lam_cnf


def local_energy(system, flow, K, x):
    """(E_L, log det J_f); for explicit maps the log det is None (training computes det J itself)."""
    if is_cnf(flow):
        return _local_energy_cnf(system, flow, K, x)
    return jnp.real(_local_energy_explicit(system, flow, K, x)), None
