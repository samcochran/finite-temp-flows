"""Coordinate maps from the physical coordinates x to the base coordinates z.

    Psi_K(x) = Phi_K(f(x)) |det J_f(x)|^(1/2)

ResidualMap    f(x) = x + g(x) with g unconstrained, so f is not guaranteed to be invertible.
CNF            f is the time-one map of dy/dt = g(y), invertible for Lipschitz g. For local energies, augmented
               dynamics give z, S = dz/dx, c = Lap z, lam = log det S, gam = grad lam and ell = Lap lam.
WithPairMap    the full map f(Gamma(x)), with f either of the above and Gamma the two-particle pair map.

The pair map Gamma, like f, goes from physical to base coordinates. It keeps the center of mass and the direction of
x_1 - x_2, and sends the separation r to s(r) with

    s(r)^D = int_0^r D t^(D-1) exp(2 u(t)) dt,    u(r) = -kappa a^2 / (a + r) * exp(-(r / L)^2),

so det J_Gamma = exp(2 u(r)) and Psi_K(x) = (V_f Phi_K)(Gamma(x)) exp(u(r)): the exact Kato cusp
(u'(0) = kappa = lam / (D - 1) for opposite spins), a Coulomb hole of depth exp(-2 kappa a), and the identity
beyond the cutoff L. s is strictly increasing, so Gamma is invertible for any a, L > 0.

The CNF and its augmented dynamics are adapted from vmc/models/cnf.py in
https://github.com/sygaldry-tech/cnf-paper (MIT, see licenses/cnf-paper-LICENSE).
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from folx import forward_laplacian

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def kato_kappa(lam, D):
    return lam / (D - 1)


def pade_u(r, kappa, a, L):
    return -kappa * a ** 2 / (a + r) * jnp.exp(-(r / L) ** 2)


def s_of_r(r, kappa, a, L, D):
    """s(r) by 64-point Gauss-Legendre quadrature on [0, r] (differentiable)."""
    t = 0.5 * r * (jnp.asarray(_GL_X) + 1.0)
    integral = 0.5 * r * jnp.sum(jnp.asarray(_GL_W) * D * t ** (D - 1) * jnp.exp(2 * pade_u(t, kappa, a, L)))
    return integral ** (1.0 / D)


def _separation(x):
    rv = x[0] - x[1]
    return rv, jnp.sqrt(jnp.sum(rv ** 2))


def pair_map(x, kappa, a, L):
    """Physical x [2, D] -> y = Gamma(x)."""
    com = 0.5 * (x[0] + x[1])
    rv, r = _separation(x)
    yr = rv * (s_of_r(r, kappa, a, L, x.shape[1]) / r)
    return jnp.stack([com + 0.5 * yr, com - 0.5 * yr])


def pair_map_inverse(y, kappa, a, L, iters=80):
    """y [2, D] -> physical x = Gamma^-1(y), by bisection on the monotone s(r)."""
    D = y.shape[1]
    com = 0.5 * (y[0] + y[1])
    yv, sy = _separation(y)
    hi0 = sy * jnp.exp(2 * kappa * a / D) + 2 * a + 1.0      # s(r) >= r exp(-2 kappa a / D) bounds r from above

    def body(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        above = s_of_r(mid, kappa, a, L, D) > sy
        return jnp.where(above, lo, mid), jnp.where(above, mid, hi)

    lo, hi = jax.lax.fori_loop(0, iters, body, (0.0 * sy, hi0))
    xr = yv * (0.5 * (lo + hi) / sy)
    return jnp.stack([com + 0.5 * xr, com - 0.5 * xr])


def log_det_pair_map(x, kappa, a, L):
    """log det J_Gamma = 2 u(r)."""
    return 2 * pade_u(_separation(x)[1], kappa, a, L)


def _flat(g, shape):
    return lambda p: g(p.reshape(shape)).ravel()


class ResidualMap(eqx.Module):
    """z = x + g(x)."""

    field: eqx.Module

    def map(self, x):
        return x + self.field(x)

    def map_logdet(self, x):
        m = _flat(self.map, x.shape)
        p = x.ravel()
        return m(p).reshape(x.shape), jnp.linalg.slogdet(jax.jacfwd(m)(p))[1]


class CNF(eqx.Module):
    """Time-one map of dz/dt = g(z) (adaptive Tsit5, starting from a single step)."""

    field: eqx.Module
    rtol: float = eqx.field(static=True, default=1e-5)
    atol: float = eqx.field(static=True, default=1e-7)
    max_steps: int = eqx.field(static=True, default=10)
    adjoint: diffrax.AbstractAdjoint = eqx.field(static=True, default_factory=diffrax.RecursiveCheckpointAdjoint)

    def _solve(self, fn, y0, t0, t1):
        return diffrax.diffeqsolve(
            diffrax.ODETerm(fn), diffrax.Tsit5(scan_kind="bounded"), t0=t0, t1=t1, dt0=t1 - t0, y0=y0,
            stepsize_controller=diffrax.PIDController(rtol=self.rtol, atol=self.atol),
            max_steps=self.max_steps, saveat=diffrax.SaveAt(t1=True), adjoint=self.adjoint)

    def map(self, x):
        return self._solve(lambda t, y, args: self.field(y), x, 0.0, 1.0).ys[0]

    def map_logdet(self, x):
        g = _flat(self.field, x.shape)

        def dynamics(t, state, args):
            p, _ = state
            return g(p), jnp.trace(jax.jacfwd(g)(p))

        z, lam = self._solve(dynamics, (x.ravel(), jnp.array(0.0)), 0.0, 1.0).ys
        return z[0].reshape(x.shape), lam[0]

    def inverse(self, z):
        """(x, number of solver steps); the step count predicts the cost of the forward solves from x."""
        sol = self._solve(lambda t, y, args: self.field(y), z, 1.0, 0.0)
        return sol.ys[0], sol.stats["num_steps"]

    def quantities(self, x, init=None):
        """Map quantities at x. init = (S0, c0, lam0, gam0, ell0) are the derivatives of the start point with respect
        to the original coordinates (default: identity), which composes a map applied before the flow."""
        nd = x.size
        g = _flat(self.field, x.shape)

        def w(p):
            return jnp.append(g(p), jnp.trace(jax.jacfwd(g)(p)))

        def dynamics(t, state, args):
            p, S, c, lam, gam, ell = state
            # One folx pass of u -> w(p + S u) at u = 0 gives w(p), (Dw) S and sum_i D^2 w[S e_i, S e_i].
            r = forward_laplacian(lambda u: w(p + S @ u))(jnp.zeros(nd))
            wp, JwS, second = r.x, r.jacobian.dense_array.T, r.laplacian
            Jwc = jax.jvp(w, (p,), (c,))[1]
            return wp[:nd], JwS[:nd], Jwc[:nd] + second[:nd], wp[nd], JwS[nd], second[nd] + Jwc[nd]

        if init is None:
            init = (jnp.eye(nd), jnp.zeros(nd), jnp.array(0.0), jnp.zeros(nd), jnp.array(0.0))
        ys = self._solve(dynamics, (x.ravel(),) + init, 0.0, 1.0).ys
        return tuple(a[0] for a in ys)


class WithPairMap(eqx.Module):
    """The full map f(Gamma(x)); f=None gives the pair map alone."""

    f: eqx.Module | None
    log_params: jax.Array
    lam: float = eqx.field(static=True, default=1.0)

    def params(self):
        a, L = jnp.exp(self.log_params)
        return a, L

    def _kappa(self, x):
        return kato_kappa(self.lam, x.shape[1])

    def pair_map(self, x):
        return pair_map(x, self._kappa(x), *self.params())

    def pair_map_log_det(self, x):
        return log_det_pair_map(x, self._kappa(x), *self.params())

    def map(self, x):
        y = self.pair_map(x)
        return y if self.f is None else self.f.map(y)

    def map_logdet(self, x):
        y = self.pair_map(x)
        z, lam = (y, 0.0) if self.f is None else self.f.map_logdet(y)
        return z, lam + self.pair_map_log_det(x)

    def inverse(self, z):
        y, n_steps = (z, 0) if self.f is None else self.f.inverse(z)
        return pair_map_inverse(y, self._kappa(y), *self.params()), n_steps

    def quantities(self, x):
        shape = x.shape
        m = _flat(self.pair_map, shape)
        mu = lambda q: self.pair_map_log_det(q.reshape(shape))
        p = x.ravel()
        init = (jax.jacfwd(m)(p), jnp.einsum("kii->k", jax.hessian(m)(p)), mu(p), jax.grad(mu)(p),
                jnp.trace(jax.hessian(mu)(p)))
        return self.f.quantities(m(p).reshape(shape), init)


def is_cnf(flow):
    return isinstance(flow, CNF) or (isinstance(flow, WithPairMap) and isinstance(flow.f, CNF))


def split_pair_map(flow):
    """(f, Gamma), with Gamma the identity for a flow without the pair map (for det J_f diagnostics)."""
    if isinstance(flow, WithPairMap):
        return flow.f, flow.pair_map
    return flow, lambda x: x
