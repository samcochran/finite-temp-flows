"""Permutation-equivariant vector field g(x), used as z = x + g(x) (residual map) or dz/dt = g(z) (CNF)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def _linear(key, d_in, d_out, std):
    lin = eqx.nn.Linear(d_in, d_out, key=key)
    weights = (std * jax.random.normal(key, (d_out, d_in)), jnp.zeros(d_out))
    return eqx.tree_at(lambda m: (m.weight, m.bias), lin, weights)


class FermiNetField(eqx.Module):
    """Adapted from the residual electron map of Xie, Zhang and Wang (SciPost Phys. 14, 154, 2023), src/flow.py in
    https://github.com/fermiflow/CoulombGas (Apache 2.0, see licenses/CoulombGas-LICENSE). Rewritten in Equinox and
    changed from the periodic box to the open trap (length unit ell = 1/sqrt(omega)):

      - pair inputs r_ij / ell and sqrt(a_B^2 + |r_ij|^2) / ell, and one-body inputs x_i / ell, plus spins s_i and
        s_i s_j; the square root replaces the distance so that g is smooth where electrons meet, and a_B is the
        effective Bohr radius, which is 1 in our units;
      - tanh instead of softplus, so that g is bounded on open space;
      - output scaled by ell.

    Layers: f_i = [h_i, mean_j h_j, mean_j h_ij]; h_i += tanh(W_l f_i); h_ij += tanh(U_l h_ij); g_i = ell W_out h_i.
    """

    one: list
    two: list
    out: eqx.nn.Linear
    ell: float = eqx.field(static=True)
    spins: tuple = eqx.field(static=True)

    def __init__(self, key, omega, spins, depth=2, width=16, init_std=0.01, D=2):
        keys = jax.random.split(key, 2 * depth)
        d_one, d_two = D + 1, D + 2
        self.one, self.two = [], []
        for l in range(depth):
            self.one.append(_linear(keys[l], 2 * d_one + d_two, width, init_std))
            d_one = width
            if l < depth - 1:
                self.two.append(_linear(keys[depth + l], d_two, width, init_std))
                d_two = width
        self.out = _linear(keys[-1], width, D, init_std)
        self.ell = float(1 / np.sqrt(omega))
        self.spins = tuple(spins)

    def __call__(self, x):
        u = x / self.ell
        r = u[:, None, :] - u[None, :, :]
        r_smooth = jnp.sqrt(1 / self.ell ** 2 + jnp.sum(r ** 2, -1, keepdims=True))     # a_B = 1, r in units of ell
        s = jnp.asarray(self.spins, float)[:, None]
        h_one = jnp.concatenate([u, s], -1)
        h_two = jnp.concatenate([r, r_smooth, jnp.broadcast_to((s * s.T)[..., None], r_smooth.shape)], -1)
        for l, W in enumerate(self.one):
            f = jnp.concatenate([h_one, jnp.broadcast_to(h_one.mean(0), h_one.shape), h_two.mean(1)], -1)
            new = jnp.tanh(jax.vmap(W)(f))
            h_one = new if l == 0 else h_one + new
            if l < len(self.two):
                new = jnp.tanh(jax.vmap(jax.vmap(self.two[l]))(h_two))
                h_two = new if l == 0 else h_two + new
        return self.ell * jax.vmap(self.out)(h_one)
