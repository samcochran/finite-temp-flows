"""Joint Metropolis chain on p(K) |Psi_K(x)|^2.

Each walker carries a state K and a configuration. Per iteration: one proposal K' ~ p, accepted with
|Psi_K'|^2 / |Psi_K|^2 (the states are normalized), then mc_steps all-particle Gaussian moves whose width adapts
toward a target acceptance. For a CNF the chain runs on the fixed base p(K) |Phi_K(z)|^2, so it is stationary
during training, and x = f^-1(z) is computed exactly each iteration.
"""

import jax
import jax.numpy as jnp

from .energy import log_psi
from .flows import is_cnf


def mcmc(logp, x, key, steps, sigma, lp0=None):
    """Metropolis with Gaussian moves of all particles; returns (walkers, mean acceptance). lp0: logp(x) if known."""
    def step(carry, k):
        x, lp, acc = carry
        k_move, k_accept = jax.random.split(k)
        x_new = x + sigma * jax.random.normal(k_move, x.shape)
        lp_new = logp(x_new)
        accept = jax.random.uniform(k_accept, lp.shape) < jnp.exp(lp_new - lp)
        return (jnp.where(accept[:, None, None], x_new, x), jnp.where(accept, lp_new, lp), acc + accept.mean()), None

    (x, _, acc), _ = jax.lax.scan(step, (x, logp(x) if lp0 is None else lp0, 0.0), jax.random.split(key, steps))
    return x, acc / steps


class Chain:
    """walkers = (configurations [B, N, D], state indices [B], proposal width); base coordinates for a CNF."""

    def __init__(self, system, flow0, mc_steps=30, target_acceptance=0.5, adapt=0.5):
        self.system, self.cnf = system, is_cnf(flow0)
        self.states = jnp.asarray(system.states())
        self.mc_steps, self.target, self.adapt = mc_steps, target_acceptance, adapt

    def log_prob(self, flow):
        if self.cnf:
            f = lambda K, x: jnp.real(self.system.log_phi(K, x))
        else:
            f = lambda K, x: jnp.real(log_psi(self.system, flow, K, x))
        return lambda Ks, xs: 2 * jax.vmap(f)(Ks, xs)

    def _propose_states(self, logp, x, idx, logits, k_state, k_accept):
        """One Metropolis update of the states K at fixed x: (new indices, accepted, log p of the new states)."""
        proposal = jax.random.categorical(k_state, logits, shape=(x.shape[0],))
        lp_prop, lp_cur = logp(self.states[proposal], x), logp(self.states[idx], x)
        take = jnp.log(jax.random.uniform(k_accept, (x.shape[0],))) < lp_prop - lp_cur
        return jnp.where(take, proposal, idx), take & (proposal != idx), jnp.where(take, lp_prop, lp_cur)

    def step(self, flow, walkers, logits, key):
        """Advance the walkers. Returns (walkers, x at which to evaluate, state indices, acceptance, K acceptance,
        largest number of ODE steps in the batch (CNF; 0 otherwise))."""
        x, idx, sigma = walkers
        k_state, k_move, k_accept = jax.random.split(key, 3)
        logp = self.log_prob(flow)
        idx, changed, lp = self._propose_states(logp, x, idx, logits, k_state, k_accept)
        k_acc = jnp.mean(changed)
        x, acc = mcmc(lambda q: logp(self.states[idx], q), x, k_move, self.mc_steps, sigma, lp)
        sigma = sigma * jnp.exp(self.adapt * (acc - self.target))
        if not self.cnf:
            return (x, idx, sigma), x, idx, acc, k_acc, 0
        x_eval, n_steps = jax.vmap(flow.inverse)(x)
        order = jnp.argsort(n_steps)          # similar solver cost within each vmapped chunk
        return (x[order], idx[order], sigma), x_eval[order], idx[order], acc, k_acc, n_steps.max()

    def burn_in(self, flow, walkers, logits, key, rounds=20, steps=25):
        """Equilibrate the walkers and tune the proposal width before training."""
        logp = jax.jit(self.log_prob(flow))
        run = jax.jit(lambda Ks, xs, k, sg: mcmc(lambda q: logp(Ks, q), xs, k, steps, sg))
        x, idx, sigma = walkers
        for _ in range(rounds):
            key, k_state, k_accept, k_move = jax.random.split(key, 4)
            idx = self._propose_states(logp, x, idx, logits, k_state, k_accept)[0]
            x, acc = run(self.states[idx], x, k_move, sigma)
            sigma = sigma * float(jnp.exp(self.adapt * (acc - self.target)))
        return x, idx, sigma
