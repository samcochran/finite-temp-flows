"""Measuring a trained model: det J_f, the fold search, and evaluation with frozen parameters.

Evaluation continues the training chain from the saved walkers, with unclipped local energies and errors by blocking
over consecutive batches. Writes results/<tag>/eval.json.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from .energy import local_energy
from .flows import is_cnf, split_pair_map
from .model import build, flatten
from .sampling import Chain
from .utils import RESULTS_DIR, load_json, save_json


def det_f(flow, x):
    """det J_f for the physical point x (evaluated at Gamma(x) with the pair map); for a CNF, exp of the
    integrated divergence."""
    f, gamma = split_pair_map(flow)
    if is_cnf(flow):
        return jnp.exp(f.map_logdet(gamma(x))[1])
    y = gamma(x).ravel()
    return jnp.linalg.det(jax.jacfwd(lambda q: f.map(q.reshape(x.shape)).ravel())(y))


class FoldSearch:
    """Smallest det J_f, by normalized gradient descent (steps in units of ell) from the walkers with the smallest
    det J_f and from contact starts: walkers with one random pair moved to a random separation below ell, where
    samples are rare. Electrons are kept within the largest distance from the trap center among the walkers."""

    def __init__(self, flow_of, N, D, ell, n_lowest=64, iters=300, step=0.1):
        self.N, self.D, self.ell, self.n_lowest = N, D, ell, n_lowest
        self.pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        det_at = lambda vec, x: det_f(flow_of(vec), x.reshape(N, D))
        self._dets = jax.jit(lambda vec, xs: jax.lax.map(lambda x: det_at(vec, x), xs, batch_size=4096))

        def confine(x, radius):
            q = x.reshape(N, D)
            norm = jnp.linalg.norm(q, axis=-1, keepdims=True)
            return (q * jnp.minimum(1.0, radius / (norm + 1e-300))).ravel()

        @jax.jit
        def refine(vec, x0, radius):
            value_and_grad = jax.value_and_grad(lambda x: det_at(vec, x))

            def body(i, carry):
                x, best_x, best = carry
                det, d = value_and_grad(x)
                best_x, best = jnp.where(det < best, x, best_x), jnp.where(det < best, det, best)
                x = confine(x - step * ell * 0.99 ** i * d / (jnp.linalg.norm(d) + 1e-300), radius)
                return x, best_x, best

            def descend(x):
                x = confine(x, radius)
                x, best_x, best = jax.lax.fori_loop(0, iters, body, (x, x, jnp.inf))
                det = det_at(vec, x)
                return jnp.where(det < best, x, best_x), jnp.where(det < best, det, best)

            return jax.lax.map(descend, x0, batch_size=64)

        self._refine = refine

    def _contact_starts(self, walkers, seed):
        rng = np.random.default_rng(seed)
        x, k = walkers.copy(), np.arange(len(walkers))
        i, j = np.asarray(self.pairs)[rng.integers(len(self.pairs), size=len(x))].T
        u = rng.normal(size=(len(x), self.D))
        u *= self.ell * rng.uniform(size=(len(x), 1)) / np.linalg.norm(u, axis=-1, keepdims=True)
        c = 0.5 * (x[k, i] + x[k, j])
        x[k, i], x[k, j] = c + 0.5 * u, c - 0.5 * u
        return jnp.asarray(x.reshape(len(x), -1))

    def _lowest(self, vec, pts):
        det = self._dets(vec, pts)
        return pts[jnp.argsort(det)[: self.n_lowest]], det

    def __call__(self, vec, walkers, seed=0):
        walkers = np.asarray(walkers).reshape(-1, self.N, self.D)
        pts = jnp.asarray(walkers.reshape(len(walkers), -1))
        radius = float(np.linalg.norm(walkers, axis=-1).max())
        low, det = self._lowest(vec, pts)
        x_low, d_low = self._refine(vec, low, radius)
        x_contact, d_contact = self._refine(vec, self._lowest(vec, self._contact_starts(walkers, seed))[0], radius)
        xs, ds = jnp.concatenate([x_low, x_contact]), jnp.concatenate([d_low, d_contact])
        k = int(jnp.argmin(ds))
        x_min = np.asarray(xs[k]).reshape(self.N, self.D)
        return dict(min_det=float(min(ds[k], det.min())), min_det_walkers=float(det.min()),
                    x_min=x_min.ravel().tolist())


def blocked(values, blocks):
    """Mean and its standard error from contiguous block means."""
    x = np.asarray(values, float)
    means = x[: len(x) // blocks * blocks].reshape(blocks, -1).mean(1)
    return dict(mean=float(x.mean()), err=float(means.std(ddof=1) / np.sqrt(blocks)))


def evaluate(tag, batches=100, burn=100, blocks=20, chunk=512, n_low=64, seed=None):
    """Evaluate run `tag` with frozen parameters: `burn` batches, then `batches` measured batches, with errors from
    `blocks` contiguous blocks. Writes eval.json, samples.npz (F_loc and det J_f at every sample, and the `n_low`
    samples with the smallest det J_f) and positions.npz (positions and states of every sample, in the same order).
    The reference evaluation uses a fixed seed; another `seed` draws new samples and writes eval_seed<seed>.json,
    samples_seed<seed>.npz and positions_seed<seed>.npz instead."""
    out = RESULTS_DIR / tag
    record, z = load_json(out / "train.json"), np.load(out / "state.npz")
    system, T, flow0 = build(record["config"])
    chain = Chain(system, flow0, mc_steps=record["config"]["mc_steps"])
    states = jnp.asarray(system.states())
    vec, flow_of = jnp.asarray(z["vec"]), flatten(flow0)[1]
    logits = jnp.asarray(z["logits"])
    cnf = is_cnf(flow0)

    @jax.jit
    def batch(vec, logits, walkers, key):
        flow = flow_of(vec)
        walkers, x, idx, acc, k_acc, _ = chain.step(flow, walkers, logits, key)
        E, log_det = jax.lax.map(lambda a: local_energy(system, flow, states[a[0]], a[1]), (idx, x), batch_size=chunk)
        det = jnp.exp(log_det) if cnf else jax.lax.map(lambda xi: det_f(flow, xi), x, batch_size=chunk)
        return walkers, T * jax.nn.log_softmax(logits)[idx] + E, E, det, acc, k_acc, x, idx

    walkers = (jnp.asarray(z["x"]), jnp.asarray(z["idx"]), float(z["sigma"]))
    key = jax.random.PRNGKey(5000 + record["config"]["seed"] if seed is None else seed)
    suffix = "" if seed is None else f"_seed{seed}"
    t0 = time.time()
    per_batch = {k: [] for k in ("F", "E", "E_var", "F_var", "acc", "k_acc")}
    dets, F_locs, low_x, low_det, xs, Ks = [], [], [], [], [], []
    for i in tqdm(range(burn + batches), desc="      evaluating", leave=False, mininterval=2,
                  bar_format="{desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"):
        key, k = jax.random.split(key)
        walkers, F, E, det, acc, k_acc, x, idx = batch(vec, logits, walkers, k)
        if i < burn:
            continue
        for name, v in (("F", F.mean()), ("E", E.mean()), ("E_var", E.var()), ("F_var", F.var()),
                        ("acc", acc), ("k_acc", k_acc)):
            per_batch[name].append(float(v))
        dets.append(np.asarray(det))
        F_locs.append(np.asarray(F))
        xs.append(np.asarray(x, np.float32))
        Ks.append(np.asarray(idx, np.int32))
        low = np.argsort(dets[-1])[:n_low]
        low_x.append(np.asarray(x)[low])
        low_det.append(dets[-1][low])
    dets, low_x, low_det = np.concatenate(dets), np.concatenate(low_x), np.concatenate(low_det)
    low = np.argsort(low_det)[:n_low]
    np.savez(out / f"positions{suffix}.npz", x=np.concatenate(xs), K=np.concatenate(Ks))
    np.savez(out / f"samples{suffix}.npz", F_loc=np.concatenate(F_locs), det=dets, x_low=low_x[low], det_low=low_det[low])
    result = {name: blocked(v, blocks) for name, v in per_batch.items()}
    result.update(samples=int(dets.size), F_exact=record["F_exact"],
                  F_minus_exact=result["F"]["mean"] - record["F_exact"] if np.isfinite(record["F_exact"]) else None,
                  det_min=float(dets.min()),
                  folded_samples=int(np.sum(dets < 0)), seconds=time.time() - t0)
    save_json(out / f"eval{suffix}.json", result)
    F = (f"F-F_exact {result['F_minus_exact']:+.5f}" if result["F_minus_exact"] is not None
         else f"F {result['F']['mean']:.5f}")
    print(f"      evaluated: {F} +- {result['F']['err']:.5f}  Var(F_loc) {result['F_var']['mean']:.1e}  "
          f"min det J {result['det_min']:+.4f}  folded samples {result['folded_samples']}  "
          f"[{time.strftime('%M:%S', time.gmtime(result['seconds']))}]", flush=True)
    return result
