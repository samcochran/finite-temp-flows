"""Stochastic reconfiguration and learning-rate schedules.

lr_factor(it) multiplies the base learning rates.

PlateauSchedule
    Warmup (`warmup` updates, a test every `warmup_test`): g1 is the previous step's slope on the next (fresh) batch
    and m = g1 / lr its slope per unit rate, constant while steps are linear. The rate halves when g1 is not resolved
    negative or the step-norm cap binds on more than 10% of the window, doubles when m at the current rate is resolved
    >= 3/4 of m over all lower rates, and holds otherwise.
    Main phase: windows of `window` updates. A window improves when its mean objective or variance drops below the
    reference by more than z combined standard errors. After `patience` windows without improvement the rate halves;
    after `halvings` halvings it anneals to 0 over one window and training stops. The cap starts the anneal at
    cap - window at the latest.

WarmupSchedule
    The same warmup, then the rate it chose for a fixed number of updates in total.

The stochastic reconfiguration solve and its smooth eigenvalue cutoff are adapted from vmc/optimization/sr.py in
https://github.com/sygaldry-tech/cnf-paper (MIT, see licenses/cnf-paper-LICENSE).
"""

import math

import jax.numpy as jnp
import numpy as np


def clip(v, width=5.0):
    """Clip to the mean +- width mean absolute deviations."""
    m = jnp.mean(v)
    mad = jnp.mean(jnp.abs(v - m))
    return jnp.clip(v, m - width * mad, m + width * mad)


def _soft_inverse(w, rcond):
    """1 / w, smoothly suppressed below rcond * max|w|."""
    cut = rcond * jnp.max(jnp.abs(w))
    return jnp.where(jnp.abs(w) > 0, 1.0 / (w * (1 + (cut / (jnp.abs(w) + 1e-300)) ** 6)), 0.0)


def sr(O, eps, rcond=1e-4):
    """O^T (O O^T)^+ eps = (O^T O)^+ O^T eps with a soft spectral cutoff, solved in the smaller space."""
    B, P = O.shape
    if B < P:
        w, U = jnp.linalg.eigh(O @ O.T)
        return O.T @ (U @ (_soft_inverse(w, rcond) * (U.T @ eps)))
    w, U = jnp.linalg.eigh(O.T @ O)
    return U @ (_soft_inverse(w, rcond) * (U.T @ (O.T @ eps)))


CAP_SHARE = 0.1        # warmup halves the rate when the step-norm cap binds on more than this share of steps


def _se(x):
    """Standard error of the mean from successive differences (robust to slow drifts); undefined for one value."""
    x = np.asarray(x, float)
    if x.size < 2:
        return float("inf")
    return float(np.sqrt(0.5 * np.mean(np.diff(x) ** 2)) / np.sqrt(x.size))


class PlateauSchedule:
    kind = "plateau"

    def __init__(self, cap, window=100, warmup=200, warmup_test=10, z=1.0, patience=2, halvings=4):
        self.cap, self.window, self.warmup, self.warmup_test = cap, window, warmup, warmup_test
        self.z, self.patience, self.halvings = z, patience, halvings
        self.level, self.changes = 0, []
        self.ref, self.misses, self.halved = {}, 0, 0
        self.anneal_from, self.trigger = None, None
        self.m_pool, self.tests = {}, []

    def is_test(self, t):
        if t <= self.warmup:
            return t > 0 and t % self.warmup_test == 0
        return (t - self.warmup) % self.window == 0

    def test_length(self, t):
        return self.warmup_test if t <= self.warmup else self.window

    def end_window(self, t, g1, capped, objective, variance):
        """After a test window ending at update t: per-update slopes g1, step-cap flags, batch F and Var(F_loc)."""
        if self.anneal_from is not None:
            return
        share = float(np.mean(capped))
        if t <= self.warmup:
            decision = self._warmup_decision(t, np.asarray(g1, float), share)
        else:
            decision = self._plateau_decision(t, objective, variance, share)
        if decision:
            self.changes.append((t, decision))
            self.level += decision

    def _warmup_decision(self, t, g1, share):
        factor = self.lr_factor(t - 1)
        pool = self.m_pool.setdefault(str(self.level), [])
        for u, g in zip(range(t - len(g1) + 1, t + 1), g1):      # update u's g1 measures step u - 1
            if u >= 2 and self.lr_factor(u - 2) == factor:
                pool.append(float(g / factor))
        m = np.asarray(pool)
        lower = np.asarray([v for k, p in self.m_pool.items() if int(k) < self.level for v in p])
        resolved_descent = g1.mean() < -self.z * _se(g1)
        decision = 0
        if share > CAP_SHARE or not resolved_descent:
            decision = -1
        elif lower.size == 0:
            decision = +1
        elif m.size >= 2 and m.mean() - 0.75 * lower.mean() < -self.z * math.hypot(_se(m), 0.75 * _se(lower)):
            decision = +1
        self.tests.append(dict(t=t, phase="warmup", g1=float(g1.mean()), share=share, pooled=int(m.size),
                               decision=decision))
        return decision

    def _plateau_decision(self, t, objective, variance, share):
        if t >= self.cap - self.window:
            self.anneal_from, self.trigger = t, "cap"
            return 0
        improved, first = False, not self.ref
        stats = {}
        for name, x in (("objective", objective), ("variance", variance)):
            m, se = float(np.mean(x)), _se(x)
            stats[name] = m
            if name not in self.ref or m < self.ref[name][0] - self.z * math.hypot(se, self.ref[name][1]):
                improved = improved or name in self.ref
                self.ref[name] = (m, se)
        self.misses = 0 if (improved or first) else self.misses + 1
        decision = 0
        if self.misses >= self.patience:
            self.misses = 0
            if self.halved >= self.halvings:
                self.anneal_from, self.trigger = t, "plateau"
            else:
                decision, self.halved = -1, self.halved + 1
        self.tests.append(dict(t=t, phase="window", share=share, decision=decision, **stats))
        return decision

    def lr_factor(self, it):
        """Factor for update it (0-based)."""
        f = 2.0 ** sum(d for t, d in self.changes if it >= t)
        if self.anneal_from is not None:
            f *= min(1.0, max(0.0, (self.window - (it - self.anneal_from)) / self.window))
        return f

    def done(self, t):
        return self.anneal_from is not None and t >= self.anneal_from + self.window

    def phase(self, t):
        return "warmup" if t <= self.warmup else f"halved {self.halved}"

    def state(self):
        return {"kind": self.kind, **vars(self)}

    @classmethod
    def from_state(cls, st):
        sch = cls(st["cap"])
        for k, v in st.items():
            if k != "kind":
                setattr(sch, k, v)
        sch.changes = [tuple(c) for c in sch.changes]
        sch.ref = {k: tuple(v) for k, v in sch.ref.items()}
        return sch


class WarmupSchedule(PlateauSchedule):
    kind = "warmup"

    def is_test(self, t):
        return t <= self.warmup and super().is_test(t)

    def done(self, t):
        return False

    def phase(self, t):
        return "warmup" if t <= self.warmup else "fixed"


SCHEDULES = {cls.kind: cls for cls in (PlateauSchedule, WarmupSchedule)}


def schedule_from_state(st):
    return SCHEDULES[st["kind"]].from_state(st)
