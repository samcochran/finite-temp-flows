"""A fold in the 1D harmonic oscillator (omega = 1, T = 1): Figure 1.

The residual map f_a(x) = x - a x exp(-x^2 / 2) is the identity at a = 0 and folds at a = 1, where f'(0) = 1 - a
changes sign. The transformed states are Psi_n = phi_n(f_a) |f_a'|^(1/2), n < NB. For each a, we compute the overlaps
|<Psi_0|Psi_2>| and |<Psi_1|Psi_3>| by quadrature, and F_hat = -T log sum_n exp(-E_n / T) with E_n from B exact
samples of each |Psi_n|^2.

    uv run python ftflows/experiments/ho_toy.py
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ftflows.plotting import BLUE, FULL_WIDTH, GREEN, INK, MUTED, ORANGE, STYLE
from ftflows.utils import RESULTS_DIR, run_dir, save_json

NB, T, B, N_BATCHES = 10, 1.0, 1024, 20
ALPHAS = np.round(np.arange(0.0, 2.51, 0.05), 3)


def hermite(n_max, z):
    p = [jnp.pi ** -0.25 * jnp.exp(-z ** 2 / 2), jnp.sqrt(2.0) * z * jnp.pi ** -0.25 * jnp.exp(-z ** 2 / 2)]
    for k in range(2, n_max):
        p.append(jnp.sqrt(2.0 / k) * z * p[-1] - jnp.sqrt((k - 1.0) / k) * p[-2])
    return jnp.stack(p[:n_max])


def f(a, x):
    return x - a * x * jnp.exp(-x ** 2 / 2)


def df(a, x):
    return 1 - a * (1 - x ** 2) * jnp.exp(-x ** 2 / 2)


def psi(a, x):
    """[NB] signed transformed states at x."""
    return hermite(NB, f(a, x)) * jnp.sqrt(jnp.abs(df(a, x)))


def local_energy(a, n, x):
    log_abs = lambda q: jnp.log(jnp.abs(psi(a, q)[n]))
    g = jax.grad(log_abs)
    return -0.5 * (jax.grad(g)(x) + g(x) ** 2) + 0.5 * x ** 2


local_energies = jax.jit(jax.vmap(local_energy, (None, None, 0)), static_argnums=1)
psi_on_grid = jax.jit(jax.vmap(psi, (None, 0), 1))


def free_energy(E):
    m = E.min()
    return float(m - T * np.log(np.sum(np.exp(-(E - m) / T))))


def overlaps(a, n_points=400001):
    """Normalized Gram matrix of the transformed states on a uniform grid, offset so that no point sits at x = 0."""
    x = np.linspace(-12, 12, n_points) + 1e-3 / np.sqrt(2)
    P = np.asarray(psi_on_grid(a, jnp.asarray(x)))
    norm = np.sum(P ** 2, 1)
    return P @ P.T / np.sqrt(np.outer(norm, norm))


def monte_carlo(a, rng):
    """F_hat - F_exact from N_BATCHES independent estimates with B exact samples per state (inverse CDF)."""
    x = np.linspace(-12, 12, 400001)
    cdf = np.cumsum(np.asarray(psi_on_grid(a, jnp.asarray(x))) ** 2, 1)
    F = []
    for _ in range(N_BATCHES):
        samples = [x[np.searchsorted(cdf[n], rng.random(B) * cdf[n, -1])] for n in range(NB)]
        E = [np.mean(np.asarray(local_energies(a, n, jnp.asarray(xs)))) for n, xs in enumerate(samples)]
        F.append(free_energy(np.array(E)))
    return np.array(F)


def main():
    F_exact = -T * np.log(np.sum(np.exp(-(np.arange(4000) + 0.5) / T)))
    rng = np.random.default_rng(0)
    rows = []
    for a in ALPHAS:
        G = overlaps(a)
        F_mc = monte_carlo(a, rng) - F_exact
        row = dict(alpha=float(a), overlap_02=float(abs(G[0, 2])), overlap_13=float(abs(G[1, 3])),
                   F_mc_median=float(np.median(F_mc)), F_mc_q25=float(np.percentile(F_mc, 25)),
                   F_mc_q75=float(np.percentile(F_mc, 75)))
        rows.append(row)
        print(f"a {a:4.2f}  |<0|2>| {row['overlap_02']:.3f}  |<1|3>| {row['overlap_13']:.3f}  "
              f"F_hat - F_exact {row['F_mc_median']:+.4f}", flush=True)
    save_json(run_dir("ho_toy") / "ho_toy.json", dict(T=T, NB=NB, B=B, F_exact=F_exact, rows=rows))
    plot(rows)


def plot(rows):
    a = np.array([r["alpha"] for r in rows])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.2), constrained_layout=True)
        x = np.linspace(-3, 3, 600)
        for alpha, color in ((0.0, MUTED), (1.0, BLUE), (2.0, ORANGE)):
            ax[0].plot(x, np.asarray(f(alpha, x)), color=color, lw=1.5, label=rf"$\alpha={alpha:g}$")
        ax[0].set(xlabel="$x$", ylabel=r"$f_\alpha(x)$", title="(a) residual map", xlim=(-3, 3), xticks=range(-3, 4))
        ax[0].legend(loc="upper left")

        ax[1].plot(a, [r["overlap_02"] for r in rows], color=BLUE, lw=1.5, label=r"$|\langle\Psi_0|\Psi_2\rangle|$")
        ax[1].plot(a, [r["overlap_13"] for r in rows], color=ORANGE, lw=1.5, label=r"$|\langle\Psi_1|\Psi_3\rangle|$")
        ax[1].axvline(1.0, ymax=0.7, color=MUTED, lw=0.8, ls="--")      # ends below the legend
        ax[1].set(xlabel=r"$\alpha$", ylabel="overlap", title="(b) loss of orthogonality", xlim=(0, a.max()))
        ax[1].legend(loc="upper left")

        ax[2].axvspan(1.0, a.max(), color=MUTED, alpha=0.12, lw=0)
        ax[2].text(1.05, 0.06, "exact value $+\\infty$\n(fold)", transform=ax[2].get_xaxis_transform(), color=INK,
                   fontsize=8, va="bottom")
        ax[2].fill_between(a, [r["F_mc_q25"] for r in rows], [r["F_mc_q75"] for r in rows], color=GREEN, alpha=0.25,
                           lw=0)
        ax[2].plot(a, [r["F_mc_median"] for r in rows], color=GREEN, lw=1.5)
        ax[2].axhline(0.0, color=MUTED, lw=0.8)
        ax[2].set(xlabel=r"$\alpha$", ylabel=r"$\hat F_{\rm MC} - F_{\rm exact}$", title="(c) reported free energy",
                  xlim=(0, a.max()))
        out = RESULTS_DIR / "figures"
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "ho_toy.pdf")
        fig.savefig(out / "ho_toy.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
