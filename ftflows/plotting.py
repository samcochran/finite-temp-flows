"""Convergence plots for a training run, redrawn at every checkpoint."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#2b2b2b", "#8a8a85"
# Paper figures are drawn at their printed width (both columns of REVTeX), so these font sizes are the printed sizes.
FULL_WIDTH = 7.06
STYLE = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}


def running_mean(y, n):
    """Mean over the last n values (NaN for the first n - 1)."""
    y = np.asarray(y, float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = np.full_like(y, np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def _mark_schedule(ax, schedule):
    """Vertical lines: end of warmup (dotted), halvings (dashed), start of the anneal (dash-dot)."""
    ax.axvline(schedule["warmup"], color=MUTED, lw=0.7, ls=":")
    for t, d in schedule["changes"]:
        if t > schedule["warmup"] and d < 0:
            ax.axvline(t, color=MUTED, lw=0.7, ls="--")
    if schedule["anneal_from"] is not None:
        ax.axvline(schedule["anneal_from"], color=MUTED, lw=0.7, ls="-.")


def plot_run(record, out_dir):
    """convergence.png in out_dir: F, variance, learning rate and min det J_f during training."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        _plot(record, out_dir)


def _plot(record, out_dir):
    h, checks, schedule = record["history"], record["checks"], record["schedule"]
    it = np.array([r["it"] for r in h])
    get = lambda k: np.array([r[k] for r in h], float)
    window = schedule.get("window", 100)
    title = f"{record['config']['tag']} ({'done' if record['final'] else 'update ' + str(record['it'])})"

    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), constrained_layout=True)
    exact = np.isfinite(record["F_exact"])
    F = get("F") - (record["F_exact"] if exact else 0.0)
    a = ax[0, 0]
    a.plot(it, F, color=MUTED, lw=0.4, alpha=0.5, label="per batch")
    a.plot(it, running_mean(F, window), color=BLUE, lw=1.5, label=f"mean over {window}")
    if len(F) > 20:
        lo, hi = np.nanpercentile(F[len(F) // 10:], [1, 99])
        a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    a.set(xlabel="update", ylabel="F - F_exact" if exact else "F", title="free energy")
    a.legend(loc="upper right")
    a = ax[0, 1]
    a.plot(it, get("F_var"), color=MUTED, lw=0.4, alpha=0.5)
    a.plot(it, running_mean(get("F_var"), window), color=ORANGE, lw=1.5)
    a.set(xlabel="update", ylabel="Var(F_loc)", yscale="log", title="variance")
    a = ax[1, 0]
    a.plot(it, get("lr"), color=GREEN, lw=1.5)
    a.set(xlabel="update", ylabel="learning rate", yscale="log", title="schedule")
    a = ax[1, 1]
    a.plot(it, get("det_min"), color=MUTED, lw=0.5, alpha=0.7, label="walkers")
    if checks and "min_det" in checks[0]:
        a.plot([c["it"] for c in checks], [c["min_det"] for c in checks], "o-", color=BLUE, lw=1.2, ms=3,
               label="fold search")
    a.axhline(0.0, color=INK, lw=0.7)
    a.set(xlabel="update", ylabel="min det J_f", title="distance to a fold")
    a.legend(loc="upper right")
    for a in ax.ravel():
        _mark_schedule(a, schedule)
    fig.suptitle(title, fontsize=8, color=INK)
    fig.savefig(out_dir / "convergence.png", dpi=160)
    plt.close(fig)
