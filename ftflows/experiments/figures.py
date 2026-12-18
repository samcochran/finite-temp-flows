"""Figures and tables of the paper, from the finished runs in results/.

    uv run python ftflows/experiments/figures.py

Writes results/figures/: ho_toy (Figure 1), contact (Figure 2), folds_n2 (Figure 3) and folds_n4 (Figure 4), each as
.pdf and .png, and tables.md with the values in Tables I and II and those quoted in the text.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ftflows.evaluation import FoldSearch, det_f, evaluate
from ftflows.experiments import ho_toy
from ftflows.experiments.configs import four_particles, two_particles
from ftflows.experiments.configs.shared import with_tag
from ftflows.flows import is_cnf
from ftflows.model import build, flatten
from ftflows.plotting import BLUE, FULL_WIDTH, GREEN, INK, MUTED, STYLE
from ftflows.utils import RESULTS_DIR, load_json, save_json

OUT = RESULTS_DIR / "figures"
N2_COUPLINGS = (6, 10)
N4_COUPLINGS = (2, 6, 10)


def models(coupling):
    """N = 2 plateau runs (Table I, Figs. 2 and 3): (label, config, color)."""
    return [("residual", two_particles.get_config("residual", pair_map=False, coupling=coupling), INK),
            ("residual + pair map", two_particles.get_config("residual", pair_map=True, coupling=coupling), BLUE),
            ("CNF + pair map", two_particles.get_config("cnf", pair_map=True, coupling=coupling), GREEN)]


# N = 4 runs (Table II, Fig. 4): (label, config, color), with a marker per coupling
COUPLING_COLORS = {2: "#9cc3ee", 6: "#2a78d6", 10: "#0d3a75"}
N4 = [(rf"$\lambda_{{\rm eff}}={c}$", four_particles.get_config(coupling=c), COUPLING_COLORS[c]) for c in N4_COUPLINGS]
N4_MARKER = {N4[0][0]: dict(marker="^", ms=3.5), N4[1][0]: dict(marker="s", ms=3), N4[2][0]: dict(marker="o", ms=3)}


def load(config):
    """{record, eval, dir} for a finished run."""
    d = RESULTS_DIR / config["tag"]
    if not (d / "eval.json").exists():
        raise FileNotFoundError(f"{config['tag']} has not been run (see the README)")
    return dict(record=load_json(d / "train.json"), eval=load_json(d / "eval.json"), dir=d)


def per_sample(run, name):
    """samples.npz or positions.npz of a run, evaluating it again first if the file is missing (it is not stored in
    the repository; the evaluation is deterministic)."""
    path = run["dir"] / f"{name}.npz"
    if not path.exists():
        evaluate(run["record"]["config"]["tag"])
    return np.load(path)


def history(run, key):
    h = run["record"]["history"]
    return np.array([r["it"] for r in h]), np.array([r[key] for r in h], float)


def tex(label):
    return label.replace("pair map", r"$\Gamma$")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=600)             # dpi applies to rasterized scatter points only
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


# ------------------------------------------------------------------ Figures 3 and 4: folds

# The two pair-map runs coincide, so they are drawn as a square under an open diamond
MARKER_STYLE = {"residual + pair map": dict(marker="s", ms=4.5),
                "CNF + pair map": dict(marker="D", ms=3.5, mfc="none")}


def marker_style(label):
    return {"marker": "o", "ms": 3, **MARKER_STYLE.get(label, {}), **N4_MARKER.get(label, {})}


def det_curve(ax, run, color, label):
    """Smallest det J_f over the walkers in each checkpoint interval (line) and, for maps without the pair map, from
    the fold search (markers)."""
    it, det = history(run, "det_min")
    every = run["record"]["config"]["check"]
    n = len(det) // every
    if n == 0:
        x, y = it, det
    else:
        x, y = it[every - 1:n * every:every], det[:n * every].reshape(n, every).min(1)
    ax.plot(x, y, color=color, label=tex(label), lw=1.2)
    if run["record"]["config"]["pair_map"]:
        return
    checks = [c for c in run["record"]["checks"] if "min_det" in c]
    if checks:
        ax.plot([c["it"] for c in checks], [c["min_det"] for c in checks], ls="none",
                marker=marker_style(label)["marker"], color=color, ms=2.5, mfc="none",
                mew=0.8)


TRAINING_LINTHRESH = 1e-3     # symlog: linear within +-1e-3 so small changes around zero are not magnified


def training_panel(ax, items, title):
    for label, cfg, color in items:
        det_curve(ax, load(cfg), color, label)
    ax.axhline(0.0, color=INK, lw=0.7)
    ax.set_yscale("symlog", linthresh=TRAINING_LINTHRESH)
    ax.set_xlim(left=0)
    ax.set(xlabel="update", ylabel=r"min det $J_f$", title=title)


DET_BINS = np.concatenate([-np.logspace(0, -4, 13), [0.0], np.logspace(-4, 0.5, 19)])   # 3 per decade


def binned_rms(det, dev, bins=DET_BINS):
    """Per non-empty det J bin: (median det J, RMS of dev, its standard error by the delta method from the standard
    error of the mean square (nan for a single sample), number of samples)."""
    k = np.digitize(det, bins)
    rows = []
    for i in range(1, len(bins)):
        m = k == i
        if m.any():
            sq = dev[m] ** 2
            rms = np.sqrt(sq.mean())
            err = sq.std(ddof=1) / np.sqrt(m.sum()) / (2 * rms) if m.sum() > 1 else np.nan
            rows.append((np.median(det[m]), rms, err, m.sum()))
    return np.array(rows).reshape(-1, 4)


def samples_panel(ax, items, title, left):
    """RMS of F_loc minus its mean, in units of omega = 1 / lambda_eff^2, in bins of det J_f over the evaluation
    samples, with folded and unfolded bins as separate lines."""
    for label, cfg, color in items:
        z = per_sample(load(cfg), "samples")
        rows = binned_rms(z["det"], (z["F_loc"] - z["F_loc"].mean()) * cfg["coupling"] ** 2)
        for side, name in ((rows[:, 0] < 0, None), (rows[:, 0] >= 0, tex(label))):
            if side.any():
                ax.errorbar(*rows[side, :3].T, color=color, capsize=0, label=name, lw=1.2, **marker_style(label))
    ax.axvline(0.0, color=INK, lw=0.7)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlim(left=left)                              # the leftmost tick sits on the y axis
    decades = 10.0 ** np.arange(-3, 1)
    neg = -decades[decades <= -left][::-1]
    ax.set_xticks(np.concatenate([neg, [0.0], decades]))
    def label(t):                                       # every decade is ticked; even powers of ten are labeled
        if t == 0:
            return "0"
        e = int(round(np.log10(abs(t))))
        return "" if e % 2 else (f"$-10^{{{e}}}$" if t < 0 else f"$10^{{{e}}}$")
    ax.set_xticklabels([label(t) for t in ax.get_xticks()])
    ax.set_yscale("log")
    ax.set(xlabel=r"det $J_f$",
           ylabel=r"RMS of $(F_{\rm loc} - \langle F_{\rm loc} \rangle)/\omega$", title=title)


def shared_legend(fig, items):
    """One legend for the figure: each entry is the run's line (or band) with its sample-panel marker on top."""
    handles = [(Line2D([], [], color=color, lw=1.2),
                Line2D([], [], color=color, ls="none", **marker_style(label))) for label, _, color in items]
    fig.legend(handles, [tex(label) for label, _, _ in items], loc="outside upper center", ncol=len(items))


def bottom_on_tick(axes):
    """Lower the shared y limit of `axes` to the decade at or below their lowest point, so that the smallest y tick
    sits on the x axis."""
    lo = min(a.dataLim.y0 for a in axes)
    a = axes[0]
    if a.get_yscale() == "log":
        a.set_ylim(bottom=10.0 ** np.floor(np.log10(lo)))
    elif lo < 0:
        a.set_ylim(bottom=-10.0 ** np.ceil(np.log10(-lo)))


def figure_folds_n4():
    """Figure 4: N = 4, residual map without the pair map, rate from the warmup, 2000 updates."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.5), layout="constrained")
        training_panel(ax[0], N4, "(a) training")
        samples_panel(ax[1], N4, "(b) evaluation samples", left=-1e-1)
        for a in ax:
            bottom_on_tick([a])
        shared_legend(fig, N4)
        save(fig, "folds_n4")


def figure_folds_n2():
    """Figure 3: N = 2, training at each coupling and the evaluation samples at lambda_eff = 10."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.4), layout="constrained")
        ax[1].sharey(ax[0])
        ax[1].tick_params(labelleft=False)
        tags = [r"$\lambda_{\rm eff}=" + str(c) + "$" for c in N2_COUPLINGS]
        for j, c in enumerate(N2_COUPLINGS):
            training_panel(ax[j], models(c), f"({'ab'[j]}) {tags[j]}: training")
        ax[1].set_ylabel("")
        samples_panel(ax[2], models(N2_COUPLINGS[-1]), f"(c) {tags[-1]}: samples", left=-1e-1)
        bottom_on_tick(list(ax[:2]))
        bottom_on_tick([ax[2]])
        shared_legend(fig, models(N2_COUPLINGS[0]))
        save(fig, "folds_n2")


# ------------------------------------------------------------------ Figure 2: det J_f against pair separation

def det_at_walkers(run, chunk=256):
    """(smallest pair separation / ell, det J_f) at the walkers saved at the end of training (for a CNF, mapped from
    base coordinates to x)."""
    config = run["record"]["config"]
    _, _, flow0 = build(config)
    flow = flatten(flow0)[1](jnp.asarray(np.load(run["dir"] / "state.npz")["vec"]))
    x = jnp.asarray(np.load(run["dir"] / "state.npz")["x"])
    if is_cnf(flow):
        x = jax.jit(lambda zs: jax.lax.map(lambda z: flow.inverse(z)[0], zs, batch_size=chunk))(x)
    det = np.asarray(jax.jit(lambda xs: jax.lax.map(lambda xi: det_f(flow, xi), xs, batch_size=chunk))(x))
    xn = np.asarray(x)
    N = xn.shape[1]
    r = np.min([np.linalg.norm(xn[:, i] - xn[:, j], axis=-1) for i in range(N) for j in range(i + 1, N)], axis=0)
    return r / config["coupling"], det


def det_along_separation(run, r_over_ell, angles=16):
    """N = 2: min over directions u of det J_f at x = (+r u / 2, -r u / 2), centre of mass at 0."""
    config = run["record"]["config"]
    _, _, flow0 = build(config)
    flow = flatten(flow0)[1](jnp.asarray(np.load(run["dir"] / "state.npz")["vec"]))
    phi = np.linspace(0, np.pi, angles, endpoint=False)
    u = np.stack([np.cos(phi), np.sin(phi)], -1)
    r = r_over_ell * config["coupling"]
    x = 0.5 * r[:, None, None, None] * np.stack([u, -u], 1)[None]                  # [r, angle, 2, D]
    det_fn = jax.jit(lambda xs: jax.lax.map(lambda xi: det_f(flow, xi), xs, batch_size=256))
    det = det_fn(jnp.asarray(x.reshape(-1, 2, 2)))
    return np.asarray(det).reshape(len(r), angles).min(1)


def figure_contact():
    """Figure 2: N = 2, det J_f at the final walkers (points) and along the pair separation (lines)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.5), sharey=True, constrained_layout=True)
        groups = [(ax[j], models(c), f"({'ab'[j]}) " + r"$N=2$, $\lambda_{\rm eff}=" + str(c) + "$")
                  for j, c in enumerate(N2_COUPLINGS)]
        for a, items, title in groups:
            inset = a.inset_axes([0.64, 0.17, 0.34, 0.28])
            inset.set_facecolor(fig.get_facecolor())
            for label, cfg, color in items:
                run = load(cfg)
                r, det = det_at_walkers(run)
                grid = np.linspace(1e-3, np.quantile(r, 0.995), 400)
                line = det_along_separation(run, grid)
                for b in (a, inset):
                    b.scatter(r, det, s=1.5, color=color, alpha=0.35, lw=0, rasterized=True, label=tex(label), zorder=1)
                    b.plot(grid, line, color=color, zorder=3, lw=1.2)
            for b in (a, inset):
                b.axhline(0.0, color=INK, lw=0.7)
            inset.set(xlim=(0, 1.25), ylim=(-0.01, 0.03), xticks=[0.0, 0.5, 1.0], yticks=[-0.01, 0.0, 0.01, 0.02, 0.03])
            inset.spines[["top", "right"]].set_visible(True)
            inset.tick_params(labelsize=8)
            a.set_xlim(left=0)
            a.set(xlabel=r"pair separation $r/\ell$", ylabel=r"det $J_f$", title=title)
            for h in a.legend(loc="upper left", markerscale=4).legend_handles:
                h.set_alpha(1.0)
        ax[1].set_ylabel("")
        save(fig, "contact")


# ------------------------------------------------------------------ tables

def final_search(run):
    """Fold search on the final model, from the final walkers and the evaluation samples with the smallest det J_f,
    keeping the deeper of this and the last training check. Cached in search.json."""
    path = run["dir"] / "search.json"
    if path.exists():
        return load_json(path)
    config = run["record"]["config"]
    _, _, flow0 = build(config)
    flow_of = flatten(flow0)[1]
    z = np.load(run["dir"] / "state.npz")
    vec, x = jnp.asarray(z["vec"]), jnp.asarray(z["x"])
    if is_cnf(flow0):
        flow = flow_of(vec)
        x = jax.jit(lambda zs: jax.lax.map(lambda q: flow.inverse(q)[0], zs, batch_size=256))(x)
    x = jnp.concatenate([x, jnp.asarray(per_sample(run, "samples")["x_low"])])
    result = FoldSearch(flow_of, config["N"], x.shape[-1], config["coupling"])(vec, x)
    checks = [c for c in run["record"]["checks"] if "min_det" in c]
    if checks and checks[-1]["it"] == run["record"]["it"] and checks[-1]["min_det"] < result["min_det"]:
        result = checks[-1]
    save_json(path, result)
    return result


def row(coupling, run):
    """F, its error, Var(F_loc) (energies in units of omega = 1 / lambda_eff^2), min det J_f over the samples
    and from the fold search, folded samples, updates and seconds per update."""
    e, scale = run["eval"], coupling ** 2
    err = f" +- {scale * e['F']['err']:.3f}"
    error = "" if e["F_minus_exact"] is None else f"{scale * e['F_minus_exact']:+.3f}{err}"
    return [f"{scale * e['F']['mean']:.3f}{err}", error, f"{scale ** 2 * e['F_var']['mean']:.3g}",
            f"{e['det_min']:+.2e}", f"{final_search(run)['min_det']:+.2e}", str(e["folded_samples"]),
            str(run["record"]["it"]), f"{np.mean(history(run, 't_step')[1]):.2f}"]


HEADER = ["F / omega", "(F - F_exact) / omega", "Var(F_loc) / omega^2", "min det J (samples)",
          "min det J (search)", "folded samples", "updates", "s / update"]


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def opposite_spin_separation(run, n_low=100):
    """N = 4: median over samples of the smallest opposite-spin separation / ell, for the n_low samples with the
    smallest det J_f and for all samples."""
    x, det = per_sample(run, "positions")["x"], per_sample(run, "samples")["det"]
    n_up = run["record"]["config"]["n_up"]
    r = np.min([np.linalg.norm(x[:, i] - x[:, j], axis=-1) for i in range(n_up) for j in range(n_up, x.shape[1])], 0)
    r = r / run["record"]["config"]["coupling"]
    return np.median(r[np.argsort(det)[:n_low]]), np.median(r)


def median_F(run, start, stop):
    it, F = history(run, "F")
    return np.median(F[(it > start) & (it <= stop)]) * run["record"]["config"]["coupling"] ** 2


def tables():
    rows_n2 = [[str(c), label.replace("pair map", "Gamma")] + row(c, load(cfg))
               for c in N2_COUPLINGS for label, cfg, _ in models(c)]
    rows_seeds = [[str(c), label.replace("pair map", "Gamma"), str(s)] + row(c, load(with_tag({**cfg, "seed": s})))
                  for c in N2_COUPLINGS for label, cfg, _ in models(c) if cfg["flow"] == "residual" for s in (1, 2)]
    cnf = load(two_particles.get_config("cnf", pair_map=False, coupling=6))
    rows_cnf = [["6", "CNF"] + row(6, cnf) + [str(int(history(cnf, "ode_steps")[1][-100:].max()))]]
    rows_n4 = []
    for c, (_, cfg, _) in zip(N4_COUPLINGS, N4):
        run = load(cfg)
        cells, (low, everywhere) = row(c, run), opposite_spin_separation(run)
        rows_n4.append([str(c), cells[0]] + cells[2:7] + [f"{median_F(run, 1500, 1750):.3f}",
                       f"{median_F(run, 1750, 2000):.3f}", f"{low:.2f}", f"{everywhere:.2f}"])
    header_n4 = (["lambda_eff", HEADER[0]] + HEADER[2:7]
                 + ["median F, updates 1500 to 1750", "median F, updates 1750 to 2000",
                    "opposite-spin r / ell (lowest det J)", "opposite-spin r / ell (all)"])
    text = (f"## Table I: N = 2\n\n{markdown(['lambda_eff', 'model'] + HEADER, rows_n2)}\n\n"
            f"## N = 2, further seeds\n\n{markdown(['lambda_eff', 'model', 'seed'] + HEADER, rows_seeds)}\n\n"
            f"## N = 2, CNF without the pair map\n\n"
            f"{markdown(['lambda_eff', 'model'] + HEADER + ['ODE steps (last 100 updates)'], rows_cnf)}\n\n"
            f"## Table II: N = 4, after 2000 updates\n\n{markdown(header_n4, rows_n4)}\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text(text)
    print(text)


def main():
    ho_toy.plot(load_json(RESULTS_DIR / "ho_toy" / "ho_toy.json")["rows"])
    print(f"wrote {OUT / 'ho_toy'}.pdf")
    figure_contact()
    figure_folds_n4()
    figure_folds_n2()
    tables()


if __name__ == "__main__":
    main()
