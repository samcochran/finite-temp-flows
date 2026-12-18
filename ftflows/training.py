"""Training of the state probabilities p(K) (softmax logits) and the coordinate map, and the pre-optimization of the
pair map.

Training minimizes

    F_hat = mean over (K, x) ~ p(K) |Psi_K(x)|^2 of F_loc = T log p_K + E_L(x).

Coordinate map: stochastic reconfiguration on the log-derivatives against local energies clipped to 5 mean absolute
deviations (gradients only; reported values are unclipped). Logits: the exact natural gradient of a softmax table,
i.e. each state's mean clipped F_loc minus the overall mean. Both steps are scaled by the schedule and capped in norm.

Pre-optimization of the pair map's (a, L) with f equal to the identity: then x = Gamma^-1(z) for
z ~ |Phi_K|^2 is an exact sample and z does not depend on (a, L), so one fixed sample set gives a deterministic
objective. Nelder-Mead on F_hat = -T log sum_K exp(-E_K / T) over the lowest base states, then a fresh-sample
re-evaluation.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from tqdm import tqdm

from .energy import local_energy, log_psi
from .evaluation import FoldSearch, det_f, evaluate
from .flows import WithPairMap, is_cnf
from .model import build, flatten, make_system
from .optimization import SCHEDULES, clip, schedule_from_state, sr
from .plotting import plot_run
from .sampling import Chain
from .utils import RESULTS_DIR, load_json, run_dir, save_json, save_npz


def make_step(system, T, flow0, chain, batch, lr, max_norm=0.1, clip_width=5.0, chunk=512):
    """Returns (step, vec0, flow_of). step(vec, logits, walkers, key, lr_factor, prev_update)
    -> (vec, logits, walkers, stats, update)."""
    states = jnp.asarray(system.states())
    n_states = states.shape[0]
    cnf = is_cnf(flow0)
    vec0, flow_of = flatten(flow0)
    log_abs = lambda vec, K, x: jnp.real(log_psi(system, flow_of(vec), K, x))

    def capped(d, rate):
        return rate * d * jnp.minimum(1.0, max_norm / (jnp.linalg.norm(d) * rate + 1e-300))

    @jax.jit
    def step(vec, logits, walkers, key, lr_factor, prev_update):
        flow = flow_of(vec)
        walkers, x, idx, acc, k_acc, ode_steps = chain.step(flow, walkers, logits, key)
        K = states[idx]
        E, log_det = jax.lax.map(lambda a: local_energy(system, flow, a[0], a[1]), (K, x), batch_size=chunk)
        log_p = jax.nn.log_softmax(logits)[idx]
        F = T * log_p + E

        F_clip = clip(F, clip_width)
        counts = jnp.zeros(n_states).at[idx].add(1.0)
        sums = jnp.zeros(n_states).at[idx].add(F_clip - F_clip.mean())
        d_logits = jnp.where(counts > 0, sums / jnp.maximum(counts, 1.0), 0.0)

        O = jax.lax.map(lambda a: jax.grad(log_abs)(vec, a[0], a[1]), (K, x), batch_size=chunk)
        O = (O - O.mean(0)) / jnp.sqrt(batch)
        E_clip = clip(E, clip_width)
        eps = (E_clip - E_clip.mean()) / jnp.sqrt(batch)
        d_vec = sr(O, eps)
        update = -capped(d_vec, lr * lr_factor)
        logits = logits - capped(d_logits, 2 * lr * lr_factor)

        if cnf:
            det = jnp.exp(log_det)
        else:
            det = jax.lax.map(lambda xi: det_f(flow, xi), x, batch_size=chunk)
        stats = dict(
            F=F.mean(), F_var=F.var(), E=E.mean(), E_var=E.var(),
            acc=acc, k_acc=k_acc, sigma=walkers[2], ode_steps=ode_steps,
            folded=jnp.mean(det < 0), det_min=det.min(),
            g1=2.0 * eps @ (O @ prev_update),                          # previous step's slope on this batch
            capped=(jnp.linalg.norm(d_vec) * lr * lr_factor > max_norm).astype(float))
        return vec + update, logits, walkers, stats, update

    return step, vec0, flow_of


def train(config, resume=False, label=""):
    """Train one run, checkpointing to results/<tag>/ every config["check"] updates; resume continues exactly."""
    out = run_dir(config["tag"])
    save_json(out / "config.json", config)
    system, T, flow0 = build(config)
    chain = Chain(system, flow0, mc_steps=config["mc_steps"])
    step, vec, flow_of = make_step(system, T, flow0, chain, config["batch"], config["lr"])
    fold_search = None if is_cnf(flow0) else FoldSearch(flow_of, system.N, 2, config["coupling"])
    F_exact = system.exact_free_energy(T) if system.N == 2 else float("nan")
    cap = config["steps"]

    if resume:
        record, z = load_json(out / "train.json"), np.load(out / "state.npz")
        vec, logits, update = jnp.asarray(z["vec"]), jnp.asarray(z["logits"]), jnp.asarray(z["update"])
        walkers = (jnp.asarray(z["x"]), jnp.asarray(z["idx"]), float(z["sigma"]))
        key = jnp.asarray(z["key"], dtype=jnp.uint32)
        start, history, checks, wall0 = int(z["it"]) + 1, record["history"], record["checks"], record["wall"]
        snapshots = dict(it=list(z["snapshot_it"]), vec=list(z["snapshot_vec"]), logits=list(z["snapshot_logits"]))
        schedule = schedule_from_state(record["schedule"])
        schedule.cap = cap
    else:
        key = jax.random.PRNGKey(1000 + config["seed"])
        logits = jnp.asarray(-system.base_energies() / T)
        key, k_idx, k_x, k_burn = jax.random.split(key, 4)
        idx = jax.random.categorical(k_idx, logits, shape=(config["batch"],))
        x = jax.vmap(system.sample_base)(jax.random.split(k_x, config["batch"]), jnp.asarray(system.states())[idx])
        walkers = chain.burn_in(flow_of(vec), (x, idx, 0.1 * system.spacing()), logits, k_burn)
        schedule = SCHEDULES[config["schedule"]](cap, config["window"], config["warmup"], config["warmup_test"])
        update = jnp.zeros_like(vec)
        start, history, checks, wall0 = 1, [], [], 0.0
        snapshots = dict(it=[0], vec=[np.asarray(vec)], logits=[np.asarray(logits)])
    t0 = time.time()

    def checkpoint(it, final=None):
        record = dict(config=config, T=T, F_exact=F_exact, n_params=int(vec.size), it=it,
                      wall=wall0 + time.time() - t0, final=final, history=history, checks=checks,
                      schedule=schedule.state())
        save_json(out / "train.json", record)
        x, idx, sigma = walkers
        save_npz(out / "state.npz", dict(
            vec=np.asarray(vec), logits=np.asarray(logits), update=np.asarray(update),
            x=np.asarray(x), idx=np.asarray(idx), sigma=np.asarray(sigma), key=np.asarray(key), it=np.asarray(it),
            snapshot_it=np.asarray(snapshots["it"]), snapshot_vec=np.stack(snapshots["vec"]),
            snapshot_logits=np.stack(snapshots["logits"])))
        plot_run(record, out / "plots")

    bar = tqdm(range(start, cap + 1), desc=f"{label}{display_name(config):<20}", initial=start - 1, total=cap,
               mininterval=2, bar_format="{desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")
    it, stop = start - 1, False
    for it in bar:
        t_step = time.time()
        key, k = jax.random.split(key)
        factor = schedule.lr_factor(it - 1)
        vec, logits, walkers, stats, update = step(vec, logits, walkers, k, factor, update)
        history.append({**{k_: float(v) for k_, v in stats.items()}, "it": it, "lr": config["lr"] * factor,
                        "t_step": time.time() - t_step})
        if schedule.is_test(it):
            window = history[-schedule.test_length(it):]
            schedule.end_window(it, [h["g1"] for h in window], [h["capped"] for h in window],
                                [h["F"] for h in window], [h["F_var"] for h in window])
        stop = schedule.done(it)
        if it % config["check"] == 0 or it == cap or stop:
            folds = fold_search(vec, walkers[0], seed=it) if fold_search else {}
            for name, v in (("it", it), ("vec", np.asarray(vec)), ("logits", np.asarray(logits))):
                snapshots[name].append(v)
            checks.append(dict(it=it, F=float(np.mean([h["F"] for h in history[-config["check"]:]])), **folds))
            checkpoint(it)
        if it % 5 == 0 or stop:
            F_mean = float(np.mean([h["F"] for h in history[-50:]])) - (F_exact if np.isfinite(F_exact) else 0.0)
            det = checks[-1].get("min_det", stats["det_min"]) if checks else float(stats["det_min"])
            bar.set_postfix_str(f"{'F-F_exact' if np.isfinite(F_exact) else 'F'} {F_mean:+.4f}  det J {det:+.4f}  "
                                f"lr {config['lr'] * factor:.1e} {schedule.phase(it)}"
                                + (f"  ODE steps {int(stats['ode_steps'])}" if is_cnf(flow0) else ""), refresh=False)
        if stop:
            break
    checkpoint(it, final=dict(stopped_by=schedule.trigger or "cap", updates=it))


def preoptimize(config):
    """Pre-optimize the pair map's (a, L) with f equal to the identity; writes results/<tag>/preopt.json."""
    system, T = make_system({**config, "N": 2, "n_up": 1})
    states = jnp.asarray(system.states()[np.argsort(system.base_energies())[: config["states"]]])

    @jax.jit
    def state_energies(Z, log_aL):
        flow = WithPairMap(None, log_aL)

        def per_state(args):
            K, zs = args
            e = jax.lax.map(lambda z: local_energy(system, flow, K, flow.inverse(z)[0])[0], zs, batch_size=256)
            return e.mean(), e.std()

        return jax.lax.map(per_state, (states, Z))

    def samples(key, n):
        keys = jax.random.split(key, len(states))
        return jnp.stack([jax.vmap(system.sample_base, (0, None))(jax.random.split(k, n), K)
                          for k, K in zip(keys, states)])

    def free_energy(E):
        m = E.min()
        return float(m - T * np.log(np.sum(np.exp(-(E - m) / T))))

    Z = samples(jax.random.PRNGKey(0), config["samples"])
    t0, evals = time.time(), []

    def objective(log_aL):
        F = free_energy(np.asarray(state_energies(Z, jnp.asarray(log_aL))[0]))
        evals.append(dict(a=float(np.exp(log_aL[0])), L=float(np.exp(log_aL[1])), F=F))
        return F

    x0 = np.log([config["a0"], config["L0_over_wigner"] * system.wigner_separation()])
    res = minimize(objective, x0, method="Nelder-Mead", options=dict(maxfev=config["maxfev"], xatol=0.01, fatol=1e-6))
    E, sd = (np.asarray(v) for v in state_energies(samples(jax.random.PRNGKey(1), config["validation_samples"]),
                                                     jnp.asarray(res.x)))
    w = np.exp(-(E - E.min()) / T)
    w /= w.sum()
    a, L = (float(v) for v in np.exp(res.x))
    result = dict(config=config, a_L=[a, L], F=free_energy(E),
                  F_err=float(np.sqrt(np.sum((w * sd) ** 2) / config["validation_samples"])),
                  F_exact=system.exact_free_energy(T), evaluations=evals, seconds=time.time() - t0)
    save_json(run_dir(config["tag"]) / "preopt.json", result)
    print(f"      pair map pre-optimized: a {a:.3f}, L {L:.2f}, F-F_exact {result['F'] - result['F_exact']:+.5f} "
          f"+- {result['F_err']:.6f} ({len(evals)} evaluations, {result['seconds']:.0f} s)")
    return result


def display_name(config):
    """Short name for progress output, e.g. "N2 lam6 cnf+pair" (the tag names the results directory)."""
    seed = f" s{config['seed']}" if config["seed"] else ""
    return f"N{config['N']} lam{config['coupling']:g} {config['flow']}{'+pair' if config['pair_map'] else ''}{seed}"


def run_all(experiments, preopt_config=None):
    """Run a list of configs in order; preopt_config(coupling) gives the pair map's pre-optimization config."""
    for i, config in enumerate(experiments, 1):
        run(config, preopt_config(config["coupling"]) if preopt_config else None, label=f"[{i}/{len(experiments)}] ")


def run(config, preopt_config=None, label=""):
    """Pre-optimize the pair map if needed, train (resuming an interrupted run), and evaluate. Finished runs are
    skipped."""
    out = RESULTS_DIR / config["tag"]
    if (out / "eval.json").exists():
        print(f"{label}{display_name(config)}: done, skipped", flush=True)
        return
    if config["pair_map"] is not None and not (RESULTS_DIR / config["pair_map"] / "preopt.json").exists():
        preoptimize(preopt_config)
    if not (out / "train.json").exists():
        train(config, label=label)
    elif load_json(out / "train.json")["final"] is None:
        train(config, resume=True, label=label)
    evaluate(config["tag"])
