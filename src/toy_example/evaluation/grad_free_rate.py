"""Plain Dubins (dubins.ipynb): BRT safe volume vs. adversarial rollout safe rate for the grid robust BRT and the
neural BRTs of grad_free_reach (U: control box, E: perception error; grad_free/dubins.py).

All rollouts run in the physical loop of the simulator: true x, error e in ±error_bound, ω = π(x + e), Euler step
(DubinsPerception.step, tested equal to simulation/simulator.py). Each adversary picks e every step among shared
candidates (the 8 vertices, 0 and fresh interior samples):
- grid: minimizes ∂V/∂θ · ω with the grid robust BRT (rover-core worst case);
- <run>: minimizes the network value at the next state, V(x', T − t − dt);
- random: a uniform pick.
A start is rollout-unsafe if any adversary reaches the obstacle (at the start or later). This is an empirical
comparison, not a certificate: missed worst cases make the safe rate optimistic.
Positive = predicted safe. FPR = FP/(FP+TN) (grad_free_reach convention).
Run from libraries/grad_free_reach: src/toy_example/scripts/eval_grad_free.sh.
"""

import argparse
import itertools
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

from toy_example import cache
from toy_example.config import Config
from toy_example.grad_free.dubins import DubinsPerception
from toy_example.reachability import grid_value
from toy_example.reachability.grid_value import GridValue
from toy_example.systems.dubins import failure
from toy_example.visualization.common import save_fig
from toy_example.visualization.evaluation import plot_grad_free_rates

REFERENCE_ADVERSARY = "grid"  # the strongest single adversary (full-horizon HJ gradient); labels the BRTs
RUN_ROOT = Config().cache_dir / "grad_free"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return center - half, center + half


@dataclass
class Prediction:
    name: str
    volume: float  # fraction of HJ grid nodes predicted safe at t = 0
    values: np.ndarray  # (N,) V(0, x0) at the starts
    inflation: float = 0.0  # grad_free_reach margin (≤ 0); certified safe: V + inflation > 0
    certified_volume: float | None = None  # fraction of HJ grid nodes with V + inflation > 0

    def safe(self, certified: bool = False) -> np.ndarray:
        return self.values + (self.inflation if certified else 0.0) > 0

    def confusion(self, rollout_safe: np.ndarray, certified: bool = False) -> dict:
        pred = self.safe(certified)
        tp, fp = int((pred & rollout_safe).sum()), int((pred & ~rollout_safe).sum())
        tn, fn = int((~pred & ~rollout_safe).sum()), int((~pred & rollout_safe).sum())
        return {"TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "FPR": (fp / max(fp + tn, 1), wilson(fp, fp + tn)),
                "conservatism": (fn / max(fn + tp, 1), wilson(fn, fn + tp))}


@dataclass
class Result:
    starts: np.ndarray  # (N, 3)
    rollout_safe: dict[str, np.ndarray]  # adversary → (N,) never reached the obstacle
    predictions: list[Prediction]

    @property
    def union_safe(self) -> np.ndarray:
        return np.all(np.stack(list(self.rollout_safe.values())), axis=0)

    def label(self, adversary: str = REFERENCE_ADVERSARY) -> np.ndarray:
        """(N,) rollout safe under that adversary; "union": safe under every adversary."""
        return self.union_safe if adversary == "union" else self.rollout_safe[adversary]

    def rate(self, safe: np.ndarray) -> tuple[float, tuple[float, float]]:
        return float(safe.mean()), wilson(int(safe.sum()), len(safe))


class Evaluator:
    """Batched adversarial rollouts in the physical loop (JAX)."""

    def __init__(self, cfg: Config, dyn: DubinsPerception, grid: GridValue, n_interior: int, dt: float = 0.01):
        self.cfg, self.dyn, self.grid, self.dt = cfg, dyn, grid, dt
        self.horizon = cfg.system.time_horizon
        self.steps = round(self.horizon / dt)
        corners = np.array(list(itertools.product((-1.0, 1.0), repeat=3)) + [[0.0, 0.0, 0.0]])
        self.fixed = jnp.asarray(corners, dtype=dyn.dtype) * dyn.d_max
        self.n_interior = n_interior
        self.grid_axes = [jnp.asarray(a, dtype=dyn.dtype) for a in grid.axes]
        self.dvdth = jnp.asarray(grid.gradients[..., 2], dtype=dyn.dtype)

    def candidates(self, key: jax.Array, b: int) -> jax.Array:
        inner = jax.random.uniform(key, (b, self.n_interior, 3), self.dyn.dtype, -1.0, 1.0) * self.dyn.d_max
        return jnp.concatenate([jnp.broadcast_to(self.fixed, (b, *self.fixed.shape)), inner], axis=1)

    def successors(self, x: jax.Array, e: jax.Array) -> tuple[jax.Array, jax.Array]:
        b, k = e.shape[:2]
        xx, ee = jnp.repeat(x, k, axis=0), e.reshape(b * k, 3)
        return self.dyn.step(xx, None, ee, self.dt).reshape(b, k, 3), self.dyn.turn_rate(xx, ee).reshape(b, k)

    def grid_score(self, x, t_index, nxt, omega, key):
        i = self.dyn.nearest(self.grid_axes, x)
        return self.dvdth[t_index][i][:, None] * omega

    @staticmethod
    def random_score(x, t_index, nxt, omega, key):
        return jax.random.uniform(key, omega.shape)

    def net_score(self, net):
        def score(x, t_go_next, nxt, omega, key):
            b, k = omega.shape
            return net(nxt.reshape(b * k, 3), jnp.full((b * k,), t_go_next, self.dyn.dtype))["V"].reshape(b, k)
        return score

    def _body(self, score):
        @jax.jit
        def body(x, min_l, key, t_arg):
            k_c, k_s = jax.random.split(key)
            cand = self.candidates(k_c, x.shape[0])
            nxt, omega = self.successors(x, cand)
            j = jnp.argmin(score(x, t_arg, nxt, omega, k_s), axis=1)
            rows = jnp.arange(x.shape[0])
            x_next = nxt[rows, j]
            return x_next, jnp.minimum(min_l, self.dyn.l(x_next)), cand[rows, j]
        return body

    def _t_arg(self, k: int, uses_grid_time: bool):
        t = k * self.dt
        return int(np.argmin(np.abs(self.grid.times - t))) if uses_grid_time else self.horizon - t - self.dt

    def rollout(self, score, uses_grid_time: bool, x0: np.ndarray, seed: int, chunk: int = 1000) -> np.ndarray:
        """(N,) the true trajectory never entered the obstacle (start included); starts run in chunks."""
        body, safe = self._body(score), []
        for c, start in enumerate(range(0, len(x0), chunk)):
            x = jnp.asarray(x0[start:start + chunk], dtype=self.dyn.dtype)
            min_l, key = self.dyn.l(x), jax.random.fold_in(jax.random.PRNGKey(seed), c)
            for k in range(self.steps):
                key, sub = jax.random.split(key)
                x, min_l, _ = body(x, min_l, sub, self._t_arg(k, uses_grid_time))
            safe.append(np.asarray(min_l) >= 0)
        return np.concatenate(safe)

    def trajectories(self, score, uses_grid_time: bool, x0: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """A few rollouts with the same adversary as `rollout`: true states (N, steps + 1, 3) and the chosen
        errors (N, steps, 3); the perceived state at step k is states[:, k] + errors[:, k] (θ wrapped)."""
        body = self._body(score)
        x = jnp.asarray(x0, dtype=self.dyn.dtype)
        min_l, key, states, errors = self.dyn.l(x), jax.random.PRNGKey(seed), [np.asarray(x)], []
        for k in range(self.steps):
            key, sub = jax.random.split(key)
            x, min_l, e = body(x, min_l, sub, self._t_arg(k, uses_grid_time))
            states.append(np.asarray(x))
            errors.append(np.asarray(e))
        return np.stack(states, axis=1), np.stack(errors, axis=1)


def load_grid(cfg: Config) -> GridValue:
    assert cache.is_current(grid_value.path(cfg, "robust"), cfg.to_dict()), "build the robust BRT in dubins.ipynb"
    return grid_value.load(cfg, "robust")


def grid_prediction(cfg: Config, gv: GridValue, x0: np.ndarray) -> Prediction:
    values = np.minimum(gv.value(x0, 0.0), failure(x0, cfg.system))
    return Prediction("grid", float((gv.values[0] > 0).mean()), values)


def node_values(cfg_run, dyn, net, gv: GridValue, batch: int = 8192) -> tuple[np.ndarray, float]:
    """Network V(x, T) on the HJ grid nodes (n0, n1, n2) and the toolbox inflation of the last window."""
    t_go = float(cfg_run.GAME.TIME.T)
    f = jax.jit(lambda xx: net(xx, jnp.full((xx.shape[0],), t_go, dyn.dtype))["V"])
    nodes = np.stack(np.meshgrid(*gv.axes, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float32)
    v = np.concatenate([np.asarray(f(jnp.asarray(nodes[i:i + batch]))) for i in range(0, len(nodes), batch)])
    module = getattr(net, "net", net)
    window = int(np.floor((t_go - 1e-6) / cfg_run.GAME.TIME.WINDOW_TIME))
    return v.reshape([len(a) for a in gv.axes]), float(np.asarray(module.inflations[...])[window])


def net_prediction(name: str, cfg_run, dyn, net, gv: GridValue, x0: np.ndarray) -> Prediction:
    t_go = float(cfg_run.GAME.TIME.T)
    v_nodes, inflation = node_values(cfg_run, dyn, net, gv)
    values = np.asarray(net(jnp.asarray(x0, dtype=dyn.dtype), jnp.full((len(x0),), t_go, dyn.dtype))["V"])
    return Prediction(name, float((v_nodes > 0).mean()), values, inflation, float((v_nodes + inflation > 0).mean()))


def sample_starts(cfg: Config, n: int, rng: np.random.Generator, theta: float | None = None) -> np.ndarray:
    """Uniform over the domain; `theta`: all on that heading (a slice)."""
    x0 = rng.uniform(cfg.system.state_lo, cfg.system.state_hi, size=(n, 3)).astype(np.float32)
    if theta is not None:
        x0[:, 2] = theta
    return x0


def sample_safe_starts(cfg: Config, n: int, rng: np.random.Generator, value, theta: float | None = None,
                       batch: int = 20000) -> np.ndarray:
    """Uniform starts restricted to {value(x) > 0} (rejection sampling), e.g. one BRT's predicted-safe set."""
    kept, count = [], 0
    while count < n:
        x = sample_starts(cfg, batch, rng, theta)
        x = x[np.asarray(value(x)) > 0]
        kept.append(x)
        count += len(x)
    return np.concatenate(kept)[:n]


def evaluate(cfg: Config, runs: list[str], n: int, seed: int, n_interior: int, root: Path = RUN_ROOT,
             theta: float | None = None, safe_of: str | None = None) -> Result:
    """`theta`: all starts on that heading (a slice), else uniform θ. `safe_of`: a run name; starts are drawn only
    where that network says safe (raw V > 0), so every rollout-unsafe start is one of its false positives."""
    from toy_example.grad_free.compare import load_run

    gv, dyn = load_grid(cfg), DubinsPerception()
    ev = Evaluator(cfg, dyn, gv, n_interior)
    loaded = {name: load_run(str(root / name)) for name in runs}
    rng = np.random.default_rng(seed)
    if safe_of is None:
        x0 = sample_starts(cfg, n, rng, theta)
    else:
        cfg_run, _, net = loaded[safe_of]
        t_go = float(cfg_run.GAME.TIME.T)
        value = jax.jit(lambda xx: net(xx, jnp.full((xx.shape[0],), t_go, dyn.dtype))["V"])
        x0 = sample_safe_starts(cfg, n, rng, lambda xx: value(jnp.asarray(xx)), theta)
    predictions = [grid_prediction(cfg, gv, x0)]
    adversaries = {"grid": (ev.grid_score, True), "random": (ev.random_score, True)}
    for name, (cfg_run, _, net) in loaded.items():
        predictions.append(net_prediction(name.upper(), cfg_run, dyn, net, gv, x0))
        adversaries[name.upper()] = (ev.net_score(net), False)
    safe = {}
    for i, (name, (score, grid_time)) in enumerate(adversaries.items()):
        start = time.perf_counter()
        safe[name] = ev.rollout(score, grid_time, x0, seed + 1000 * (i + 1))
        print(f"adversary {name:<8} safe {safe[name].mean():.3f}  ({time.perf_counter() - start:.0f} s)")
    return Result(x0, safe, predictions)


def print_table(r: Result, adversary: str = REFERENCE_ADVERSARY) -> None:
    rate, (lo, hi) = r.rate(r.label(adversary))
    print(f"\n{len(r.starts)} starts; rollout safe rate ({adversary} adversary) {rate:.3f} [{lo:.3f}, {hi:.3f}]")
    for name, s in r.rollout_safe.items():
        print(f"  {name:<8} {s.mean():.3f}")
    print(f"{'BRT':<12}{'volume':>8}{'rate':>8}{'TP':>6}{'FP':>6}{'TN':>6}{'FN':>6}{'FPR':>8}{'consv':>8}")
    for p in r.predictions:
        for certified in ((False, True) if p.inflation else (False,)):
            c = p.confusion(r.label(adversary), certified)
            label = p.name + (" +infl" if certified else "")
            volume = p.certified_volume if certified else p.volume
            print(f"{label:<12}{volume:8.3f}{p.safe(certified).mean():8.3f}{c['TP']:6d}{c['FP']:6d}{c['TN']:6d}"
                  f"{c['FN']:6d}{c['FPR'][0]:8.4f}{c['conservatism'][0]:8.3f}")


def results_path(root: Path = RUN_ROOT, theta: float | None = None, safe_of: str | None = None) -> Path:
    name = "rates" + ("" if theta is None else f"_theta{theta:g}") + ("" if safe_of is None else f"_safe_{safe_of}")
    return root / "eval" / f"{name}.npz"


def recalibrated_inflation(run: str, fp_threshold: float, root: Path = RUN_ROOT) -> float:
    """Inflation written by grad_free/recalibrate.py for that FP goal."""
    with open(root / run / f"inflation_fp{fp_threshold:g}.json") as f:
        return float(json.load(f)["inflation"])


def with_inflations(r: Result, nets: dict[str, tuple[np.ndarray, float]]) -> Result:
    """`r` with each network prediction's inflation (and certified volume) replaced by `nets[name]`."""
    preds = []
    for p in r.predictions:
        if p.name in nets:
            v, infl = nets[p.name]
            p = Prediction(p.name, p.volume, p.values, infl, float((v + infl > 0).mean()))
        preds.append(p)
    return Result(r.starts, r.rollout_safe, preds)


def save(r: Result, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [q.name for q in r.predictions]
    np.savez(path, starts=r.starts, adversaries=np.array(list(r.rollout_safe)), predictions=np.array(names),
             **{f"safe_{k}": v for k, v in r.rollout_safe.items()},
             **{f"values_{q.name}": q.values for q in r.predictions},
             **{f"volume_{q.name}": q.volume for q in r.predictions},
             **{f"inflation_{q.name}": q.inflation for q in r.predictions},
             **{f"certified_{q.name}": np.nan if q.certified_volume is None else q.certified_volume
                for q in r.predictions})


def load(path: Path) -> Result:
    a = np.load(path)
    preds = []
    for n in a["predictions"]:
        cert = float(a[f"certified_{n}"])
        preds.append(Prediction(str(n), float(a[f"volume_{n}"]), a[f"values_{n}"], float(a[f"inflation_{n}"]),
                                None if np.isnan(cert) else cert))
    return Result(a["starts"], {str(k): a[f"safe_{k}"] for k in a["adversaries"]}, preds)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="*", default=[], help="run names under src/toy_example/.cache/one_obstacle/grad_free (u, e)")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--interior", type=int, default=16)
    p.add_argument("--root", type=Path, default=RUN_ROOT, help="directory holding the runs")
    p.add_argument("--theta", type=float, default=None, help="put every start on this heading (a θ slice)")
    p.add_argument("--safe-of", default=None, help="run name: sample starts only where its V > 0")
    args = p.parse_args()
    cfg = Config()
    r = evaluate(cfg, args.runs, args.n, args.seed, args.interior, args.root, args.theta, args.safe_of)
    print_table(r)
    path = results_path(args.root, args.theta, args.safe_of)
    save(r, path)
    name = "grad_free_" + path.stem
    print(f"figure: {save_fig(plot_grad_free_rates(r), cfg, name)}")


if __name__ == "__main__":
    main()
