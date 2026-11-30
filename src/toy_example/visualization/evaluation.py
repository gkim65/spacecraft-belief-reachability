"""Safety-rate evaluation figure: BRT safe volume vs. worst-case rollout safe rate (evaluation/safety_rate.py).

Bar style follows param-reach's validation bars (scripts/validation/visualize_validation.py): one panel per case,
serif fonts, edged bars with the value on top, rates in %.
"""

import matplotlib.pyplot as plt
import numpy as np

from toy_example.visualization.rollout import BRT_COLOR, ROLLOUT_COLOR

STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
         "mathtext.fontset": "stix", "font.size": 10.5, "axes.titlesize": 10.5, "axes.labelsize": 10.5,
         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.linewidth": 0.7, "patch.linewidth": 0.7}
BARS = (("BRT safe\nvolume", BRT_COLOR), ("rollout\nsafe rate", ROLLOUT_COLOR))


def _panel(ax: plt.Axes, r, title: str) -> None:
    rates = 100 * np.array([r.grid_volume, r.rollout_rate])
    lo, hi = 100 * np.array(r.rollout_ci())
    err = np.array([[0, rates[1] - lo], [0, hi - rates[1]]])
    x = np.arange(len(BARS))
    ax.bar(x, rates, width=0.68, color=[c for _, c in BARS], alpha=0.72, edgecolor="k", linewidth=0.5, yerr=err,
           capsize=1.8, error_kw=dict(lw=0.7, capthick=0.7, ecolor="#2b2b2b"))
    for xi, top, rate in zip(x, [rates[0], hi], rates):
        ax.annotate(f"{rate:.1f}", (xi, top), ha="center", va="bottom", xytext=(0, 2.5), textcoords="offset points",
                    fontsize=8.5)
    ax.set_xticks(x, [label for label, _ in BARS])
    ax.set_xlim(-0.62, len(BARS) - 0.38)
    ax.set_ylim(0, 112)
    ax.set_title(title, pad=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_safety_rate(results: list, titles: dict[str, str]) -> plt.Figure:
    """`results`: CaseResult per case; one panel per case with the BRT safe volume and the rollout safe rate
    (95% Wilson CI)."""
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, len(results), figsize=(2.3 * len(results), 2.6), sharey=True, squeeze=False)
        for k, (ax, r) in enumerate(zip(axs[0], results)):
            _panel(ax, r, f"({'abcdefg'[k]}) {titles[r.name]}")
        axs[0, 0].set_ylabel("Safe Rate (%)")
        fig.suptitle(f"BRT vs. worst-case rollouts ({len(results[0].safe)} uniform starts)", fontsize=10.5)
        fig.tight_layout()
    return fig


def plot_grad_free_rates(r, adversary: str = "grid") -> plt.Figure:
    """`r`: evaluation/grad_free_rate.Result. Top: BRT safe volume vs. the rollout safe rate under `adversary`
    ("union": any adversary; 95% Wilson CI) per BRT. Bottom: FPR = FP/(FP+TN), raw and with the toolbox inflation."""
    rate, (lo, hi) = r.rate(r.label(adversary))
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, 1, figsize=(1.6 + 1.5 * len(r.predictions), 5.0))
        x = np.arange(len(r.predictions))
        vol = 100 * np.array([p.volume for p in r.predictions])
        axs[0].bar(x - 0.18, vol, width=0.34, color=BRT_COLOR, alpha=0.72, edgecolor="k", linewidth=0.5,
                   label="BRT safe volume")
        axs[0].bar(x + 0.18, np.full(len(x), 100 * rate), width=0.34, color=ROLLOUT_COLOR, alpha=0.72, edgecolor="k",
                   linewidth=0.5, yerr=[[100 * (rate - lo)] * len(x), [100 * (hi - rate)] * len(x)], capsize=1.8,
                   error_kw=dict(lw=0.7, capthick=0.7, ecolor="#2b2b2b"), label="rollout safe rate")
        for xi, v in zip(x, vol):
            axs[0].annotate(f"{v:.1f}", (xi - 0.18, v), ha="center", va="bottom", xytext=(0, 2.5),
                            textcoords="offset points", fontsize=8.5)
        axs[0].annotate(f"{100 * rate:.1f}", (x[-1] + 0.18, 100 * hi), ha="center", va="bottom", xytext=(0, 2.5),
                        textcoords="offset points", fontsize=8.5)
        axs[0].set_ylim(0, 112)
        axs[0].set_ylabel("Safe Rate (%)")
        axs[0].legend(frameon=False, loc="lower right", fontsize=8.5)

        labels, fpr = [], []
        for p in r.predictions:
            for certified in ((False, True) if p.inflation else (False,)):
                labels.append(p.name + ("\n+infl" if certified else ""))
                fpr.append(p.confusion(r.label(adversary), certified)["FPR"])
        xb = np.arange(len(labels))
        v = 100 * np.array([m for m, _ in fpr])
        err = 100 * np.array([[m - ci[0], ci[1] - m] for m, ci in fpr]).T
        axs[1].bar(xb, v, width=0.5, color="tab:red", alpha=0.72, edgecolor="k", linewidth=0.5, yerr=err,
                   capsize=1.8, error_kw=dict(lw=0.7, capthick=0.7, ecolor="#2b2b2b"))
        axs[1].set_xticks(xb, labels)
        axs[1].set_ylabel("FPR (%)")
        axs[0].set_xticks(x, [p.name for p in r.predictions])
        for ax in axs:
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.suptitle(f"BRT vs. {adversary}-adversary rollouts ({len(r.starts)} uniform starts)", fontsize=10.5)
        fig.tight_layout()
    return fig


NET_STYLES = {"U": dict(colors="tab:blue"), "E": dict(colors="tab:orange")}


def plot_brt_slices(sys, gv, nets: dict, thetas=(0.0, np.pi / 2, np.pi, -np.pi / 2)) -> plt.Figure:
    """θ slices at t = 0: grid robust BRT (purple, filled) and each network's V = 0 (solid) and certified level
    V + inflation = 0 (dashed). `nets`: name → (V on the HJ grid nodes, inflation)."""
    from toy_example.visualization.common import draw_scene, setup_xy

    x, y = gv.axes[0], gv.axes[1]
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(len(thetas), 1, figsize=(6.4, 2.9 * len(thetas)), squeeze=False)
        for ax, th in zip(axs[:, 0], thetas):
            i = int(np.argmin(np.abs(gv.axes[2] - th)))
            draw_scene(ax, sys)
            ax.contourf(x, y, (gv.values[0, :, :, i] <= 0).T, levels=[0.5, 1.5], colors=[BRT_COLOR], alpha=0.3)
            ax.contour(x, y, gv.values[0, :, :, i].T, levels=[0], colors=[BRT_COLOR], linewidths=1.5)
            for name, (v, infl) in nets.items():
                style = NET_STYLES.get(name, dict(colors="k"))
                ax.contour(x, y, v[:, :, i].T, levels=[0], linewidths=1.2, **style)
                ax.contour(x, y, (v[:, :, i] + infl).T, levels=[0], linewidths=1.0, linestyles="--", **style)
            setup_xy(ax, sys)
            ax.set_title(rf"$\theta$ = {gv.axes[2][i]:.2f}", pad=3)
        handles = [plt.Line2D([], [], color=BRT_COLOR, lw=1.5, label="grid robust BRT")]
        for name in nets:
            c = NET_STYLES.get(name, dict(colors="k"))["colors"]
            handles += [plt.Line2D([], [], color=c, lw=1.2, label=f"{name}: V = 0"),
                        plt.Line2D([], [], color=c, lw=1.0, ls="--", label=f"{name}: certified")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_false_positives(sys, gv, nets: dict, r, cases, theta: float = 0.0, certified: bool = False) -> plt.Figure:
    """One panel per (BRT, adversary) case on a θ slice: starts the BRT calls safe that the adversary drives into
    the obstacle (red ✕). Safe is raw V > 0, or V + inflation > 0 with `certified` (contour drawn at that level).
    `r`: Result of evaluation/grad_free_rate with every start on θ = theta, or BRT name → Result (e.g. starts drawn
    inside that BRT's V > 0); `nets`: name → (V on the HJ grid nodes, inflation)."""
    from toy_example.visualization.common import draw_scene, setup_xy

    x, y = gv.axes[0], gv.axes[1]
    i = int(np.argmin(np.abs(gv.axes[2] - theta)))
    level = "V + inflation = 0" if certified else "V = 0"
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(len(cases), 1, figsize=(6.4, 2.9 * len(cases)), squeeze=False)
        for ax, (brt, adv) in zip(axs[:, 0], cases):
            res = r[brt] if isinstance(r, dict) else r
            preds = {p.name: p for p in res.predictions}
            pred = preds[brt].safe(certified)
            safe = res.label(adv)
            fp = pred & ~safe
            draw_scene(ax, sys)
            ax.contourf(x, y, (gv.values[0, :, :, i] <= 0).T, levels=[0.5, 1.5], colors=[BRT_COLOR], alpha=0.25)
            ax.contour(x, y, gv.values[0, :, :, i].T, levels=[0], colors=[BRT_COLOR], linewidths=1.2)
            if brt in nets:
                color = NET_STYLES.get(brt, dict(colors="k"))["colors"]
                v, infl = nets[brt]
                ax.contour(x, y, (v[:, :, i] + (infl if certified else 0.0)).T, levels=[0], colors=color,
                           linewidths=1.2)
            ax.scatter(*res.starts[~safe, :2].T, s=2, color="0.6", lw=0, label="rollout unsafe")
            ax.scatter(*res.starts[fp, :2].T, s=18, marker="x", color="tab:red", lw=1.0, label="false positive")
            setup_xy(ax, sys)
            ax.set_title(f"{brt} {'certified' if certified else 'BRT'} vs. {adv} adversary: FP {fp.sum()} of "
                         f"{len(fp)} starts | FPR {fp.sum() / max((~safe).sum(), 1):.2%} of {(~safe).sum()} unsafe",
                         pad=3, fontsize=9)
        handles = [plt.Line2D([], [], color=BRT_COLOR, lw=1.2, label="grid robust BRT"),
                   plt.Line2D([], [], color="tab:blue", lw=1.2, label="U: " + level),
                   plt.Line2D([], [], color="tab:orange", lw=1.2, label="E: " + level),
                   plt.Line2D([], [], ls="", marker="o", ms=3, color="0.6", label="rollout unsafe"),
                   plt.Line2D([], [], ls="", marker="x", ms=5, color="tab:red", label="false positive")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, -0.01))
        kind = "certified level" if certified else "raw V"
        fig.suptitle(rf"False positives on the $\theta$ = {theta:g} slice ({kind})", fontsize=10.5)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_case_rates(r, cases, title: str = "") -> plt.Figure:
    """Per (BRT, adversary) case; adversary "union" = any adversary. Top: BRT safe volume (raw and certified
    V + inflation > 0) vs. that adversary's rollout safe rate (95% Wilson CI). Bottom: FPR = FP/(FP+TN), raw and
    certified. `r`: evaluation/grad_free_rate.Result."""
    preds = {p.name: p for p in r.predictions}
    labels = [f"{b} BRT\nvs. {a}" for b, a in cases]
    x = np.arange(len(cases))
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, 1, figsize=(1.8 + 1.7 * len(cases), 5.4))
        bars = []
        for b, a in cases:
            p = preds[b]
            safe = r.label(a)
            rate, (lo, hi) = r.rate(safe)
            cert = p.certified_volume if p.certified_volume is not None else p.volume
            bars.append((p.volume, cert, rate, lo, hi))
        vol, cert, rate, lo, hi = (100 * np.array(c) for c in zip(*bars))
        w = 0.26
        for off, vals, color, name, alpha in ((-w, vol, BRT_COLOR, "BRT safe volume (V > 0)", 0.72),
                                              (0.0, cert, BRT_COLOR, "certified volume", 0.35)):
            axs[0].bar(x + off, vals, width=w, color=color, alpha=alpha, edgecolor="k", linewidth=0.5, label=name)
        axs[0].bar(x + w, rate, width=w, color=ROLLOUT_COLOR, alpha=0.72, edgecolor="k", linewidth=0.5,
                   yerr=[rate - lo, hi - rate], capsize=1.8, error_kw=dict(lw=0.7, capthick=0.7, ecolor="#2b2b2b"),
                   label="rollout safe rate")
        for off, vals in ((-w, vol), (0.0, cert), (w, rate)):
            for xi, v in zip(x + off, vals):
                axs[0].annotate(f"{v:.1f}", (xi, v), ha="center", va="bottom", xytext=(0, 2), fontsize=7,
                                textcoords="offset points")
        axs[0].set_ylim(0, 112)
        axs[0].set_ylabel("Safe Rate (%)")
        axs[0].legend(frameon=False, loc="lower right", fontsize=8, ncol=3)

        for certified, off, alpha, name in ((False, -0.18, 0.72, "V > 0"), (True, 0.18, 0.35, "certified")):
            fpr = [preds[b].confusion(r.label(a), certified)["FPR"] for b, a in cases]
            m, lo, hi = (100 * np.array(c) for c in zip(*[(f, l, h) for f, (l, h) in fpr]))
            axs[1].bar(x + off, m, width=0.34, color="tab:red", alpha=alpha, edgecolor="k", linewidth=0.5,
                       yerr=[m - lo, hi - m], capsize=1.5, error_kw=dict(lw=0.6, capthick=0.6, ecolor="#2b2b2b"),
                       label=name)
            for xi, v, h in zip(x + off, m, hi):
                axs[1].annotate(f"{v:.2f}", (xi, h), ha="center", va="bottom", xytext=(0, 1.5), fontsize=6.5,
                                textcoords="offset points")
        axs[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
        axs[1].set_ylabel("FPR (%)")
        for ax in axs:
            ax.set_xticks(x, labels)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.suptitle(title or f"BRT vs. each adversary ({len(r.starts)} starts)", fontsize=10.5)
        fig.tight_layout()
    return fig


def plot_adversary_rollouts(sys, gv, nets: dict, trajs: dict, brt: str = "E", theta: float = np.pi / 2) -> plt.Figure:
    """One row per adversary. Left: rollouts from the same starts (dots) on the θ slice, true path solid (gray if
    safe, red up to the collision ✕) and perceived path x + e dotted (same color per rollout), over the grid robust
    BRT and `brt`'s V = 0. Right: the chosen error e(t) / ē per axis.
    `trajs`: adversary name → (states (N, T+1, 3), errors (N, T, 3))."""
    from toy_example.systems.dubins import failure
    from toy_example.visualization.common import draw_scene, setup_xy
    from toy_example.visualization.rollout import COLLIDED_COLOR

    x, y = gv.axes[0], gv.axes[1]
    i = int(np.argmin(np.abs(gv.axes[2] - theta)))
    color = NET_STYLES.get(brt, dict(colors="k"))["colors"]
    bound = np.asarray(sys.error_bound)
    palette = plt.get_cmap("tab10")
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11.0, 3.4 * len(trajs)))
        rows = fig.add_gridspec(len(trajs), 2, width_ratios=(1.7, 1.0), hspace=0.45, wspace=0.18)
        for r_i, (adv, (states, errors)) in enumerate(trajs.items()):
            ax = fig.add_subplot(rows[r_i, 0])
            draw_scene(ax, sys)
            ax.contourf(x, y, (gv.values[0, :, :, i] <= 0).T, levels=[0.5, 1.5], colors=[BRT_COLOR], alpha=0.25)
            ax.contour(x, y, gv.values[0, :, :, i].T, levels=[0], colors=[BRT_COLOR], linewidths=1.2)
            ax.contour(x, y, nets[brt][0][:, :, i].T, levels=[0], colors=color, linewidths=1.2)
            ends, hits = [], 0
            for n, (s, e) in enumerate(zip(states, errors)):
                bad = np.where(failure(s, sys) < 0)[0]
                end = bad[0] + 1 if len(bad) else len(s)
                ends.append(end)
                c = palette(n % 10)
                ax.plot(s[:end, 0], s[:end, 1], color=COLLIDED_COLOR if len(bad) else c, lw=1.1)
                perceived = s[:min(end, len(e))] + e[:min(end, len(e))]
                ax.plot(perceived[:, 0], perceived[:, 1], ls=":", color=c, lw=1.0)
                ax.plot(*s[0, :2], "o", color=c, ms=3.5)
                if len(bad):
                    hits += 1
                    ax.plot(*s[end - 1, :2], "x", color=COLLIDED_COLOR, ms=6, mew=1.5)
            setup_xy(ax, sys)
            ax.set_title(rf"{adv} adversary: {hits}/{len(states)} collide (starts on $\theta$ = {gv.axes[2][i]:.2f})",
                         pad=3)
            cols = rows[r_i, 1].subgridspec(3, 1, hspace=0.15)
            for d, name in enumerate((r"$e_x/\bar e_x$", r"$e_y/\bar e_y$", r"$e_\theta/\bar e_\theta$")):
                ae = fig.add_subplot(cols[d])
                for n, (e, end) in enumerate(zip(errors, ends)):
                    k = min(end, len(e))
                    ae.plot(0.01 * np.arange(k), e[:k, d] / bound[d], color=palette(n % 10), lw=0.8)
                ae.set_ylim(-1.15, 1.15)
                ae.set_yticks([-1, 0, 1])
                ae.set_ylabel(name, fontsize=9)
                if d < 2:
                    ae.set_xticklabels([])
                else:
                    ae.set_xlabel("t (s)")
                for side in ("top", "right"):
                    ae.spines[side].set_visible(False)
        handles = [plt.Line2D([], [], color=BRT_COLOR, lw=1.2, label="grid robust BRT"),
                   plt.Line2D([], [], color=color, lw=1.2, label=f"{brt}: V = 0"),
                   plt.Line2D([], [], color="0.3", lw=1.1, label="true path"),
                   plt.Line2D([], [], color="0.3", lw=1.0, ls=":", label="perceived x + e"),
                   plt.Line2D([], [], color=COLLIDED_COLOR, lw=1.1, marker="x", label="collides")]
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
                   bbox_to_anchor=(0.5, -0.005))
        fig.subplots_adjust(bottom=0.09, top=0.96, left=0.06, right=0.98)
    return fig
