"""Figures of a multiverse: specification curves, p-value histograms per option,
share of significant results, decision importance, grand averages, the tree.

Static PNGs (embedded in the HTML report and in brainlife's product.json).
Colors follow a validated categorical palette: blue/orange for the two
conditions of a contrast, blue for significant and neutral gray for
non-significant specifications; text stays in text inks.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#a8a8a8", "#191919", "#666666", "#e6e6e6"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    return plt


def _save(fig, path):
    plt = _plt()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _indicator(ax, df_sorted, factors):
    """Lower panel of a specification curve: which option each specification uses."""
    rows, labels = [], []
    for f in factors:
        for o in sorted(df_sorted[f].astype(str).unique()):
            rows.append((df_sorted[f].astype(str).to_numpy() == o))
            labels.append(f"{f} = {o}")
    m = np.array(rows)
    x = np.arange(m.shape[1])
    for i, r in enumerate(m):
        ax.scatter(x[r], np.full(r.sum(), i), s=max(0.5, min(8, 2000 / max(1, m.shape[1]))), color=INK2,
                   marker="|" if m.shape[1] > 300 else "o", linewidths=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(-1, m.shape[1])
    ax.grid(False)
    # separate decision points
    k = 0
    for f in factors[:-1]:
        k += df_sorted[f].nunique()
        ax.axhline(k - 0.5, color=GRID, lw=0.8)
    ax.set_xlabel("specification (sorted by effect)")


def spec_curve(df, y, lo, hi, factors, title, ylabel, default_mask, path, zero_line=True):
    plt = _plt()
    d = df.dropna(subset=[y]).sort_values(y).reset_index(drop=True)
    n_rows = sum(d[f].nunique() for f in factors)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 3.2 + 0.16 * n_rows), sharex=True,
                                  gridspec_kw={"height_ratios": [3, max(1.2, 0.16 * n_rows)]})
    x = np.arange(len(d))
    sig = d["significant"].astype(bool).to_numpy() if "significant" in d else np.zeros(len(d), bool)
    if lo and hi:
        ax.vlines(x, d[lo], d[hi], color=np.where(sig, BLUE, GRAY), lw=0.5, alpha=0.5)
    ax.scatter(x[~sig], d[y][~sig], s=6, color=GRAY, label="not significant", zorder=3)
    ax.scatter(x[sig], d[y][sig], s=6, color=BLUE, label="significant", zorder=3)
    dm = default_mask(d) if default_mask is not None else np.zeros(len(d), bool)
    if dm.any():
        ax.scatter(x[dm], d[y][dm], s=28, facecolors="none", edgecolors=ORANGE, lw=1.2,
                   label="default universe", zorder=4)
    if zero_line:
        ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel(ylabel)
    share = sig.mean() if len(sig) else np.nan
    ax.set_title(f"{title}  ({len(d)} specifications, {100 * share:.0f}% significant)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _indicator(ax2, d, factors)
    fig.tight_layout()
    return _save(fig, path)


def p_histograms(df, pcol, factors, alpha, title, path):
    plt = _plt()
    ncols = max(df[f].nunique() for f in factors)
    fig, axes = plt.subplots(len(factors), ncols, figsize=(2.6 * ncols, 1.6 * len(factors) + 0.6),
                             squeeze=False, sharex=True)
    bins = np.linspace(0, 1, 21)
    for i, f in enumerate(factors):
        opts = sorted(df[f].astype(str).unique())
        for j in range(ncols):
            ax = axes[i, j]
            if j >= len(opts):
                ax.axis("off")
                continue
            g = df[df[f].astype(str) == opts[j]][pcol].dropna()
            ax.hist(g, bins=bins, color=GRAY, edgecolor="white", linewidth=0.5)
            ax.axvline(alpha, color=INK, lw=0.9)
            share = (g < alpha).mean() if len(g) else np.nan
            ax.set_title(f"{f} = {opts[j]}\n{100 * share:.0f}% < {alpha}", fontsize=8, loc="left")
            ax.tick_params(labelsize=7)
            if i == len(factors) - 1:
                ax.set_xlabel("p", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def share_bars(sh, title, path):
    plt = _plt()
    sh = sh.copy()
    sh["label"] = sh.decision + " = " + sh.option.astype(str)
    fig, ax = plt.subplots(figsize=(6.5, 0.25 * len(sh) + 1))
    y = np.arange(len(sh))
    ax.barh(y, 100 * sh.share_significant, color=BLUE, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(sh.label, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of specifications significant")
    for yi, v in zip(y, sh.share_significant):
        ax.text(100 * v + 1, yi, f"{100 * v:.0f}%", va="center", fontsize=7, color=INK)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return _save(fig, path)


def importance_bars(imp, title, path):
    plt = _plt()
    imp = imp[imp.decision != "(all, additive)"].sort_values("unique_share", ascending=True)
    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(imp) + 1))
    y = np.arange(len(imp))
    ax.barh(y, 100 * imp.unique_share.clip(lower=0), color=BLUE, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(imp.decision, fontsize=8)
    ax.set_xlabel("% of variance uniquely explained")
    for yi, v in zip(y, imp.unique_share):
        ax.text(100 * max(v, 0) + 0.5, yi, f"{100 * v:.1f}%", va="center", fontsize=7, color=INK)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    return _save(fig, path)


def _default_mask_fn(default_uid):
    if default_uid is None:
        return None
    return lambda d: (d["universe"] == default_uid).to_numpy()


def roi_figures(spec, a, r, factors, imp, sh, default_uid, figs_dir):
    out = []
    base = os.path.join(figs_dir, a.name)
    if not factors:
        return out
    out.append((f"{a.name}: specification curve (Cohen's dz, {a.contrast[0]} - {a.contrast[1]})",
                spec_curve(r, "dz", "dz_ci_low", "dz_ci_high", factors, f"{a.name}: effect size per specification",
                           "Cohen's dz", _default_mask_fn(default_uid), base + "_01_spec_curve.png")))
    out.append((f"{a.name}: p values by decision point",
                p_histograms(r, "p", factors, a.alpha, f"{a.name}: p-value histograms per option",
                             base + "_02_p_histograms.png")))
    if len(sh):
        out.append((f"{a.name}: share of significant specifications",
                    share_bars(sh, f"{a.name}: significant specifications per option", base + "_03_share.png")))
    if len(imp):
        out.append((f"{a.name}: decision importance",
                    importance_bars(imp, f"{a.name}: variance of dz explained by each decision",
                                    base + "_04_importance.png")))
    return out


def cluster_figures(spec, a, c, factors, imp, sh, default_uid, figs_dir):
    out = []
    base = os.path.join(figs_dir, a.name + "_cluster")
    c = c.assign(neg_log10_p=-np.log10(c.min_p.clip(lower=1e-6)))
    if factors:
        out.append((f"{a.name}: cluster tests, smallest cluster p per specification",
                    spec_curve(c, "neg_log10_p", None, None, factors, f"{a.name}: cluster-based permutation tests",
                               "-log10(smallest cluster p)", _default_mask_fn(default_uid),
                               base + "_01_spec_curve.png", zero_line=False)))
        out.append((f"{a.name}: cluster p values by decision point",
                    p_histograms(c, "min_p", factors, a.alpha, f"{a.name}: smallest cluster p per option",
                                 base + "_02_p_histograms.png")))
    if len(sh):
        out.append((f"{a.name}: share of cluster tests with a significant cluster",
                    share_bars(sh, f"{a.name}: cluster tests significant per option", base + "_03_share.png")))
    if len(imp):
        out.append((f"{a.name}: decision importance (cluster tests)",
                    importance_bars(imp, f"{a.name}: variance of -log10(p) explained", base + "_04_importance.png")))
    return out


def grand_average_figures(spec, a, subjects, default_uid, figs_dir):
    """Grand averages of the two contrast conditions in the default universe (first universe if none)."""
    from .group import _load_evoked_arrays
    from .measures import condition_key
    plt = _plt()
    uid = default_uid or spec.universes[0].uid
    copt = next(iter(a.conditions))
    conds = a.conditions[copt]
    ka, kb = condition_key(conds[a.contrast[0]]), condition_key(conds[a.contrast[1]])
    arrays, info, times = _load_evoked_arrays(spec, subjects, {ka, kb}, {uid})
    if info is None:
        return []
    subs = [s for s in subjects if (s, uid, ka) in arrays and (s, uid, kb) in arrays]
    if not subs:
        return []
    ga = {k: np.mean([arrays[(s, uid, k)] for s in subs], axis=0) for k in (ka, kb)}
    sets = a.channels or {"all EEG": list(info["ch_names"])}
    n = len(sets)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 2.8), squeeze=False, sharey=True)
    for ax, (sname, chs) in zip(axes[0], sets.items()):
        ci = [info["ch_names"].index(c) for c in chs if c in info["ch_names"]]
        for k, col, lab in ((ka, BLUE, a.contrast[0]), (kb, ORANGE, a.contrast[1])):
            ax.plot(times * 1000, 1e6 * ga[k][ci].mean(axis=0), color=col, lw=1.6, label=lab)
        for w in (a.windows or {}).values():
            ax.axvspan(w[0] * 1000, w[1] * 1000, color=GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(sname, loc="left")
        ax.set_xlabel("time (ms)")
    axes[0, 0].set_ylabel("µV")
    axes[0, 0].legend(frameon=False, fontsize=8)
    label = "default universe" if default_uid else "first universe"
    fig.suptitle(f"{a.name}: grand average ({label} {uid}, conditions '{copt}', {len(subs)} subjects; "
                 f"gray = score windows)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return [(f"{a.name}: grand average, {label}",
             _save(fig, os.path.join(figs_dir, f"{a.name}_00_grand_average.png")))]


def tree_figure(spec, path):
    """The garden of forking paths: forks (rows) and their options."""
    plt = _plt()
    forks = spec.forks
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(forks) + 1.2))
    for i, f in enumerate(forks):
        opts = list(f.options)
        for j, o in enumerate(opts):
            x = (j + 0.5) / len(opts)
            is_def = spec.default is not None and spec.default.get(f.name) == o
            ax.text(x, -i, o, ha="center", va="center", fontsize=8, color=INK,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=ORANGE if is_def else INK2,
                              lw=1.4 if is_def else 0.7))
        ax.text(-0.02, -i, f.name, ha="right", va="center", fontsize=9, color=INK)
    ax.set_xlim(-0.25, 1)
    ax.set_ylim(-len(forks) + 0.4, 0.6)
    ax.axis("off")
    ax.set_title(f"{len(spec.universes)} universes from {len(forks)} decision points"
                 + (" (orange = default universe)" if spec.default else ""), loc="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)
