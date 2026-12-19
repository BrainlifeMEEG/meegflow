"""Combine subject results into multiverse statistics.

For every specification (universe x condition definition x channel set x
window x score) the contrast ``a - b`` is tested across subjects with a
paired t-test (effect size: Cohen's dz). Cluster blocks run a sensor x time
cluster-based permutation test (Maris & Oostenveld, 2007) per universe x
condition definition x window x cluster-forming threshold.

The multiverse is then summarized as in Clayson (2024): the share of
significant specifications per option of every decision point, p-value
histograms per option, a specification curve (Simonsohn et al., 2020) and the
share of the variance of the effect size that each decision point explains.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .errors import MultiverseError
from .measures import condition_key
from .spec import Spec


def load_subject_dirs(spec: Spec, dirs: List[str]) -> Dict[str, dict]:
    subjects = {}
    for d in dirs:
        meta_f = os.path.join(d, "subject.json")
        if not os.path.exists(meta_f):
            raise MultiverseError(f"{d}: no subject.json; not the output of a multiverse subject run.")
        with open(meta_f) as f:
            meta = json.load(f)
        if meta["spec_hash"] != spec.hash:
            raise MultiverseError(
                f"{d} (subject {meta['subject']}) was computed with another specification "
                f"(hash {meta['spec_hash']}, this one is {spec.hash}). Rerun it or use the same YAML."
            )
        sub = str(meta["subject"])
        if sub in subjects:
            raise MultiverseError(f"subject {sub!r} appears twice among the inputs ({subjects[sub]['dir']} and {d}).")
        subjects[sub] = {"dir": d, "meta": meta,
                         "leaves": pd.read_csv(os.path.join(d, "leaves.tsv"), sep="\t", dtype={"data_hash": str}),
                         "trials": pd.read_csv(os.path.join(d, "trials.tsv"), sep="\t")}
    if not subjects:
        raise MultiverseError("no subject results given.")
    return subjects


def identical_options(spec: Spec, subjects: Dict[str, dict]) -> pd.DataFrame:
    """Fork option pairs that give identical data in every subject (a no-op choice)."""
    rows = []
    uid = {tuple(sorted(u.assignment.items())): u.uid for u in spec.universes}
    hashes = {s: d["leaves"].set_index("universe")["data_hash"].to_dict() for s, d in subjects.items()}
    for f in spec.forks:
        opts = list(f.options)
        for i in range(len(opts)):
            for j in range(i + 1, len(opts)):
                pairs = []
                for u in spec.universes:
                    if u.assignment[f.name] != opts[i]:
                        continue
                    other = dict(u.assignment, **{f.name: opts[j]})
                    v = uid.get(tuple(sorted(other.items())))
                    if v:
                        pairs.append((u.uid, v))
                if not pairs:
                    continue
                same = all(
                    isinstance(h.get(a), str) and h.get(a) == h.get(b)
                    for h in hashes.values() for a, b in pairs
                )
                if same:
                    rows.append({"fork": f.name, "option_a": opts[i], "option_b": opts[j], "n_pairs": len(pairs)})
    return pd.DataFrame(rows, columns=["fork", "option_a", "option_b", "n_pairs"])


def roi_stats(spec: Spec, subjects: Dict[str, dict]) -> pd.DataFrame:
    frames = []
    for s, d in subjects.items():
        df = pd.read_csv(os.path.join(d["dir"], "scores.tsv"), sep="\t")
        df["subject"] = s
        frames.append(df)
    scores = pd.concat(frames, ignore_index=True)
    out = []
    keys = ["universe", "conditions", "channels", "window", "score"]
    for a in spec.analyses.values():
        if not a.scores:
            continue
        sa = scores[scores.analysis == a.name]
        ca, cb = a.contrast
        wide_v = sa.pivot_table(index=keys + ["subject"], columns="condition", values="value", aggfunc="first")
        wide_n = sa.pivot_table(index=keys + ["subject"], columns="condition", values="n_trials", aggfunc="first")
        ok = (wide_n[ca] >= a.min_trials) & (wide_n[cb] >= a.min_trials)
        diff = (wide_v[ca] - wide_v[cb])[ok].dropna()
        g = diff.groupby(level=keys)
        n = g.size()
        mean = g.mean()
        sd = g.std(ddof=1)
        res = pd.DataFrame({"n_subjects": n, "mean_diff": mean, "sd_diff": sd})
        res["t"] = res.mean_diff / (res.sd_diff / np.sqrt(res.n_subjects))
        res["p"] = 2 * stats.t.sf(np.abs(res.t), res.n_subjects - 1)
        res["dz"] = res.mean_diff / res.sd_diff
        tcrit = stats.t.ppf(1 - a.alpha / 2, res.n_subjects - 1)
        half = tcrit * res.sd_diff / np.sqrt(res.n_subjects)
        res["ci_low"], res["ci_high"] = res.mean_diff - half, res.mean_diff + half
        res["dz_ci_low"], res["dz_ci_high"] = res.ci_low / res.sd_diff, res.ci_high / res.sd_diff
        res["significant"] = (res.p < a.alpha).astype(object)
        res.loc[res.n_subjects < 2, ["t", "p", "dz", "significant"]] = np.nan
        res = res.reset_index()
        res.insert(0, "analysis", a.name)
        res["score_kind"] = res.score.map({k: v["kind"] for k, v in a.scores.items()})
        out.append(res)
    if not out:
        return pd.DataFrame()
    res = pd.concat(out, ignore_index=True)
    return _add_assignments(spec, res)


def _add_assignments(spec, res):
    ut = spec.universes_table()
    return res.merge(ut, on="universe", how="left")


def _load_evoked_arrays(spec, subjects, wanted_keys, wanted_uids=None):
    """{(subject, universe, key): (data ch x time, ch_names)}, plus one info and times."""
    import mne
    arrays, info, times = {}, None, None
    for s, d in subjects.items():
        f = os.path.join(d["dir"], "evokeds-ave.fif")
        if not os.path.exists(f):
            continue
        for ev in mne.read_evokeds(f, verbose="error"):
            uid, key = ev.comment.split("/", 1)
            if key not in wanted_keys or (wanted_uids is not None and uid not in wanted_uids):
                continue
            arrays[(s, uid, key)] = ev.data.astype(np.float32)
            if info is None:
                info, times = ev.info, ev.times
            elif ev.ch_names != info["ch_names"]:
                raise MultiverseError(f"subject {s}, universe {uid}: channel list differs from other evokeds; "
                                      f"cluster tests need the same channels everywhere (interpolate bad channels).")
    return arrays, info, times


def cluster_stats(spec: Spec, subjects: Dict[str, dict], n_jobs: int = 1,
                  log: Optional[Callable[[str], None]] = print) -> pd.DataFrame:
    import mne
    log = log or (lambda m: None)
    rows = []
    for a in spec.analyses.values():
        if not a.cluster:
            continue
        cl = a.cluster
        keys = {condition_key(rx) for conds in a.conditions.values() for rx in conds.values()}
        arrays, info, times = _load_evoked_arrays(spec, subjects, keys)
        if info is None:
            raise MultiverseError(f"analyses.{a.name}: no condition averages found for the cluster test.")
        picks = [c for c in info["ch_names"] if c not in cl["exclude_channels"]]
        pidx = [info["ch_names"].index(c) for c in picks]
        info_p = mne.pick_info(info, pidx)
        adjacency, _ = mne.channels.find_ch_adjacency(info_p, ch_type="eeg")
        counts = {s: d["trials"].set_index(["universe", "condition_key"])["n_trials"].to_dict()
                  for s, d in subjects.items()}
        n_total = len(spec.universes) * len(a.conditions) * len(cl["windows"]) * len(cl["thresholds"])
        done = 0
        for u in spec.universes:
            for copt, conds in a.conditions.items():
                ka, kb = condition_key(conds[a.contrast[0]]), condition_key(conds[a.contrast[1]])
                subs = [s for s in subjects
                        if counts[s].get((u.uid, ka), 0) >= a.min_trials and counts[s].get((u.uid, kb), 0) >= a.min_trials
                        and (s, u.uid, ka) in arrays and (s, u.uid, kb) in arrays]
                if len(subs) < 2:
                    for wname in cl["windows"]:
                        for tname in cl["thresholds"]:
                            rows.append({"analysis": a.name, "universe": u.uid, "conditions": copt,
                                         "cluster_window": wname, "cluster_threshold": tname,
                                         "n_subjects": len(subs)})
                    continue
                X_full = np.stack([arrays[(s, u.uid, ka)][pidx] - arrays[(s, u.uid, kb)][pidx] for s in subs])
                for wname, (t0, t1) in cl["windows"].items():
                    tsel = np.where((times >= t0 - 1e-9) & (times <= t1 + 1e-9))[0][::cl["decim"]]
                    if tsel.size == 0:
                        raise MultiverseError(f"analyses.{a.name}.cluster.windows.{wname}: no sample in the epoch.")
                    X = X_full[:, :, tsel].transpose(0, 2, 1)  # subjects x times x channels
                    for tname, pth in cl["thresholds"].items():
                        df = len(subs) - 1
                        thr = stats.t.ppf(1 - pth / 2, df) if cl["tail"] == 0 else stats.t.ppf(1 - pth, df)
                        if cl["tail"] == -1:
                            thr = -thr
                        T, clusters, pvals, _ = mne.stats.permutation_cluster_1samp_test(
                            X, threshold=thr, n_permutations=cl["n_permutations"], tail=cl["tail"],
                            adjacency=adjacency, seed=spec.seed, out_type="mask", n_jobs=n_jobs, verbose="error")
                        row = {"analysis": a.name, "universe": u.uid, "conditions": copt,
                               "cluster_window": wname, "cluster_threshold": tname, "n_subjects": len(subs),
                               "n_clusters": len(clusters), "min_p": float(np.min(pvals)) if len(pvals) else 1.0,
                               "max_abs_t": float(np.max(np.abs(T)))}
                        sig = [k for k, pv in enumerate(pvals) if pv < a.alpha]
                        row["n_significant"] = len(sig)
                        row["significant"] = len(sig) > 0
                        if sig:
                            k = max(sig, key=lambda k: clusters[k].sum())
                            m = clusters[k]
                            tt = times[tsel][m.any(axis=1)]
                            row.update({
                                "largest_t_start": float(tt.min()), "largest_t_end": float(tt.max()),
                                "largest_n_channels": int(m.any(axis=0).sum()),
                                "largest_sign": int(np.sign(T[m].sum())),
                                "largest_mass": float(np.abs(T[m]).sum()),
                                "largest_channels": ",".join(np.array(picks)[m.any(axis=0)]),
                            })
                        rows.append(row)
                        done += 1
                log(f"cluster {a.name}: {done}/{n_total} tests")
    if not rows:
        return pd.DataFrame()
    return _add_assignments(spec, pd.DataFrame(rows))


def decision_factors(spec: Spec, res: pd.DataFrame, kind: str) -> List[str]:
    measure_dps = ["conditions", "channels", "window", "score"] if kind == "roi" else \
        ["conditions", "cluster_window", "cluster_threshold"]
    cols = spec.fork_names + [c for c in measure_dps if c in res.columns]
    return [c for c in cols if res[c].nunique() > 1]


def importance(res: pd.DataFrame, factors: List[str], y: str) -> pd.DataFrame:
    """Share of the variance of ``y`` uniquely explained by each decision point (additive model)."""
    d = res.dropna(subset=[y])
    if len(d) < 3 or not factors:
        return pd.DataFrame(columns=["decision", "unique_share", "eta2"])
    yv = d[y].to_numpy(float)
    sst = float(((yv - yv.mean()) ** 2).sum())
    if sst == 0:
        return pd.DataFrame(columns=["decision", "unique_share", "eta2"])

    def sse(cols):
        X = [np.ones(len(d))]
        for c in cols:
            dm = pd.get_dummies(d[c].astype(str), drop_first=True).to_numpy(float)
            X.extend(dm.T)
        X = np.column_stack(X)
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        r = yv - X @ beta
        return float(r @ r)

    full = sse(factors)
    rows = []
    for f in factors:
        red = sse([c for c in factors if c != f])
        one = sse([f])
        rows.append({"decision": f, "unique_share": (red - full) / sst, "eta2": (sst - one) / sst})
    rows.append({"decision": "(all, additive)", "unique_share": (sst - full) / sst, "eta2": np.nan})
    return pd.DataFrame(rows)


def share_significant(res: pd.DataFrame, factors: List[str]) -> pd.DataFrame:
    rows = []
    d = res.dropna(subset=["significant"])
    for f in factors:
        for o, g in d.groupby(f):
            rows.append({"decision": f, "option": o, "n_specs": len(g),
                         "share_significant": float(g.significant.astype(bool).mean())})
    return pd.DataFrame(rows)


def run_group(spec: Spec, subject_dirs: List[str], out_dir: str, figs_dir: str, n_jobs: int = 1,
              log: Optional[Callable[[str], None]] = print, analyses: Optional[List[str]] = None) -> dict:
    """Compute every test, the summaries and the figures; write tables to ``out_dir``.

    ``analyses`` restricts the group step to some analyses of the specification (default: all).
    """
    import dataclasses
    from . import plots
    log = log or (lambda m: None)
    if analyses:
        unknown = [a for a in analyses if a not in spec.analyses]
        if unknown:
            raise MultiverseError(f"analyses {unknown} are not in the specification ({list(spec.analyses)}).")
        spec = dataclasses.replace(spec, analyses={k: v for k, v in spec.analyses.items() if k in analyses})
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    subjects = load_subject_dirs(spec, subject_dirs)
    log(f"group: {len(subjects)} subjects")

    ident = identical_options(spec, subjects)
    ident.to_csv(os.path.join(out_dir, "identical_options.tsv"), sep="\t", index=False)
    if len(ident) and spec.params["on_identical_universes"] == "error":
        lines = "; ".join(f"{r.fork}: {r.option_a} = {r.option_b}" for r in ident.itertuples())
        raise MultiverseError(
            f"fork option(s) with no effect on the data of any subject: {lines}. Check the parameters of these "
            f"options (or set on_identical_universes: warn if this is expected)."
        )

    sub_rows = []
    for s, d in subjects.items():
        lv = d["leaves"]
        sub_rows.append({"subject": s, "n_universes": len(lv), "n_failed": int((lv.status != "ok").sum()),
                         "steps_with_warnings": d["meta"].get("n_steps_with_warnings", 0),
                         "minutes": d["meta"].get("minutes")})
    pd.DataFrame(sub_rows).to_csv(os.path.join(out_dir, "subjects.tsv"), sep="\t", index=False)
    failed = pd.concat([d["leaves"].assign(subject=s) for s, d in subjects.items()])
    failed = failed[failed.status != "ok"]
    failed.to_csv(os.path.join(out_dir, "failed_universes.tsv"), sep="\t", index=False)

    figures = []  # (title, path)
    summary = []
    roi = roi_stats(spec, subjects)
    if len(roi):
        roi.to_csv(os.path.join(out_dir, "results_roi.tsv"), sep="\t", index=False)
    clu = cluster_stats(spec, subjects, n_jobs=n_jobs, log=log)
    if len(clu):
        clu.to_csv(os.path.join(out_dir, "results_cluster.tsv"), sep="\t", index=False)

    imp_frames, share_frames = [], []
    default_uid = spec.default_uid
    for a in spec.analyses.values():
        if len(roi) and a.scores:
            r = roi[roi.analysis == a.name]
            factors = decision_factors(spec, r, "roi")
            imp = importance(r, factors, "dz").assign(analysis=a.name, test="roi")
            sh = share_significant(r, factors).assign(analysis=a.name, test="roi")
            imp_frames.append(imp)
            share_frames.append(sh)
            valid = r.dropna(subset=["p"])
            summary.append({"analysis": a.name, "test": "roi", "n_specifications": len(r),
                            "n_tested": len(valid), "share_significant": float(valid.significant.astype(bool).mean())
                            if len(valid) else np.nan,
                            "median_dz": float(valid.dz.median()) if len(valid) else np.nan,
                            "dz_min": float(valid.dz.min()) if len(valid) else np.nan,
                            "dz_max": float(valid.dz.max()) if len(valid) else np.nan})
            figures += plots.roi_figures(spec, a, r, factors, imp, sh, default_uid, figs_dir)
        if len(clu) and a.cluster:
            c = clu[clu.analysis == a.name]
            factors = decision_factors(spec, c, "cluster")
            c2 = c.assign(neg_log10_p=-np.log10(c.min_p.clip(lower=1e-6)))
            imp = importance(c2, factors, "neg_log10_p").assign(analysis=a.name, test="cluster")
            sh = share_significant(c, factors).assign(analysis=a.name, test="cluster")
            imp_frames.append(imp)
            share_frames.append(sh)
            valid = c.dropna(subset=["min_p"])
            summary.append({"analysis": a.name, "test": "cluster", "n_specifications": len(c),
                            "n_tested": len(valid),
                            "share_significant": float(valid.significant.astype(bool).mean()) if len(valid) else np.nan})
            figures += plots.cluster_figures(spec, a, c, factors, imp, sh, default_uid, figs_dir)
        try:
            figures += plots.grand_average_figures(spec, a, subjects, default_uid, figs_dir)
        except MultiverseError:
            raise
        except Exception as e:  # a by-product: report and go on
            log(f"WARNING: grand-average figure for {a.name} failed: {type(e).__name__}: {e}")
    if imp_frames:
        pd.concat(imp_frames).to_csv(os.path.join(out_dir, "decision_importance.tsv"), sep="\t", index=False)
    if share_frames:
        pd.concat(share_frames).to_csv(os.path.join(out_dir, "share_significant.tsv"), sep="\t", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, "summary.tsv"), sep="\t", index=False)
    spec.universes_table().to_csv(os.path.join(out_dir, "universes.tsv"), sep="\t", index=False)
    return {"summary": summary, "figures": figures, "identical": ident, "subjects": pd.DataFrame(sub_rows),
            "roi": roi, "cluster": clu}
