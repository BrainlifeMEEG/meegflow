"""Per-universe measurements: condition averages and ROI scores.

Conditions are regular expressions (``re.search``) on event names. A score is
computed on the average of a channel set:

``mean``
    mean amplitude in the window;
``peak``
    most negative (``polarity: neg``) or most positive value in the window;
``peak_latency``
    latency of that peak (s);
``adaptive_mean``
    mean over ``peak latency +/- half_width`` (Clayson et al., 2013).

For ``mean`` and ``adaptive_mean`` the standardized measurement error (SME,
Luck et al., 2021) is the standard deviation of the single-trial scores
divided by sqrt(n); it is not defined (NaN) for peak scores.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Tuple

import numpy as np

from .errors import MultiverseError


def condition_key(regex: str) -> str:
    return "c" + hashlib.sha1(regex.encode()).hexdigest()[:10]


def all_condition_regexes(spec) -> Dict[str, str]:
    """key -> regex for every condition of every analysis option."""
    out = {}
    for a in spec.analyses.values():
        for opt in a.conditions.values():
            for rx in opt.values():
                out[condition_key(rx)] = rx
    return out


def match_events(event_names: List[str], regex: str) -> List[str]:
    rx = re.compile(regex)
    return [e for e in event_names if rx.search(e)]


def check_conditions_against_events(spec, event_names: List[str]):
    """Fail if a condition matches no event name at all (a specification error, not data)."""
    for a in spec.analyses.values():
        for opt, conds in a.conditions.items():
            for cname, rx in conds.items():
                if not match_events(event_names, rx):
                    raise MultiverseError(
                        f"analyses.{a.name}: condition {cname!r} (option {opt!r}, regex {rx!r}) matches none "
                        f"of the {len(event_names)} event names kept by the epoch step. Check the condition "
                        f"regexes against the epoch step's event_regex."
                    )


def check_channels(spec, ch_names: List[str]):
    for a in spec.analyses.values():
        for set_name, chs in a.channels.items():
            missing = [c for c in chs if c not in ch_names]
            if missing:
                raise MultiverseError(f"analyses.{a.name}.channels.{set_name}: channel(s) {missing} not in the data.")
        if a.cluster:
            missing = [c for c in a.cluster["exclude_channels"] if c not in ch_names]
            if missing:
                raise MultiverseError(f"analyses.{a.name}.cluster.exclude_channels: {missing} not in the data.")


def _window_idx(times, w) -> np.ndarray:
    idx = np.where((times >= w[0] - 1e-9) & (times <= w[1] + 1e-9))[0]
    if idx.size == 0:
        raise MultiverseError(f"window {list(w)} contains no sample of the epoch [{times[0]:.3f}, {times[-1]:.3f}] s.")
    return idx


def _peak(sig, times, idx, polarity) -> Tuple[float, float, int]:
    seg = sig[idx]
    k = int(np.argmin(seg) if polarity == "neg" else np.argmax(seg))
    return float(seg[k]), float(times[idx[k]]), int(idx[k])


def score_one(roi_evoked: np.ndarray, roi_trials: np.ndarray, times: np.ndarray, window, score: Dict):
    """Return (value, sme) for one ROI signal (volts) and one score definition."""
    idx = _window_idx(times, window)
    kind = score["kind"]
    n = roi_trials.shape[0]
    if kind == "mean":
        val = float(roi_evoked[idx].mean())
        tr = roi_trials[:, idx].mean(axis=1)
        sme = float(tr.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        return val, sme
    amp, lat, k = _peak(roi_evoked, times, idx, score["polarity"])
    if kind == "peak":
        return amp, np.nan
    if kind == "peak_latency":
        return lat, np.nan
    # adaptive mean around the peak of the average
    hw = score["half_width"]
    sel = np.where((times >= lat - hw - 1e-9) & (times <= lat + hw + 1e-9))[0]
    val = float(roi_evoked[sel].mean())
    tr = roi_trials[:, sel].mean(axis=1)
    sme = float(tr.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return val, sme


def measure_universe(spec, uid: str, epochs) -> Tuple[list, dict, dict]:
    """Compute every condition average and every ROI score of one universe.

    Returns (score rows, {condition key: Evoked}, {condition key: n trials}).
    """
    import mne

    keys = all_condition_regexes(spec)
    names = list(epochs.event_id)
    evokeds, counts, trials = {}, {}, {}
    picks = mne.pick_types(epochs.info, eeg=True, exclude=[])
    eeg_names = [epochs.ch_names[i] for i in picks]
    for key, rx in keys.items():
        sel = match_events(names, rx)
        sub = epochs[sel] if sel else None
        n = 0 if sub is None else len(sub)
        counts[key] = n
        if n:
            ev = sub.average(picks=eeg_names)
            ev.comment = f"{uid}/{key}"
            evokeds[key] = ev
            trials[key] = sub.get_data(picks=eeg_names)
    times = epochs.times
    rows = []
    for a in spec.analyses.values():
        if not a.scores:
            continue
        for copt, conds in a.conditions.items():
            for cname, rx in conds.items():
                key = condition_key(rx)
                n = counts[key]
                for set_name, chs in a.channels.items():
                    ci = [eeg_names.index(c) for c in chs]
                    if n:
                        roi_ev = evokeds[key].data[ci].mean(axis=0)
                        roi_tr = trials[key][:, ci, :].mean(axis=1)
                    for wname, w in a.windows.items():
                        for sname, s in a.scores.items():
                            if n:
                                val, sme = score_one(roi_ev, roi_tr, times, w, s)
                            else:
                                val, sme = np.nan, np.nan
                            rows.append({
                                "universe": uid, "analysis": a.name, "conditions": copt, "condition": cname,
                                "channels": set_name, "window": wname, "score": sname,
                                "value": val, "sme": sme, "n_trials": n,
                            })
    return rows, evokeds, counts
