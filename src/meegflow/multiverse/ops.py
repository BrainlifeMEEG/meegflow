"""Operations a universe is built from.

Each operation declares a strict parameter schema, what it needs (continuous
``raw`` or ``epochs``) and what it leaves behind. Parameters and defaults
follow the corresponding MNE call (``filter`` follows ``mne.io.Raw.filter``
exactly, as the single-step filter app does), so a step means the same thing
here and in a stand-alone pipeline.

An operation changes the :class:`State` in place and returns a small summary
(e.g. the bad channels found, the ICA components removed) that is written to
the subject's quality table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .errors import MultiverseError
from .schema import Param, validate_params


@dataclass
class State:
    """What flows down the tree: the data and its history."""

    raw: Any = None
    epochs: Any = None
    event_names: Optional[List[str]] = None  # every event name present before rejection

    def copy(self) -> "State":
        return State(
            raw=None if self.raw is None else self.raw.copy(),
            epochs=None if self.epochs is None else self.epochs.copy(),
            event_names=None if self.event_names is None else list(self.event_names),
        )

    @property
    def kind(self) -> str:
        return "epochs" if self.epochs is not None else "raw"


@dataclass
class Context:
    """Run-wide settings passed to every operation."""

    seed: int = 0
    n_jobs: int = 1


@dataclass
class Op:
    name: str
    schema: Dict[str, Param]
    requires: str  # 'raw', 'epochs' or 'any'
    produces: str  # 'raw', 'epochs' or 'same'
    func: Callable
    doc: str = ""
    check: Optional[Callable] = None  # extra static checks on validated params


OPS: Dict[str, Op] = {}


def register(name, schema, requires, produces, doc="", check=None):
    def deco(func):
        OPS[name] = Op(name, schema, requires, produces, func, doc or (func.__doc__ or ""), check)
        return func
    return deco


def _need_raw(state: State, op: str):
    if state.raw is None or state.epochs is not None:
        raise MultiverseError(f"op '{op}' needs continuous data, but the data are already epoched.")


def _need_epochs(state: State, op: str):
    if state.epochs is None:
        raise MultiverseError(f"op '{op}' needs epochs; put it after an 'epoch' step.")


def _check_channels_exist(inst, names, op, on_missing="error"):
    missing = [n for n in names if n not in inst.ch_names]
    if missing and on_missing == "error":
        raise MultiverseError(
            f"op '{op}': channel(s) {missing} not in the data. Fix the names in the specification "
            f"or set on_missing: ignore."
        )
    return [n for n in names if n in inst.ch_names]


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------

@register(
    "set_channel_types",
    {
        "mapping": Param("dict", doc="channel name -> MNE channel type (eeg, eog, ecg, misc, ...)"),
        "on_missing": Param("str", "error", choices=["error", "ignore"]),
    },
    "raw", "raw",
)
def _set_channel_types(state, p, ctx):
    """Set channel types (e.g. mark EOG channels)."""
    _need_raw(state, "set_channel_types")
    names = _check_channels_exist(state.raw, list(p["mapping"]), "set_channel_types", p["on_missing"])
    mapping = {n: p["mapping"][n] for n in names}
    if mapping:
        state.raw.set_channel_types(mapping, verbose="error")
    return {"n_changed": len(mapping)}


@register(
    "drop_channels",
    {
        "names": Param("list", item="str"),
        "on_missing": Param("str", "error", choices=["error", "ignore"]),
    },
    "raw", "raw",
)
def _drop_channels(state, p, ctx):
    """Drop channels from the continuous data."""
    _need_raw(state, "drop_channels")
    names = _check_channels_exist(state.raw, p["names"], "drop_channels", p["on_missing"])
    if names:
        state.raw.drop_channels(names)
    return {"dropped": names}


@register(
    "set_montage",
    {
        "montage": Param("str", doc="name of an MNE standard montage, e.g. standard_1005"),
        "match_case": Param("bool", False),
        "on_missing": Param("str", "raise", choices=["raise", "warn", "ignore"]),
    },
    "raw", "raw",
)
def _set_montage(state, p, ctx):
    """Assign standard electrode positions."""
    import mne
    _need_raw(state, "set_montage")
    mont = mne.channels.make_standard_montage(p["montage"])
    state.raw.set_montage(mont, match_case=p["match_case"], on_missing=p["on_missing"])
    return {}


# ---------------------------------------------------------------------------
# Continuous-data processing
# ---------------------------------------------------------------------------

@register(
    "resample",
    {"sfreq": Param("number", min=1)},
    "raw", "raw",
)
def _resample(state, p, ctx):
    """Resample the continuous data (events follow)."""
    _need_raw(state, "resample")
    state.raw.resample(p["sfreq"], npad="auto", n_jobs=ctx.n_jobs)
    return {}


_FILTER_SCHEMA = {
    "l_freq": Param("number", None, nullable=True, min=0),
    "h_freq": Param("number", None, nullable=True, min=0),
    "picks": Param("str", None, nullable=True, alt_kinds=("list",),
                   doc="MNE picks; null = MNE default (all data channels)"),
    "filter_length": Param("str", "auto", alt_kinds=("number",)),
    "l_trans_bandwidth": Param("str", "auto", alt_kinds=("number",)),
    "h_trans_bandwidth": Param("str", "auto", alt_kinds=("number",)),
    "method": Param("str", "fir", choices=["fir", "iir"]),
    "iir_params": Param("dict", None, nullable=True),
    "phase": Param("str", "zero", choices=["zero", "zero-double", "minimum", "minimum-half", "forward"]),
    "fir_window": Param("str", "hamming", choices=["hamming", "hann", "blackman"]),
    "fir_design": Param("str", "firwin", choices=["firwin", "firwin2"]),
}


def _filter_check(p, where):
    if p["l_freq"] is None and p["h_freq"] is None:
        raise MultiverseError(f"{where}: give l_freq and/or h_freq (both null filters nothing).")
    if p["l_freq"] is not None and p["h_freq"] is not None and p["l_freq"] >= p["h_freq"] and p["l_freq"] > 0:
        # band-stop is legal in MNE but almost always a mistake in a multiverse spec
        raise MultiverseError(f"{where}: l_freq ({p['l_freq']}) >= h_freq ({p['h_freq']}) means a band-stop; "
                              f"use the notch op for that.")


@register("filter", _FILTER_SCHEMA, "raw", "raw", check=_filter_check)
def _filter(state, p, ctx):
    """Band-pass / high-pass / low-pass filter (mne.io.Raw.filter, same defaults)."""
    _need_raw(state, "filter")
    state.raw.filter(n_jobs=ctx.n_jobs, verbose="error", **p)
    return {}


@register(
    "notch",
    {
        "freqs": Param("list", item="number"),
        "method": Param("str", "fir", choices=["fir", "iir", "spectrum_fit"]),
        "notch_widths": Param("number", None, nullable=True),
        "picks": Param("str", None, nullable=True, alt_kinds=("list",)),
    },
    "raw", "raw",
)
def _notch(state, p, ctx):
    """Notch filter (mne.io.Raw.notch_filter)."""
    _need_raw(state, "notch")
    state.raw.notch_filter(n_jobs=ctx.n_jobs, verbose="error", **p)
    return {}


def _robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad == 0:
        return np.zeros_like(x)
    return (x - med) / mad


@register(
    "detect_bad_channels",
    {
        "z_threshold": Param("number", 5.0, min=0, doc="robust z-score above which a channel is bad"),
        "max_iter": Param("int", 2, min=1),
        "measures": Param("list", ["deviation", "high_frequency", "flat"], item="str",
                          doc="deviation (robust amplitude), high_frequency (amplitude above h_split Hz relative "
                              "to below), flat"),
        "h_split": Param("number", 40.0, min=0),
        "exclude": Param("list", [], item="str", doc="channels never tested (e.g. the recording reference)"),
        "max_bads_fraction": Param("number", 0.2, min=0, max=1,
                                   doc="fail if more than this fraction of EEG channels is bad"),
    },
    "raw", "raw",
)
def _detect_bad_channels(state, p, ctx):
    """Mark EEG channels as bad: robust amplitude and high-frequency noise far from the other channels (PREP-like)."""
    import mne
    _need_raw(state, "detect_bad_channels")
    for m in p["measures"]:
        if m not in ("deviation", "high_frequency", "flat"):
            raise MultiverseError(f"detect_bad_channels: unknown measure {m!r} (deviation, high_frequency, flat).")
    raw = state.raw
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    _check_channels_exist(raw, p["exclude"], "detect_bad_channels")
    names = [raw.ch_names[i] for i in picks if raw.ch_names[i] not in p["exclude"]]
    data = raw.get_data(picks=names)

    def robust_sd(x):  # 0.7413 x interquartile range: insensitive to brief artifacts such as blinks
        q75, q25 = np.percentile(x, [75, 25], axis=-1)
        return 0.7413 * (q75 - q25)

    bads = set()
    amp = robust_sd(data)
    if "flat" in p["measures"]:
        bads |= {n for n, a, sd in zip(names, amp, data.std(axis=1)) if sd < 1e-12 or a < 1e-12}
    feats = []  # (values, two_sided)
    if "deviation" in p["measures"]:
        feats.append((np.log(np.maximum(amp, 1e-15)), True))  # too large or too small
    if "high_frequency" in p["measures"]:
        nyq = raw.info["sfreq"] / 2
        if p["h_split"] >= nyq:
            raise MultiverseError(f"detect_bad_channels: h_split {p['h_split']} Hz >= Nyquist {nyq} Hz.")
        hf = mne.filter.filter_data(data, raw.info["sfreq"], p["h_split"], None, verbose="error")
        feats.append((np.log(np.maximum(robust_sd(hf), 1e-15) / np.maximum(robust_sd(data - hf), 1e-15)),
                      False))  # only too noisy
    for f, two_sided in feats:
        keep = np.array([n not in bads for n in names])
        for _ in range(p["max_iter"]):
            z = np.zeros(len(names))
            z[keep] = _robust_z(f[keep])
            new = keep & ((np.abs(z) if two_sided else z) > p["z_threshold"])
            if not new.any():
                break
            keep &= ~new
        bads |= {n for n, k in zip(names, keep) if not k}
    bads = sorted(bads)
    if len(bads) > p["max_bads_fraction"] * len(names):
        raise MultiverseError(
            f"detect_bad_channels: {len(bads)} of {len(names)} EEG channels flagged bad "
            f"(> max_bads_fraction={p['max_bads_fraction']}); the recording or the threshold needs a look."
        )
    raw.info["bads"] = sorted(set(raw.info["bads"]) | set(bads))
    return {"bads": bads}


@register(
    "interpolate_bads",
    {"mode": Param("str", "accurate", choices=["accurate", "fast"])},
    "raw", "raw",
)
def _interpolate_bads(state, p, ctx):
    """Interpolate the channels marked bad (spherical splines) and clear the bad list."""
    _need_raw(state, "interpolate_bads")
    bads = list(state.raw.info["bads"])
    if bads:
        state.raw.interpolate_bads(reset_bads=True, mode=p["mode"], verbose="error")
    return {"interpolated": bads}


@register(
    "reference",
    {
        "ref_channels": Param("str", alt_kinds=("list",),
                              doc="'average' or a list of channel names (e.g. [M1, M2])"),
        "exclude": Param("list", [], item="str",
                         doc="with 'average': EEG channels left out of the average (they are still re-referenced)"),
    },
    "any", "same",
)
def _reference(state, p, ctx):
    """Re-reference the EEG (average of all or of a subset of EEG channels, or given channels)."""
    import mne
    inst = state.raw if state.epochs is None else state.epochs
    ref = p["ref_channels"]
    if isinstance(ref, str):
        if ref != "average":
            raise MultiverseError("reference: ref_channels must be 'average' or a list of channel names.")
        _check_channels_exist(inst, p["exclude"], "reference")
        if p["exclude"]:
            eeg = [inst.ch_names[i] for i in mne.pick_types(inst.info, eeg=True, exclude="bads")]
            ref = [c for c in eeg if c not in p["exclude"]]
    else:
        if p["exclude"]:
            raise MultiverseError("reference: 'exclude' only applies to ref_channels: average.")
        _check_channels_exist(inst, ref, "reference")
    inst.set_eeg_reference(ref, projection=False, verbose="error")
    return {"ref": ref if isinstance(ref, str) else f"{len(ref)} channels"}


@register(
    "ica",
    {
        "method": Param("str", "fastica", choices=["fastica", "infomax", "picard"]),
        "n_components": Param("number", 0.99, min=0),
        "fit_l_freq": Param("number", 1.0, nullable=True, min=0,
                            doc="fit on a copy high-passed at this frequency (null: fit on the data as is)"),
        "decim": Param("int", 3, min=1),
        "fit_reject_ptp": Param("number", None, nullable=True, min=0,
                                doc="drop 1-s segments above this EEG peak-to-peak (V) from the fit"),
        "eog_channels": Param("list", item="str", doc="channels used to find ocular components"),
        "eog_threshold": Param("number", 3.0, min=0),
        "max_eog_components": Param("int", None, nullable=True, min=1),
        "max_iter": Param("str", "auto", alt_kinds=("int",)),
    },
    "raw", "raw",
)
def _ica(state, p, ctx):
    """Remove ocular ICA components (found by correlation with the EOG channels)."""
    import mne
    _need_raw(state, "ica")
    raw = state.raw
    _check_channels_exist(raw, p["eog_channels"], "ica")
    fit_raw = raw
    hp = raw.info["highpass"] or 0.0
    if p["fit_l_freq"] is not None and hp < p["fit_l_freq"]:
        fit_raw = raw.copy().filter(p["fit_l_freq"], None, n_jobs=ctx.n_jobs, verbose="error")
    fit_params = {"extended": True} if p["method"] == "infomax" else None
    ica = mne.preprocessing.ICA(
        n_components=p["n_components"], method=p["method"], random_state=ctx.seed,
        max_iter=p["max_iter"], fit_params=fit_params,
    )
    reject = {"eeg": p["fit_reject_ptp"]} if p["fit_reject_ptp"] else None
    ica.fit(fit_raw, picks="eeg", decim=p["decim"], reject=reject, verbose="error")
    inds, scores = ica.find_bads_eog(fit_raw, ch_name=p["eog_channels"], threshold=p["eog_threshold"],
                                    verbose="error")
    if p["max_eog_components"] is not None and len(inds) > p["max_eog_components"]:
        strength = np.max(np.abs(np.atleast_2d(scores)), axis=0)
        inds = sorted(sorted(inds, key=lambda i: -strength[i])[: p["max_eog_components"]])
    ica.exclude = list(inds)
    ica.apply(raw, verbose="error")
    return {"n_ica_components": int(ica.n_components_), "eog_components": [int(i) for i in inds]}


# ---------------------------------------------------------------------------
# Epochs
# ---------------------------------------------------------------------------

def _epoch_check(p, where):
    if p["tmin"] >= p["tmax"]:
        raise MultiverseError(f"{where}: tmin must be < tmax.")
    try:
        re.compile(p["event_regex"])
    except re.error as e:
        raise MultiverseError(f"{where}: invalid event_regex {p['event_regex']!r}: {e}")


@register(
    "epoch",
    {
        "tmin": Param("number"),
        "tmax": Param("number"),
        "event_regex": Param("str", ".*", doc="only annotation descriptions matching this (re.search) become "
                                              "events; with a capture group, the event name is the first group "
                                              "(e.g. '(\\d{4})$' turns 'Stimulus/S1129' into '1129')"),
        "reject_by_annotation": Param("bool", True),
        "decim": Param("int", 1, min=1),
    },
    "raw", "epochs",
    check=lambda p, where: _epoch_check(p, where),
)
def _epoch(state, p, ctx):
    """Cut epochs around annotation onsets; no baseline (use the baseline op)."""
    import mne
    _need_raw(state, "epoch")
    try:
        rx = re.compile(p["event_regex"])
    except re.error as e:
        raise MultiverseError(f"epoch: invalid event_regex {p['event_regex']!r}: {e}")
    name_of = {}
    for d in set(state.raw.annotations.description):
        m = rx.search(d)
        if m:
            name = m.group(1) if rx.groups else d
            if not name:
                raise MultiverseError(f"epoch: event_regex {p['event_regex']!r} captures an empty name.")
            name_of[d] = name
    if not name_of:
        raise MultiverseError(f"epoch: no annotation matches event_regex {p['event_regex']!r} "
                              f"({len(set(state.raw.annotations.description))} distinct annotation descriptions).")
    names = sorted(set(name_of.values()))
    event_id = {n: i + 1 for i, n in enumerate(names)}
    events, _ = mne.events_from_annotations(
        state.raw, event_id={d: event_id[n] for d, n in name_of.items()}, verbose="error")
    state.epochs = mne.Epochs(
        state.raw, events, event_id, tmin=p["tmin"], tmax=p["tmax"], baseline=None,
        reject_by_annotation=p["reject_by_annotation"], decim=p["decim"], preload=True,
        verbose="error", event_repeated="drop",
    )
    state.event_names = list(event_id)
    state.raw = None  # free memory: nothing downstream needs the continuous data
    return {"n_epochs": len(state.epochs)}


@register(
    "baseline",
    {"window": Param("list", length=2, item="number", nullable=True,
                     doc="[start, end] in s; null start = beginning of the epoch")},
    "epochs", "epochs",
)
def _baseline(state, p, ctx):
    """Subtract the mean of a baseline window from every epoch."""
    _need_epochs(state, "baseline")
    a, b = p["window"]
    tmin, tmax = state.epochs.tmin, state.epochs.tmax
    tol = 1.0 / state.epochs.info["sfreq"]  # epoch limits are snapped to samples
    if (a is not None and a < tmin - tol) or (b is not None and b > tmax + tol):
        raise MultiverseError(f"baseline: window {p['window']} outside the epoch [{tmin:.4f}, {tmax:.4f}].")
    a = None if a is None else max(a, tmin)
    b = None if b is None else min(b, tmax)
    state.epochs.apply_baseline((a, b), verbose="error")
    return {}


@register(
    "reject_epochs",
    {
        "eeg_ptp": Param("number", None, nullable=True, min=0, doc="EEG peak-to-peak threshold in V"),
        "eog_ptp": Param("number", None, nullable=True, min=0, doc="EOG peak-to-peak threshold in V"),
        "eeg_flat": Param("number", None, nullable=True, min=0),
        "tmin": Param("number", None, nullable=True),
        "tmax": Param("number", None, nullable=True),
    },
    "epochs", "epochs",
)
def _reject_epochs(state, p, ctx):
    """Drop epochs whose peak-to-peak amplitude exceeds a threshold."""
    _need_epochs(state, "reject_epochs")
    reject = {k: v for k, v in (("eeg", p["eeg_ptp"]), ("eog", p["eog_ptp"])) if v is not None}
    flat = {"eeg": p["eeg_flat"]} if p["eeg_flat"] is not None else None
    if not reject and not flat:
        raise MultiverseError("reject_epochs: give at least one threshold (eeg_ptp, eog_ptp or eeg_flat).")
    if "eog" in reject and "eog" not in state.epochs.get_channel_types(unique=True):
        raise MultiverseError("reject_epochs: eog_ptp given but the data have no EOG channel.")
    n0 = len(state.epochs)
    ep = state.epochs
    if p["tmin"] is not None or p["tmax"] is not None:
        # restrict the rejection window (MNE reads these attributes in drop_bad)
        ep.reject_tmin = p["tmin"] if p["tmin"] is not None else ep.tmin
        ep.reject_tmax = p["tmax"] if p["tmax"] is not None else ep.tmax
    ep.drop_bad(reject=reject or None, flat=flat, verbose="error")
    return {"n_rejected": n0 - len(ep)}


@register(
    "autoreject",
    {
        "n_interpolate": Param("list", [1, 4, 8, 16], item="int"),
        "consensus": Param("list", None, nullable=True, item="number"),
        "cv": Param("int", 4, min=2),
    },
    "epochs", "epochs",
)
def _autoreject(state, p, ctx):
    """Local autoreject (Jas et al. 2017): repair or drop epochs channel by channel."""
    _need_epochs(state, "autoreject")
    try:
        from autoreject import AutoReject
    except ImportError:
        raise MultiverseError("autoreject: the autoreject package is not installed in this environment.")
    consensus = p["consensus"] if p["consensus"] is not None else np.linspace(0, 1.0, 11)
    ar = AutoReject(n_interpolate=np.array(p["n_interpolate"]), consensus=np.array(consensus),
                    cv=p["cv"], random_state=ctx.seed, n_jobs=ctx.n_jobs, verbose=False, picks="eeg")
    n0 = len(state.epochs)
    state.epochs = ar.fit_transform(state.epochs)
    return {"n_rejected": n0 - len(state.epochs)}


def validate_op(spec: Dict[str, Any], where: str):
    """Validate one ``{op: name, ...}`` node; return (Op, params)."""
    if not isinstance(spec, dict) or "op" not in spec:
        raise MultiverseError(f"{where}: a step must be a mapping with an 'op' key, got {spec!r}.")
    name = spec["op"]
    if name not in OPS:
        raise MultiverseError(f"{where}: unknown op {name!r}. Available: {sorted(OPS)}.")
    op = OPS[name]
    params = validate_params({k: v for k, v in spec.items() if k != "op"}, op.schema, f"{where} (op {name})")
    if op.check is not None:
        op.check(params, f"{where} (op {name})")
    return op, params
