"""Parse, validate and expand a multiverse specification.

Everything that can be checked without data is checked here, so that a
specification error fails in seconds instead of after hours of computation:
unknown keys, parameter types and ranges, duplicate fork names, exclusions
naming unknown forks or options, a default universe that does not exist, the
order of steps (an epoch-level step before ``epoch``), regular expressions,
contrasts naming undefined conditions, and the number of universes.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .errors import MultiverseError
from .ops import OPS, validate_op
from .schema import Param, validate_params

GLOBAL_SCHEMA = {
    "name": Param("str", "multiverse"),
    "description": Param("str", ""),
    "seed": Param("int", 0, min=0),
    "max_universes": Param("int", 256, min=1),
    "default": Param("dict", None, nullable=True,
                     doc="the canonical universe {fork: option}; highlighted in every figure"),
    "on_universe_error": Param("str", "fail", choices=["fail", "record"]),
    "on_identical_universes": Param("str", "error", choices=["error", "warn"],
                                    doc="group level: two options that give identical data for every subject"),
    "exclude": Param("list", [], doc="list of {fork: option or [options]}: combinations not run"),
    "universe": Param("list"),
    "analyses": Param("dict"),
}

SCORE_SCHEMA = {
    "kind": Param("str", choices=["mean", "peak", "adaptive_mean", "peak_latency"]),
    "polarity": Param("str", None, nullable=True, choices=["neg", "pos"]),
    "half_width": Param("number", None, nullable=True, min=0, doc="adaptive_mean: half width in s"),
}

CLUSTER_SCHEMA = {
    "windows": Param("dict", doc="{name: [tmin, tmax]}: time ranges searched"),
    "thresholds": Param("dict", doc="{name: p}: cluster-forming two-sided p threshold"),
    "n_permutations": Param("int", 1000, min=10),
    "tail": Param("int", 0, choices=[-1, 0, 1]),
    "exclude_channels": Param("list", [], item="str"),
    "decim": Param("int", 1, min=1, doc="keep every n-th sample for the test (speed; the time resolution drops)"),
}

ANALYSIS_SCHEMA = {
    "description": Param("str", ""),
    "conditions": Param("dict", doc="{name: regex} or {fork: name, options: {opt: {name: regex}}}"),
    "contrast": Param("list", item="str", length=2, doc="[a, b]: the effect is a - b"),
    "channels": Param("dict", None, nullable=True, doc="{set name: [channels]}"),
    "windows": Param("dict", None, nullable=True, doc="{name: [tmin, tmax]}"),
    "scores": Param("dict", None, nullable=True, doc="{name: {kind, polarity, half_width}}"),
    "min_trials": Param("int", 1, min=1, doc="a subject enters a test only with this many trials per condition"),
    "alpha": Param("number", 0.05, min=0, max=1),
    "cluster": Param("dict", None, nullable=True),
}

FORK_KEYS = {"fork", "options", "description"}


@dataclass
class Fork:
    name: str
    options: Dict[str, List[Tuple[Any, Dict]]]  # option -> list of (Op, params)
    description: str = ""


@dataclass
class Step:
    ops: List[Tuple[Any, Dict]]


@dataclass
class Universe:
    uid: str
    assignment: Dict[str, str]

    @property
    def label(self) -> str:
        return " | ".join(f"{k}={v}" for k, v in self.assignment.items())


@dataclass
class Analysis:
    name: str
    description: str
    conditions: Dict[str, Dict[str, str]]  # condition option -> {condition: regex}
    conditions_forked: bool
    contrast: Tuple[str, str]
    channels: Dict[str, List[str]]
    windows: Dict[str, Tuple[float, float]]
    scores: Dict[str, Dict]
    min_trials: int
    alpha: float
    cluster: Optional[Dict]


@dataclass
class Spec:
    raw: Dict[str, Any]
    params: Dict[str, Any]
    nodes: List[Any]  # Step | Fork
    forks: List[Fork]
    universes: List[Universe]
    analyses: Dict[str, Analysis]
    default: Optional[Dict[str, str]]
    hash: str = ""

    @property
    def fork_names(self) -> List[str]:
        return [f.name for f in self.forks]

    @property
    def seed(self) -> int:
        return self.params["seed"]

    def universe_by_assignment(self, assignment: Dict[str, str]) -> Optional[Universe]:
        for u in self.universes:
            if u.assignment == assignment:
                return u
        return None

    @property
    def default_uid(self) -> Optional[str]:
        if self.default is None:
            return None
        u = self.universe_by_assignment(self.default)
        return u.uid if u else None

    def universes_table(self):
        import pandas as pd
        rows = []
        for u in self.universes:
            row = {"universe": u.uid}
            row.update(u.assignment)
            row["is_default"] = u.uid == self.default_uid
            rows.append(row)
        return pd.DataFrame(rows, columns=["universe"] + self.fork_names + ["is_default"])


def _steps(value, where) -> List[Tuple[Any, Dict]]:
    """An option or a plain node: one op mapping, a list of op mappings, or [] (skip)."""
    if value is None:
        return []
    if isinstance(value, dict):
        return [validate_op(value, where)]
    if isinstance(value, list):
        return [validate_op(v, f"{where}[{i}]") for i, v in enumerate(value)]
    raise MultiverseError(f"{where}: expected a step, a list of steps or [], got {value!r}.")


def _parse_universe(nodes_raw) -> Tuple[List[Any], List[Fork]]:
    if not isinstance(nodes_raw, list) or not nodes_raw:
        raise MultiverseError("universe: must be a non-empty list of steps and forks.")
    nodes, forks, seen = [], [], set()
    for i, node in enumerate(nodes_raw):
        where = f"universe[{i}]"
        if isinstance(node, dict) and "fork" in node:
            extra = set(node) - FORK_KEYS
            if extra:
                raise MultiverseError(f"{where}: unknown key(s) {sorted(extra)} in fork (allowed: {sorted(FORK_KEYS)}).")
            name = node["fork"]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                raise MultiverseError(f"{where}: fork name must be an identifier (letters, digits, _), got {name!r}.")
            if name in seen:
                raise MultiverseError(f"{where}: fork name {name!r} used twice.")
            seen.add(name)
            opts = node.get("options")
            if not isinstance(opts, dict) or len(opts) < 2:
                raise MultiverseError(f"{where} (fork {name}): 'options' must map at least two option names to steps.")
            options = {}
            for oname, oval in opts.items():
                oname = str(oname)
                if not re.fullmatch(r"[A-Za-z0-9_.+-]+", oname):
                    raise MultiverseError(f"{where} (fork {name}): option name {oname!r} may only use letters, digits, _ . + -.")
                options[oname] = _steps(oval, f"{where} (fork {name}, option {oname})")
            f = Fork(name, options, node.get("description", ""))
            nodes.append(f)
            forks.append(f)
        else:
            nodes.append(Step(_steps(node, where)))
    if not forks:
        raise MultiverseError("universe: no fork; a multiverse needs at least one decision point.")
    return nodes, forks


def _check_order(nodes, assignment, where_label):
    kind = "raw"
    for node in nodes:
        ops = node.ops if isinstance(node, Step) else node.options[assignment[node.name]]
        for op, _ in ops:
            if op.requires == "raw" and kind == "epochs":
                raise MultiverseError(
                    f"universe {where_label}: op '{op.name}' needs continuous data but comes after 'epoch'."
                )
            if op.requires == "epochs" and kind == "raw":
                raise MultiverseError(
                    f"universe {where_label}: op '{op.name}' needs epochs but comes before 'epoch'."
                )
            kind = op.produces if op.produces == "epochs" else kind
    if kind != "epochs":
        raise MultiverseError(f"universe {where_label}: never reaches an 'epoch' step; analyses need epochs.")


def _parse_excludes(excludes, forks):
    fmap = {f.name: f for f in forks}
    out = []
    for i, ex in enumerate(excludes):
        if not isinstance(ex, dict) or not ex:
            raise MultiverseError(f"exclude[{i}]: must be a non-empty mapping {{fork: option}}.")
        rule = {}
        for k, v in ex.items():
            if k not in fmap:
                raise MultiverseError(f"exclude[{i}]: unknown fork {k!r}. Forks: {list(fmap)}.")
            vals = [str(x) for x in (v if isinstance(v, list) else [v])]
            for x in vals:
                if x not in fmap[k].options:
                    raise MultiverseError(f"exclude[{i}]: fork {k!r} has no option {x!r}. Options: {list(fmap[k].options)}.")
            rule[k] = set(vals)
        out.append(rule)
    return out


def _excluded(assignment, rules):
    return any(all(assignment.get(k) in v for k, v in r.items()) for r in rules)


def _named_windows(d, where):
    out = {}
    for name, w in (d or {}).items():
        if (not isinstance(w, (list, tuple)) or len(w) != 2 or not all(isinstance(x, (int, float)) for x in w)
                or w[0] >= w[1]):
            raise MultiverseError(f"{where}: window {name!r} must be [tmin, tmax] with tmin < tmax, got {w!r}.")
        out[str(name)] = (float(w[0]), float(w[1]))
    return out


def _parse_conditions(c, where):
    def check_map(m, w):
        if not isinstance(m, dict) or not m:
            raise MultiverseError(f"{w}: conditions must map names to regular expressions.")
        out = {}
        for k, rx in m.items():
            if not isinstance(rx, str):
                raise MultiverseError(f"{w}: condition {k!r} must be a regular expression string.")
            try:
                re.compile(rx)
            except re.error as e:
                raise MultiverseError(f"{w}: condition {k!r}: invalid regular expression {rx!r}: {e}")
            out[str(k)] = rx
        return out

    if "fork" in c:
        extra = set(c) - FORK_KEYS
        if extra:
            raise MultiverseError(f"{where}: unknown key(s) {sorted(extra)}.")
        opts = c.get("options")
        if not isinstance(opts, dict) or len(opts) < 2:
            raise MultiverseError(f"{where}: a conditions fork needs at least two options.")
        return {str(o): check_map(m, f"{where} option {o}") for o, m in opts.items()}, True
    return {"all": check_map(c, where)}, False


def _parse_analysis(name, raw):
    where = f"analyses.{name}"
    p = validate_params(raw, ANALYSIS_SCHEMA, where)
    conds, forked = _parse_conditions(p["conditions"], f"{where}.conditions")
    a, b = p["contrast"]
    for o, m in conds.items():
        for c in (a, b):
            if c not in m:
                raise MultiverseError(f"{where}: contrast condition {c!r} not defined in conditions option {o!r}.")
    has_roi = any(p[k] is not None for k in ("channels", "windows", "scores"))
    if has_roi and not all(p[k] for k in ("channels", "windows", "scores")):
        raise MultiverseError(f"{where}: channels, windows and scores go together (give all three or none).")
    if not has_roi and p["cluster"] is None:
        raise MultiverseError(f"{where}: give channels/windows/scores, a cluster block, or both.")
    channels = {}
    for k, v in (p["channels"] or {}).items():
        if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
            raise MultiverseError(f"{where}.channels.{k}: must be a non-empty list of channel names.")
        channels[str(k)] = v
    windows = _named_windows(p["windows"], f"{where}.windows")
    scores = {}
    for k, v in (p["scores"] or {}).items():
        s = validate_params(v, SCORE_SCHEMA, f"{where}.scores.{k}")
        if s["kind"] in ("peak", "adaptive_mean", "peak_latency") and s["polarity"] is None:
            raise MultiverseError(f"{where}.scores.{k}: kind {s['kind']} needs polarity: neg or pos.")
        if s["kind"] == "adaptive_mean" and not s["half_width"]:
            raise MultiverseError(f"{where}.scores.{k}: adaptive_mean needs half_width (s).")
        if s["kind"] != "adaptive_mean" and s["half_width"] is not None:
            raise MultiverseError(f"{where}.scores.{k}: half_width only applies to adaptive_mean.")
        scores[str(k)] = s
    cluster = None
    if p["cluster"] is not None:
        cluster = validate_params(p["cluster"], CLUSTER_SCHEMA, f"{where}.cluster")
        cluster["windows"] = _named_windows(cluster["windows"], f"{where}.cluster.windows")
        th = {}
        for k, v in cluster["thresholds"].items():
            if not isinstance(v, (int, float)) or not 0 < v < 1:
                raise MultiverseError(f"{where}.cluster.thresholds.{k}: must be a p value in (0, 1), got {v!r}.")
            th[str(k)] = float(v)
        if not th or not cluster["windows"]:
            raise MultiverseError(f"{where}.cluster: give at least one window and one threshold.")
        cluster["thresholds"] = th
    return Analysis(name, p["description"], conds, forked, (a, b), channels, windows, scores,
                    p["min_trials"], p["alpha"], cluster)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def load_spec(source) -> Spec:
    """Parse and fully validate a specification (YAML text, a path, or a dict)."""
    import os
    import yaml

    if isinstance(source, dict):
        raw = source
    else:
        text = source
        if isinstance(source, str) and "\n" not in source and os.path.exists(source):
            with open(source) as f:
                text = f.read()
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise MultiverseError(f"the specification is not valid YAML: {e}")
    if isinstance(raw, dict) and set(raw) == {"multiverse"}:
        raw = raw["multiverse"]
    if not isinstance(raw, dict):
        raise MultiverseError("the specification must be a mapping (optionally under a top-level 'multiverse' key).")
    params = validate_params(raw, GLOBAL_SCHEMA, "multiverse")
    nodes, forks = _parse_universe(params["universe"])
    rules = _parse_excludes(params["exclude"], forks)

    universes = []
    for combo in itertools.product(*[list(f.options) for f in forks]):
        assignment = dict(zip([f.name for f in forks], combo))
        if _excluded(assignment, rules):
            continue
        universes.append(assignment)
    if not universes:
        raise MultiverseError("exclude removes every universe.")
    if len(universes) > params["max_universes"]:
        raise MultiverseError(
            f"{len(universes)} universes > max_universes={params['max_universes']}. "
            f"Drop options, add exclusions, or raise max_universes."
        )
    width = max(3, len(str(len(universes))))
    universes = [Universe(f"u{i + 1:0{width}d}", a) for i, a in enumerate(universes)]
    for u in universes:
        _check_order(nodes, u.assignment, u.uid)

    default = params["default"]
    if default is not None:
        default = {str(k): str(v) for k, v in default.items()}
        if set(default) != {f.name for f in forks}:
            raise MultiverseError(f"default: must give one option for every fork {[f.name for f in forks]}, got {sorted(default)}.")
        if not any(u.assignment == default for u in universes):
            raise MultiverseError(f"default: {default} is not one of the universes (unknown option or excluded).")
        default = {f.name: default[f.name] for f in forks}

    if not isinstance(params["analyses"], dict) or not params["analyses"]:
        raise MultiverseError("analyses: give at least one analysis.")
    analyses = {}
    for name, a in params["analyses"].items():
        if not re.fullmatch(r"[A-Za-z0-9_]+", str(name)):
            raise MultiverseError(f"analyses: name {name!r} may only use letters, digits and _.")
        analyses[str(name)] = _parse_analysis(str(name), a)

    spec = Spec(raw=raw, params=params, nodes=nodes, forks=forks, universes=universes,
                analyses=analyses, default=default)
    spec.hash = hashlib.sha256(_canonical(raw).encode()).hexdigest()[:16]
    return spec


def viable_prefixes(spec: Spec):
    """Set of fork-assignment prefixes (as tuples) that lead to at least one universe."""
    out = set()
    names = spec.fork_names
    for u in spec.universes:
        vals = [u.assignment[n] for n in names]
        for k in range(len(vals) + 1):
            out.add(tuple(vals[:k]))
    return out
