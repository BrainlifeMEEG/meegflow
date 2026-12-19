"""Tests of meegflow.multiverse: grammar, executor, measures and group statistics."""

import os
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from meegflow.multiverse import MultiverseError, load_spec, run_group, run_subject
from meegflow.multiverse.spec import viable_prefixes
from specs import SMALL
from synth import make_raw


def _spec_dict():
    return yaml.safe_load(SMALL)


def _with(mutate):
    d = _spec_dict()
    mutate(d["multiverse"])
    return d


# ---------------------------------------------------------------- grammar

def test_expansion_and_default():
    spec = load_spec(SMALL)
    assert len(spec.universes) == 4
    assert spec.fork_names == ["hp", "base"]
    assert spec.default_uid in {u.uid for u in spec.universes}
    table = spec.universes_table()
    assert table.is_default.sum() == 1
    assert table.loc[table.is_default, "hp"].item() == "0.1"
    assert len(spec.hash) == 16


def test_spec_hash_is_stable_and_sensitive():
    a, b = load_spec(SMALL), load_spec(SMALL)
    assert a.hash == b.hash
    c = load_spec(_with(lambda m: m.update(seed=2)))
    assert c.hash != a.hash


def test_exclude():
    spec = load_spec(_with(lambda m: m.update(exclude=[{"hp": "1", "base": "pre100"}])))
    assert len(spec.universes) == 3
    spec = load_spec(_with(lambda m: m.update(exclude=[{"hp": ["0.1", "1"], "base": "pre100"}])))
    assert len(spec.universes) == 2


@pytest.mark.parametrize("mutate, message", [
    (lambda m: m["universe"][1]["options"]["0.1"].update(lowpass=30), "lowpass"),
    (lambda m: m["universe"][1]["options"]["0.1"].update(op="filtre"), "filtre"),
    (lambda m: m["universe"][1]["options"]["0.1"].update(l_freq="low"), "l_freq"),
    (lambda m: m["universe"][1]["options"]["0.1"].update(l_freq=None, h_freq=None), "filter"),
    (lambda m: m.update(max_universes=3), "max_universes"),
    (lambda m: m.update(exclude=[{"hp": "2"}]), "no option"),
    (lambda m: m.update(exclude=[{"hpf": "1"}]), "unknown fork"),
    (lambda m: m.update(exclude=[{"hp": ["0.1", "1"]}]), "every universe"),
    (lambda m: m.update(default={"hp": "0.5", "base": "pre200"}), "default"),
    (lambda m: m.update(colour="blue"), "colour"),
    (lambda m: m["analyses"]["N1"].update(contrast=["manmade", "urban"]), "urban"),
    (lambda m: m["analyses"]["N1"]["scores"]["mean"].update(kind="median"), "median"),
    (lambda m: m["analyses"]["N1"]["windows"].update(late=[0.5, 0.4]), "late"),
    # baseline before epoching: order check
    (lambda m: m["universe"].insert(1, {"op": "baseline", "window": [-0.2, 0]}), "baseline"),
])
def test_invalid_specs_are_rejected(mutate, message):
    with pytest.raises(MultiverseError, match=re.escape(message)):
        load_spec(_with(mutate))


def test_duplicate_fork_names_rejected():
    def dup(m):
        m["universe"].append({"fork": "hp", "options": {"a": [], "b": []}})
    with pytest.raises(MultiverseError, match="hp"):
        load_spec(_with(dup))


def test_viable_prefixes_share_steps():
    spec = load_spec(SMALL)
    pre = viable_prefixes(spec)
    assert pre  # every universe has a path


# ---------------------------------------------------------------- executor

@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """Four synthetic subjects with an occipital N1 effect for category 1."""
    root = tmp_path_factory.mktemp("mv")
    spec = load_spec(SMALL)
    dirs = []
    for s in range(4):
        d = str(root / f"sub{s}")
        run_subject(spec, make_raw(seed=s, effect_uv=3.0, n_trials=160), f"sub{s}", d, log=None)
        dirs.append(d)
    res = run_group(spec, dirs, str(root / "group"), str(root / "figs"), log=None)
    return spec, dirs, root, res


def test_subject_outputs(small_run):
    spec, dirs, root, _ = small_run
    for name in ["scores.tsv", "trials.tsv", "leaves.tsv", "steps.tsv", "universes.tsv",
                 "evokeds-ave.fif", "subject.json"]:
        assert os.path.isfile(os.path.join(dirs[0], name)), name
    leaves = pd.read_csv(os.path.join(dirs[0], "leaves.tsv"), sep="\t")
    assert len(leaves) == len(spec.universes)
    assert (leaves.status == "ok").all()
    scores = pd.read_csv(os.path.join(dirs[0], "scores.tsv"), sep="\t")
    # N1: 4 universes x 2 conditions x 2 channel sets x 2 windows x 3 scores
    assert (scores.analysis == "N1").sum() == 4 * 2 * 2 * 2 * 3


def test_shared_prefixes_run_once(small_run):
    _, dirs, _, _ = small_run
    steps = pd.read_csv(os.path.join(dirs[0], "steps.tsv"), sep="\t")
    counts = steps.op.value_counts()
    assert counts["filter"] == 2       # one per hp option, not per universe
    assert counts["epoch"] == 2
    assert counts["baseline"] == 4
    assert counts["set_channel_types"] == 1


def test_planted_effect_found_where_planted(small_run):
    _, _, _, res = small_run
    roi = res["roi"]
    occ = roi[(roi.channels == "occipital") & (roi.window == "n1")]
    early = roi[(roi.window == "early")]
    assert occ.significant.astype(bool).all()
    assert (occ.mean_diff < 0).all()
    assert early.significant.astype(bool).mean() < 0.5


def test_group_outputs(small_run):
    _, _, root, res = small_run
    for name in ["results_roi.tsv", "results_cluster.tsv", "summary.tsv", "decision_importance.tsv",
                 "share_significant.tsv", "identical_options.tsv", "subjects.tsv", "universes.tsv",
                 "failed_universes.tsv"]:
        assert os.path.isfile(root / "group" / name), name
    cl = res["cluster"]
    assert len(cl) == 4 * 2  # universes x condition options
    assert cl.min_p.between(0, 1).all()
    for f in res["figures"]:
        assert os.path.isfile(f[1] if isinstance(f, tuple) else f)


def test_group_rejects_mixed_specs(small_run, tmp_path):
    _, dirs, _, _ = small_run
    other = load_spec(_with(lambda m: m.update(seed=7)))
    with pytest.raises(MultiverseError, match="spec"):
        run_group(other, dirs, str(tmp_path / "g"), str(tmp_path / "f"), log=None)


def test_group_rejects_duplicate_subjects(small_run, tmp_path):
    spec, dirs, _, _ = small_run
    with pytest.raises(MultiverseError, match="sub0"):
        run_group(spec, [dirs[0], dirs[0], dirs[1]], str(tmp_path / "g"), str(tmp_path / "f"), log=None)


IDENTICAL = """
multiverse:
  seed: 1
  on_identical_universes: error
  universe:
    - op: set_channel_types
      mapping: {VEOG: eog, HEOG: eog, IO1: eog, IO2: eog, Afp9: eog, Afp10: eog}
    - op: drop_channels
      names: [M1, M2]
    - op: epoch
      tmin: -0.2
      tmax: 0.5
      event_regex: '^\\d{4}$'
    - op: baseline
      window: [-0.2, 0]
    - fork: reject
      options:
        none: []
        huge: {op: reject_epochs, eeg_ptp: 1.0}
  analyses:
    N1:
      conditions: {a: '^1', b: '^2'}
      contrast: [a, b]
      channels: {occ: [O1, O2]}
      windows: {n1: [0.15, 0.2]}
      scores: {mean: {kind: mean}}
"""


def test_identical_options_detected(tmp_path):
    spec = load_spec(IDENTICAL)
    dirs = []
    for s in range(3):
        d = str(tmp_path / f"s{s}")
        run_subject(spec, make_raw(seed=s, n_trials=60), f"s{s}", d, log=None)
        dirs.append(d)
    with pytest.raises(MultiverseError, match="reject"):
        run_group(spec, dirs, str(tmp_path / "g"), str(tmp_path / "f"), log=None)
    warn = load_spec(IDENTICAL.replace("on_identical_universes: error", "on_identical_universes: warn"))
    # a different spec hash: re-run the subjects
    dirs2 = []
    for s in range(3):
        d = str(tmp_path / f"w{s}")
        run_subject(warn, make_raw(seed=s, n_trials=60), f"s{s}", d, log=None)
        dirs2.append(d)
    res = run_group(warn, dirs2, str(tmp_path / "g2"), str(tmp_path / "f2"), log=None)
    ident = res["identical"]
    assert len(ident) == 1 and ident.fork.item() == "reject"


def test_unknown_channel_fails_before_processing(tmp_path):
    d = _with(lambda m: m["analyses"]["N1"]["channels"].update(occipital=["O1", "Oz", "O9"]))
    spec = load_spec(d)
    with pytest.raises(MultiverseError, match="O9"):
        run_subject(spec, make_raw(seed=0, n_trials=40), "s0", str(tmp_path / "s0"), log=None)


def test_condition_matching_no_event_fails(tmp_path):
    d = _with(lambda m: m["analyses"]["N1"]["conditions"].update(natural="^3"))
    spec = load_spec(d)
    with pytest.raises(MultiverseError, match=re.escape("^3")):
        run_subject(spec, make_raw(seed=0, n_trials=40), "s0", str(tmp_path / "s0"), log=None)


def test_failing_universe_recorded_or_fatal(tmp_path):
    def mutate(m):
        m["universe"].append({"fork": "rej", "options": {
            "none": [], "all": {"op": "reject_epochs", "eeg_ptp": 1e-9}}})
        m["default"]["rej"] = "none"
    d = _with(mutate)
    spec = load_spec(d)
    with pytest.raises(MultiverseError):
        run_subject(spec, make_raw(seed=0, n_trials=40), "s0", str(tmp_path / "a"), log=None)
    d["multiverse"]["on_universe_error"] = "record"
    spec = load_spec(d)
    run_subject(spec, make_raw(seed=0, n_trials=40), "s0", str(tmp_path / "b"), log=None)
    leaves = pd.read_csv(tmp_path / "b" / "leaves.tsv", sep="\t")
    assert (leaves.status == "failed").sum() == 4
    assert (leaves.status == "ok").sum() == 4


def test_seed_determinism(tmp_path):
    d = _with(lambda m: m["universe"].insert(4, {"op": "ica", "method": "fastica", "n_components": 10,
                                                 "eog_channels": ["VEOG", "HEOG"]}))
    d["multiverse"]["universe"] = [x for x in d["multiverse"]["universe"]
                                   if not (isinstance(x, dict) and x.get("fork") == "base")]
    d["multiverse"]["universe"].append({"op": "baseline", "window": [-0.2, 0]})
    d["multiverse"].pop("default")
    d["multiverse"]["analyses"].pop("hits")
    spec = load_spec(d)
    out = []
    for k in "ab":
        run_subject(spec, make_raw(seed=0, n_trials=60), "s0", str(tmp_path / k), log=None)
        out.append(pd.read_csv(tmp_path / k / "leaves.tsv", sep="\t").data_hash.tolist())
    assert out[0] == out[1]


def test_event_regex_capture_group(tmp_path):
    """Prefixed marker names (e.g. BrainVision 'Stimulus/S1129') map to the code via a capture group."""
    def mutate(m):
        m["universe"][4]["event_regex"] = "^Stimulus/S?(\\d{4})$"
    spec = load_spec(_with(mutate))
    raw = make_raw(seed=0, n_trials=60, prefix="Stimulus/S", extra_markers=True)
    run_subject(spec, raw, "s0", str(tmp_path / "a"), log=None)
    trials = pd.read_csv(tmp_path / "a" / "trials.tsv", sep="\t")
    plain = load_spec(SMALL)
    run_subject(plain, make_raw(seed=0, n_trials=60), "s0", str(tmp_path / "b"), log=None)
    trials_b = pd.read_csv(tmp_path / "b" / "trials.tsv", sep="\t")
    assert trials.n_trials.tolist() == trials_b.n_trials.tolist()
    # without the group the prefixed names no longer match the conditions
    with pytest.raises(MultiverseError, match="matches none"):
        spec2 = load_spec(_with(lambda m: m["universe"][4].update(event_regex="^Stimulus/")))
        run_subject(spec2, make_raw(seed=0, n_trials=60, prefix="Stimulus/S", extra_markers=True),
                    "s0", str(tmp_path / "c"), log=None)


def test_group_analysis_subset(small_run, tmp_path):
    spec, dirs, _, _ = small_run
    res = run_group(spec, dirs, str(tmp_path / "g"), str(tmp_path / "f"), log=None, analyses=["N1"])
    assert set(res["summary"].analysis) == {"N1"}
    assert len(res["cluster"]) == 0
    with pytest.raises(MultiverseError, match="H9"):
        run_group(spec, dirs, str(tmp_path / "g2"), str(tmp_path / "f2"), log=None, analyses=["H9"])


def test_cluster_decim(tmp_path):
    d = _with(lambda m: m["analyses"]["hits"]["cluster"].update(decim=2))
    spec = load_spec(d)
    assert spec.analyses["hits"].cluster["decim"] == 2


def test_detect_bad_channels_finds_noisy_channel_only():
    from meegflow.multiverse.ops import OPS, Context, State
    from meegflow.multiverse.schema import validate_params
    raw = make_raw(seed=3, n_trials=120, bad_channels=["T7"], blink_rate=0.3)
    raw.set_channel_types({c: "eog" for c in ["VEOG", "HEOG", "IO1", "IO2", "Afp9", "Afp10"]})
    raw.filter(0.1, None, verbose="error")
    op = OPS["detect_bad_channels"]
    params = validate_params({"exclude": ["POz"]}, op.schema, "test")
    st = State(raw=raw)
    out = op.func(st, params, Context(seed=0, n_jobs=1))
    assert out["bads"] == ["T7"]
