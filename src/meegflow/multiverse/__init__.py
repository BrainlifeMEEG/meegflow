"""Multiverse analyses for MEG/EEG: one YAML specification, every defensible pipeline.

A multiverse specification has three parts (Clayson, 2024):

``universe``
    The preprocessing tree. Plain steps (``{op: filter, l_freq: 0.1}``) run in
    every universe; ``{fork: name, options: {...}}`` nodes branch the tree. Each
    option is one step, a list of steps (a sub-pipeline) or ``[]`` (skip).
``analyses``
    One block per hypothesis: conditions (regular expressions on event names),
    the contrast, and the cheap measurement decisions (channel sets, time
    windows, scores, cluster-test settings). Every combination is computed for
    every universe.
global keys
    ``seed``, ``max_universes``, ``default`` (the canonical universe),
    ``on_universe_error`` and ``exclude`` (impossible combinations).

Use :func:`load_spec` to validate a specification without computing anything,
:func:`run_subject` to run every universe on one recording and
:func:`run_group` to combine subject results into multiverse statistics.
"""

from .errors import MultiverseError
from .spec import load_spec, Spec
from .subject import run_subject
from .group import run_group

__all__ = ["MultiverseError", "load_spec", "Spec", "run_subject", "run_group"]
