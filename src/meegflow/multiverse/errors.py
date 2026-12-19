"""Exception type of the multiverse engine."""


class MultiverseError(Exception):
    """A specification or a run that cannot produce what was asked for.

    The message always says where the problem is (a path in the YAML, a
    universe, an operation) and what to change.
    """
