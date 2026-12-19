"""Small strict parameter schemas.

Every operation and every analysis block declares its parameters. Validation
rejects unknown keys, missing required keys, wrong types, out-of-range values
and values outside an allowed set, before anything is computed. A typo can
therefore never fall back silently to a default, which in a multiverse would
make two "different" universes identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Number
from typing import Any, Dict, Iterable, Optional

from .errors import MultiverseError

REQUIRED = object()


@dataclass
class Param:
    """One parameter: its type, default and constraints.

    ``kind`` is one of ``number``, ``int``, ``str``, ``bool``, ``list``,
    ``dict``, ``any``. ``item`` constrains list items (``number``, ``str``).
    ``nullable`` allows ``None`` (``null`` in YAML).
    """

    kind: str
    default: Any = REQUIRED
    doc: str = ""
    nullable: bool = False
    choices: Optional[Iterable[Any]] = None
    min: Optional[float] = None
    max: Optional[float] = None
    item: Optional[str] = None
    length: Optional[int] = None
    alt_kinds: tuple = field(default_factory=tuple)

    @property
    def required(self) -> bool:
        return self.default is REQUIRED


def _is_kind(value: Any, kind: str) -> bool:
    if kind == "any":
        return True
    if kind == "number":
        return isinstance(value, Number) and not isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "str":
        return isinstance(value, str)
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "list":
        return isinstance(value, (list, tuple))
    if kind == "dict":
        return isinstance(value, dict)
    raise ValueError(f"unknown parameter kind {kind!r}")


def _check_one(name: str, value: Any, p: Param, where: str) -> Any:
    if value is None:
        if p.nullable:
            return None
        raise MultiverseError(f"{where}: '{name}' may not be null.")
    kinds = (p.kind,) + tuple(p.alt_kinds)
    if not any(_is_kind(value, k) for k in kinds):
        raise MultiverseError(
            f"{where}: '{name}' must be {' or '.join(kinds)}, got {type(value).__name__} ({value!r})."
        )
    if p.choices is not None and not isinstance(value, (list, tuple, dict)) and value not in p.choices:
        raise MultiverseError(
            f"{where}: '{name}' must be one of {sorted(map(str, p.choices))}, got {value!r}."
        )
    if isinstance(value, Number) and not isinstance(value, bool):
        if p.min is not None and value < p.min:
            raise MultiverseError(f"{where}: '{name}' must be >= {p.min}, got {value}.")
        if p.max is not None and value > p.max:
            raise MultiverseError(f"{where}: '{name}' must be <= {p.max}, got {value}.")
    if isinstance(value, (list, tuple)):
        if p.length is not None and len(value) != p.length:
            raise MultiverseError(f"{where}: '{name}' must have {p.length} items, got {len(value)}.")
        if p.item is not None:
            for i, v in enumerate(value):
                if v is None and p.nullable:
                    continue
                if not _is_kind(v, p.item):
                    raise MultiverseError(
                        f"{where}: item {i} of '{name}' must be {p.item}, got {v!r}."
                    )
        value = list(value)
    return value


def validate_params(params: Dict[str, Any], schema: Dict[str, Param], where: str) -> Dict[str, Any]:
    """Return ``params`` completed with defaults, or raise :class:`MultiverseError`."""
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise MultiverseError(f"{where}: expected a mapping of parameters, got {params!r}.")
    unknown = sorted(set(params) - set(schema))
    if unknown:
        raise MultiverseError(
            f"{where}: unknown parameter(s) {unknown}. Allowed: {sorted(schema)}."
        )
    out = {}
    for name, p in schema.items():
        if name in params:
            out[name] = _check_one(name, params[name], p, where)
        elif p.required:
            raise MultiverseError(f"{where}: missing required parameter '{name}'.")
        else:
            out[name] = p.default
    return out
