"""Name matching that survives spelling differences between studies.

Saved methods are reused in later studies, where the agent may have named the
same thing differently: ``mouse_body_centre`` and ``mouse_body_center``,
``arena_corner_top_left`` and ``arena_corner_tl``. Lookups first use the exact
name, then a canonical key, then a unique suffix match. A name that matches
more than one stored name is never guessed.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_SPELLINGS = (("centre", "center"), ("colour", "color"), ("grey", "gray"))
_CORNERS = (
    ("topleft", "tl"),
    ("upperleft", "tl"),
    ("lefttop", "tl"),
    ("topright", "tr"),
    ("upperright", "tr"),
    ("righttop", "tr"),
    ("bottomleft", "bl"),
    ("lowerleft", "bl"),
    ("leftbottom", "bl"),
    ("bottomright", "br"),
    ("lowerright", "br"),
    ("rightbottom", "br"),
)


def canonical_key(name: Any) -> str:
    """Lower case, one spelling, no separators, short corner names."""
    text = str(name or "").lower()
    for long, short in _SPELLINGS:
        text = text.replace(long, short)
    joined = "".join(re.split(r"[^a-z0-9]+", text))
    for long, short in _CORNERS:
        joined = joined.replace(long, short)
    return joined


def resolve_name(requested: Any, available: Iterable[Any]) -> str | None:
    """The one stored name that ``requested`` refers to, or None.

    Raises ValueError when the name matches more than one stored name.
    """
    names = [str(item) for item in available]
    wanted = str(requested)
    if wanted in names:
        return wanted
    key = canonical_key(wanted)
    if not key:
        return None
    same = [name for name in names if canonical_key(name) == key]
    if len(same) == 1:
        return same[0]
    if len(same) > 1:
        raise ValueError(f"Name {wanted!r} is ambiguous; it matches {same}.")
    # One name contains the other at its end (``corner_tl`` and ``arena_corner_tl``).
    tails = [
        name
        for name in names
        if len(canonical_key(name)) >= 2
        and (key.endswith(canonical_key(name)) or canonical_key(name).endswith(key))
        and min(len(key), len(canonical_key(name))) >= 4
    ]
    if len(tails) == 1:
        return tails[0]
    if len(tails) > 1:
        raise ValueError(f"Name {wanted!r} is ambiguous; it matches {tails}.")
    return None


class AliasDict(dict):
    """A dict whose missing keys are looked up by canonical name (see resolve_name)."""

    def __missing__(self, key: Any) -> Any:
        resolved = resolve_name(key, self.keys())
        if resolved is None:
            raise KeyError(f"{key!r} not found. Available: {list(self.keys())}")
        return dict.__getitem__(self, resolved)

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except (KeyError, ValueError):
            return default

    def __contains__(self, key: Any) -> bool:
        if dict.__contains__(self, key):
            return True
        try:
            return resolve_name(key, self.keys()) is not None
        except ValueError:
            return False


def with_alias_points(record: Any) -> Any:
    """A copy of a geometry record whose point dictionaries accept name aliases."""
    if not isinstance(record, dict):
        return record
    copied = dict(record)
    for key, value in record.items():
        if key.startswith("points") and isinstance(value, dict) and not isinstance(value, AliasDict):
            copied[key] = AliasDict(value)
    return copied


__all__ = ["AliasDict", "canonical_key", "resolve_name", "with_alias_points"]
