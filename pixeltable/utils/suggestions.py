from __future__ import annotations

from typing import Iterable

_EDIT_COST = 2
_CASE_CHANGE_COST = 1


def closest_name(name: str, candidates: Iterable[str]) -> str | None:
    """
    Return the candidate with the smallest edit distance to name, or None if no candidate is close enough to be a
    likely misspelling. The first candidate wins a tie.

    Costs and cutoff are those of Python's own 'Did you mean' hints: about one edit per three characters.
    """
    result: str | None = None
    min_distance: int | None = None
    for candidate in candidates:
        max_distance = (len(name) + len(candidate) + 3) // 3
        if abs(len(name) - len(candidate)) * _EDIT_COST > max_distance:
            continue
        distance = _edit_distance(name, candidate)
        if distance <= max_distance and (min_distance is None or distance < min_distance):
            result = candidate
            min_distance = distance
    return result


def _edit_distance(a: str, b: str) -> int:
    """Return the Levenshtein distance between a and b, weighted by _EDIT_COST and _CASE_CHANGE_COST."""
    prev_row = [j * _EDIT_COST for j in range(len(b) + 1)]
    for i, char_a in enumerate(a, start=1):
        row = [i * _EDIT_COST]
        for j, char_b in enumerate(b, start=1):
            if char_a == char_b:
                replace_cost = 0
            elif char_a.lower() == char_b.lower():
                replace_cost = _CASE_CHANGE_COST
            else:
                replace_cost = _EDIT_COST
            row.append(min(prev_row[j] + _EDIT_COST, row[j - 1] + _EDIT_COST, prev_row[j - 1] + replace_cost))
        prev_row = row
    return prev_row[-1]
