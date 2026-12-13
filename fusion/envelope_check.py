"""Independent, tie-aware computation of the symbols that can be the fused argmax over a weight range.

The fused log-score of symbol j is beta * a_j + b_j. Evaluating the argmax at the midpoint of every interval between
consecutive pairwise crossings gives, exactly, the symbols that win on an open sub-interval (open set). Evaluating at
the crossings and the ends, with a tolerance, gives every symbol that attains the maximum at some weight, including
a symbol that wins at a single tie point (closed set)."""
from __future__ import annotations

import numpy as np

from fusion.data import AUTHORSHIP_ROOT  # noqa: F401  (puts the companion package on sys.path)

from authorship.attribution import PROBABILITY_FLOOR  # noqa: E402

TOL = 1e-12


def _logs(p_neural, p_lm):
    a = np.log(np.maximum(np.asarray(p_neural, float), PROBABILITY_FLOOR))
    b = np.log(np.maximum(np.asarray(p_lm, float), PROBABILITY_FLOOR))
    return a, b


def exact_sets(p_neural, p_lm, beta_lo: float, beta_hi: float, tol: float = TOL) -> tuple[tuple[int, ...], tuple[int, ...]]:
    a, b = _logs(p_neural, p_lm)
    i, j = np.triu_indices(len(a), 1)
    slope = a[i] - a[j]
    live = np.abs(slope) > 0
    cross = (b[j][live] - b[i][live]) / slope[live]
    cross = cross[(cross > beta_lo) & (cross < beta_hi)]
    points = np.unique(np.concatenate([[beta_lo, beta_hi], cross]))
    mids = (points[:-1] + points[1:]) / 2
    open_set = set(np.argmax(mids[:, None] * a + b, axis=1).tolist())
    scores = points[:, None] * a + b
    tied = scores >= scores.max(axis=1, keepdims=True) - tol
    closed_set = open_set | set(np.flatnonzero(tied.any(axis=0)).tolist())
    return tuple(sorted(open_set)), tuple(sorted(closed_set))


def grid_sets(p_neural, p_lm, grid, tol: float = TOL) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Argmax symbols at the grid weights, and every symbol within tol of the maximum at any grid weight."""
    a, b = _logs(p_neural, p_lm)
    scores = np.asarray(grid, float)[:, None] * a + b
    argmax_set = set(np.argmax(scores, axis=1).tolist())
    tie_set = set(np.flatnonzero((scores >= scores.max(axis=1, keepdims=True) - tol).any(axis=0)).tolist())
    return tuple(sorted(argmax_set)), tuple(sorted(tie_set | argmax_set))
