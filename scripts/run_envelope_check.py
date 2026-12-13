"""Tie-aware check that the reachable-symbol sets over the default adaptive range (0.25 to 4) equal the sets
on the five-point grid. For every selection and prior it compares:
  grid argmax set (as used for the shares), grid tie set (every symbol within 1e-12 of the maximum at a grid weight),
  open set (symbols that win on an open sub-interval; from midpoints between all pairwise crossings),
  closed set (adds symbols that attain the maximum only at a crossing or an end), and the upper-envelope walk of
  fusion.envelope. The neural-only argmax is added to every set."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fusion.envelope import reachable_symbols
from fusion.envelope_check import exact_sets, grid_sets
from fusion.fast_fair import prior_inputs
from fusion.fold_sensitivity import non_null_priors
from fusion.rescue import BETA_GRID

OUT = Path(__file__).resolve().parents[1] / "output" / "additional"
RANGE = (0.25, 4.0)


def check_prior(name: str) -> dict:
    inp = prior_inputs(name)
    counts = {k: 0 for k in ("open_differs_from_grid_argmax", "open_symbol_absent_from_grid_tie_set", "closed_differs_from_open",
                             "grid_has_tie", "walk_differs_from_open", "one_symbol_on_grid_gains_symbol",
                             "open_symbol_absent_from_grid_argmax_when_grid_has_two_or_more")}
    sizes = {k: [] for k in ("grid_argmax", "open", "closed")}
    n = len(inp["target"])
    for pn, pl in zip(inp["p_neural"], inp["p_lm"]):
        neural = int(np.argmax(pn))
        g_arg, g_tie = grid_sets(pn, pl, BETA_GRID)
        o, c = exact_sets(pn, pl, *RANGE)
        walk = reachable_symbols(pn, pl, *RANGE)
        g_arg, g_tie, o, c = (set(x) | {neural} for x in (g_arg, g_tie, o, c))
        counts["open_differs_from_grid_argmax"] += o != g_arg
        counts["open_symbol_absent_from_grid_tie_set"] += not o <= g_tie
        counts["closed_differs_from_open"] += c != o
        counts["grid_has_tie"] += g_tie != g_arg
        counts["walk_differs_from_open"] += (set(walk) | {neural}) != o
        counts["one_symbol_on_grid_gains_symbol"] += len(g_arg) == 1 and len(o) > 1
        counts["open_symbol_absent_from_grid_argmax_when_grid_has_two_or_more"] += len(g_arg) >= 2 and o != g_arg
        sizes["grid_argmax"].append(len(g_arg))
        sizes["open"].append(len(o))
        sizes["closed"].append(len(c))
    shares = {k: float((np.array(v) == 1).mean()) for k, v in sizes.items()}
    two = {k: float((np.array(v) == 2).mean()) for k, v in sizes.items()}
    three = {k: float((np.array(v) >= 3).mean()) for k, v in sizes.items()}
    return {"n_selections": n, **{k: int(v) for k, v in counts.items()}, "share_one_symbol": shares,
            "share_two_symbols": two, "share_three_or_more": three}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priors", default="all")
    parser.add_argument("--out", default=str(OUT / "envelope_check.json"))
    args = parser.parse_args()
    names = non_null_priors() if args.priors == "all" else args.priors.split(",")
    result = {"range": list(RANGE), "grid": list(BETA_GRID), "tolerance": 1e-12, "priors": {}}
    for name in names:
        start = time.time()
        result["priors"][name] = check_prior(name)
        r = result["priors"][name]
        print(f"{name:40s} open!=grid {r['open_differs_from_grid_argmax']:3d} open-not-in-grid-ties "
              f"{r['open_symbol_absent_from_grid_tie_set']:3d} closed!=open {r['closed_differs_from_open']:3d} "
              f"grid ties {r['grid_has_tie']:3d} walk!=open {r['walk_differs_from_open']:3d} "
              f"1-symbol gains {r['one_symbol_on_grid_gains_symbol']:3d} share1 grid/open "
              f"{r['share_one_symbol']['grid_argmax']:.4f}/{r['share_one_symbol']['open']:.4f} ({time.time() - start:.0f}s)", flush=True)
    keys = tuple(next(iter(result["priors"].values())).keys() - {"n_selections", "share_one_symbol", "share_two_symbols",
                                                                  "share_three_or_more"})
    result["totals"] = {k: int(sum(p[k] for p in result["priors"].values())) for k in keys}
    result["selection_prior_pairs"] = int(sum(p["n_selections"] for p in result["priors"].values()))
    Path(args.out).write_text(json.dumps(result, indent=1))
    Path(args.out).with_suffix(".txt").write_text(json.dumps(result["totals"], indent=1) + f"\npairs {result['selection_prior_pairs']}\n")
    print(result["totals"], result["selection_prior_pairs"])


if __name__ == "__main__":
    main()
