"""Fair comparison of a tuned fixed weight with a tuned adaptive weight when the language-model prior is
scored in reduced numerical precision.

GPT-2 is scored for all 951 linguistic contexts in 32-bit, bfloat16 and float16 precision on the CPU, with the
scorer used for the stored priors; each version replaces the stored prior and the comparison of Section 3.2 is
repeated. A precision the CPU cannot run is recorded with its error. With --also-qwen the same is done for
Qwen2.5-1.5B in bfloat16, the precision at which most of the larger models were scored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from fusion.data import AUTHORSHIP_ROOT
from fusion.fast_fair import prior_inputs
from fusion.precision_contrast import contrast_with_prior_matrix

sys.path.insert(0, str(AUTHORSHIP_ROOT))
from authorship.priors import TransformerPrior  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output" / "additional"


def score_all(model: str, dtype: str | None, contexts: list[str]) -> dict[str, np.ndarray]:
    scorer = TransformerPrior(model, device="cpu", dtype=dtype)
    return {c: np.asarray(scorer.prior(c), dtype=float) for c in contexts}


def run_model(model: str, prior_name: str, dtypes: list[str | None], n_boot: int) -> dict:
    inp = prior_inputs(prior_name)
    contexts = sorted(set(inp["contexts"]))
    stored = contrast_with_prior_matrix(inp, inp["p_lm"], n_boot)
    result = {"model": model, "stored_prior": stored, "versions": {}}
    for dtype in dtypes:
        label = dtype or "float32"
        start = time.time()
        try:
            scored = score_all(model, dtype, contexts)
        except Exception as error:   # reduced precision can be unsupported on the CPU
            result["versions"][label] = {"skipped": f"{type(error).__name__}: {str(error)[:200]}"}
            print(label, "skipped", result["versions"][label]["skipped"], flush=True)
            continue
        matrix = np.stack([scored[c] for c in inp["contexts"]])
        np.savez_compressed(OUT / f"priors_{prior_name.replace('/', '_')}_{label}.npz", contexts=np.array(contexts),
                            p_lm=np.stack([scored[c] for c in contexts]))
        entry = contrast_with_prior_matrix(inp, matrix, n_boot)
        stored_rows = {c: p for c, p in zip(inp["contexts"], inp["p_lm"])}
        entry["contexts_with_changed_top_symbol"] = int(sum(
            np.argmax(scored[c]) != np.argmax(stored_rows[c]) for c in contexts))
        entry["max_abs_difference_to_stored"] = float(max(np.abs(scored[c] - stored_rows[c]).max() for c in contexts))
        entry["seconds"] = round(time.time() - start)
        result["versions"][label] = entry
        print(label, f"diff {entry['diff_adaptive_minus_fixed']:+.5f} crossed {entry['ci_crossed']} "
              f"top-symbol changes {entry['contexts_with_changed_top_symbol']} ({entry['seconds']}s)", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--also-qwen", action="store_true")
    parser.add_argument("--out", default=str(OUT / "precision_contrast.json"))
    args = parser.parse_args()
    out = Path(args.out)
    result = {"gpt2": run_model("gpt2", "gpt2", [None, "bfloat16", "float16"], args.n_boot)}
    out.write_text(json.dumps(result, indent=1))
    if args.also_qwen:
        result["Qwen/Qwen2.5-1.5B"] = run_model("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B", ["bfloat16"], args.n_boot)
        out.write_text(json.dumps(result, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
