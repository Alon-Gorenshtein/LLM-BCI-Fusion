"""Markdown for the supplementary tables that report the fold sensitivity, additional estimator inputs,
calibration by entropy bin, reduced-precision priors, decoded-history replay with Qwen2.5-1.5B and the
tie-aware reachable-symbol check. Reads output/additional/*.json and writes output/additional/etables_additional.txt;
each table is a block that starts with a line beginning "Table eTable".
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDITIONAL = ROOT / "output" / "additional"


def load(name: str):
    path = ADDITIONAL / name
    return json.loads(path.read_text()) if path.exists() else None


def pp(x: float, signed: bool = True) -> str:
    text = f"{100 * x:+.2f}" if signed else f"{100 * x:.2f}"
    return "0.00" if text in ("+0.00", "-0.00") else text


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def etable26() -> str:
    d = load("fold_sensitivity.json")
    randoms = {k: v for k, v in d["per_assignment"].items() if k.startswith("random_")}
    n = len(randoms)
    rows = []
    for name in d["across_random_assignments"]["per_prior"]:
        diffs = [r["priors"][name]["diff"] for r in randoms.values()]
        ident = sum(r["priors"][name]["identical"] for r in randoms.values())
        fa = sum((not r["priors"][name]["identical"]) and r["priors"][name]["crossed"][0] > 0 for r in randoms.values())
        ff = sum((not r["priors"][name]["identical"]) and r["priors"][name]["crossed"][1] < 0 for r in randoms.values())
        worst = max(max(abs(r["priors"][name]["crossed"][0]), abs(r["priors"][name]["crossed"][1])) for r in randoms.values())
        g = d["per_assignment"]["groupkfold"]["priors"][name]["diff"]
        diffs_sorted = sorted(diffs)
        median = (diffs_sorted[n // 2 - 1] + diffs_sorted[n // 2]) / 2
        rows.append([name, pp(g), f"{ident} of {n}", f"{pp(median)} ({pp(min(diffs))} to {pp(max(diffs))})",
                     f"{fa} of {n}", f"{ff} of {n}", pp(worst, signed=False)])
    head = ["Prior", "Difference, GroupKFold assignment (points)", "Arms identical on every selection",
            "Difference over 30 random assignments, median (min to max) (points)",
            "Crossed interval favours adaptive", "Crossed interval favours fixed", "Largest absolute interval limit (points)"]
    cap = ("Table eTable26. Fair comparison of a tuned fixed weight with a tuned adaptive weight (nested anchor selection) over 30 random "
           "assignments of the 47 participants to five folds, for each of 24 priors. Differences are adaptive minus fixed net correct "
           "gain in percentage points; positive values favour adaptive weighting. Intervals are 95% intervals from resampling "
           "participants and contexts together (2,000 resamples). Counts are over the 30 assignments.")
    return cap + "\n\n" + table(head, rows)


def etable26b() -> str:
    d = load("fold_sensitivity.json")
    a = d["across_random_assignments"]
    g = d["per_assignment"]["groupkfold"]

    def rng(key, fmt="{:.0f}"):
        s = a[key]
        return f"{fmt.format(s['median'])} ({fmt.format(s['min'])} to {fmt.format(s['max'])})"

    def rng_pp(key):
        s = a[key]
        return f"{pp(s['median'])} ({pp(s['min'])} to {pp(s['max'])})"

    rows = [
        ["Priors with identical arms on every selection", rng("n_identical"), str(g["n_identical"])],
        ["Priors in which the arms differ", rng("n_non_identical"), str(g["n_non_identical"])],
        ["Crossed interval favours adaptive", rng("n_favour_adaptive"), str(g["n_favour_adaptive"])],
        ["Crossed interval favours fixed", rng("n_favour_fixed"), str(g["n_favour_fixed"])],
        ["Crossed interval includes zero (arms differ)", rng("n_cross_zero"), str(g["n_cross_zero"])],
        ["Participant-only interval favours adaptive", rng("n_participant_only_favour_adaptive"), str(g["participant_counts"]["favour_adaptive"])],
        ["Participant-only interval favours fixed", rng("n_participant_only_favour_fixed"), str(g["participant_counts"]["favour_fixed"])],
        ["Intervals excluding zero under the simultaneous band", rng("n_simultaneous_band_excludes_zero"), str(len(g["simultaneous_excludes_zero"]))],
        ["Mean difference across priors (points)", rng_pp("pooled_mean"), pp(g["pooled_mean"])],
        ["Lower limit of the interval of the mean (points)", rng_pp("pooled_mean_ci_lower"), pp(g["pooled_mean_ci_crossed"][0])],
        ["Upper limit of the interval of the mean (points)", rng_pp("pooled_mean_ci_upper"), pp(g["pooled_mean_ci_crossed"][1])],
    ]
    for m, label in (("0.005", "0.5"), ("0.010", "1"), ("0.020", "2")):
        rows.append([f"Intervals inside ±{label} point (arms differ)", rng("inside_margin_among_non_identical", "{:.0f}") if False
                     else f"{a['inside_margin_among_non_identical'][m]['median']:.0f} ({a['inside_margin_among_non_identical'][m]['min']:.0f} to "
                          f"{a['inside_margin_among_non_identical'][m]['max']:.0f})", str(g["inside_margin_among_non_identical"][m])])
    rows.append(["Out-of-fold AUROC of the three-feature estimator", f"{a['auroc_three_feature']['median']:.3f} ({a['auroc_three_feature']['min']:.3f} to {a['auroc_three_feature']['max']:.3f})",
                 f"{g['auroc_three_feature']:.3f}"])
    cap = ("Table eTable26b. Summary of the 30 random assignments of participants to folds in eTable 26: median (minimum to maximum) "
           "across the assignments, next to the value for the GroupKFold assignment used for the other analyses.")
    return cap + "\n\n" + table(["Quantity", "30 random assignments, median (min to max)", "GroupKFold assignment"], rows)


def etable27() -> str | None:
    d = load("estimator_inputs.json")
    if not d:
        return None
    rows = []
    labels = {"posterior_shape_only": "Posterior shape only (three features)", "plus_prior_entropy": "Plus entropy of the language-model prior",
              "plus_flashes": "Plus log number of flashes", "plus_both": "Plus both"}
    for key, e in d["variants"].items():
        a = e["auroc_groupkfold"]
        vals = list(a.values())
        auroc = f"{vals[0]:.3f}" if len(vals) == 1 else f"{min(vals):.3f} to {max(vals):.3f}"
        rnd = e["auroc_random_mean_by_prior"]
        means = [v["mean"] for v in rnd.values()]
        rauroc = f"{means[0]:.3f}" if len(means) == 1 else f"{min(means):.3f} to {max(means):.3f}"
        g = e["fair_comparison_groupkfold"]
        ra = e["fair_comparison_random_assignments"]
        rows.append([labels[key], auroc, rauroc, str(g["n_identical"]), str(g["n_favour_adaptive"]), str(g["n_favour_fixed"]),
                     f"{pp(g['pooled_mean'])} ({pp(g['pooled_mean_ci_crossed'][0])} to {pp(g['pooled_mean_ci_crossed'][1])})",
                     f"{100 * ra['pooled_mean']['median']:+.2f} ({100 * ra['pooled_mean']['min']:+.2f} to {100 * ra['pooled_mean']['max']:+.2f})",
                     f"{ra['n_favour_adaptive']['min']:.0f} to {ra['n_favour_adaptive']['max']:.0f}; {ra['n_favour_fixed']['min']:.0f} to {ra['n_favour_fixed']['max']:.0f}"])
    head = ["Estimator inputs", "AUROC, GroupKFold (range over 24 priors where the input depends on the prior)", "AUROC, mean over 30 random assignments",
            "Priors with identical arms", "Priors favouring adaptive", "Priors favouring fixed", "Mean difference across priors (points)",
            "Mean difference, 30 random assignments, median (min to max)", "Priors favouring adaptive; fixed, over 30 assignments (min to max)"]
    cap = ("Table eTable27. Language-model prior entropy and the number of flashes as additional inputs of the reliability estimator. "
           "AUROC is the out-of-fold discrimination of whether the neural argmax is correct. The fair comparison (tuned fixed weight against "
           "tuned adaptive weight, nested anchor selection, crossed 95% intervals) was repeated for each estimator across all 24 priors; "
           "differences are adaptive minus fixed net correct gain in percentage points.")
    return cap + "\n\n" + table(head, rows)


def etable27b() -> str | None:
    d = load("estimator_inputs.json")
    if not d:
        return None
    variants = [k for k in d["variants"] if k != "posterior_shape_only"]
    names = list(d["variants"]["posterior_shape_only"]["fair_comparison_groupkfold"]["priors"])
    rows = []
    for name in names:
        row = [name]
        for key in ["posterior_shape_only"] + variants:
            p = d["variants"][key]["fair_comparison_groupkfold"]["priors"][name]
            row.append(f"{pp(p['diff'])} ({pp(p['crossed'][0])} to {pp(p['crossed'][1])})")
        rows.append(row)
    head = ["Prior", "Posterior shape only"] + [{"plus_prior_entropy": "Plus prior entropy", "plus_flashes": "Plus flashes", "plus_both": "Plus both"}[v] for v in variants]
    cap = ("Table eTable27b. Adaptive minus fixed net correct gain (percentage points; 95% interval from resampling participants and contexts "
           "together) for each prior and each estimator of eTable 27, GroupKFold assignment.")
    return cap + "\n\n" + table(head, rows)


def etable28() -> str:
    d = load("calibration_bins.json")
    rows = []
    for b in d["bins"]:
        rows.append([str(b["bin"]), str(b["n"]), f"{b['entropy_range'][0]:.3g} to {b['entropy_range'][1]:.3g}",
                     f"{b['accuracy']:.3f} ({b['accuracy_ci'][0]:.3f} to {b['accuracy_ci'][1]:.3f})",
                     f"{b['mean_confidence_raw']:.3f}", f"{b['mean_confidence_scaled']:.3f}",
                     f"{pp(b['gap_raw'])} ({pp(b['gap_raw_ci'][0])} to {pp(b['gap_raw_ci'][1])})",
                     f"{pp(b['gap_scaled'])} ({pp(b['gap_scaled_ci'][0])} to {pp(b['gap_scaled_ci'][1])})"])
    t = d["temperature_by_fold"]
    e = d["entropy_coefficient_given_scaled_confidence"]
    cap = (f"Table eTable28. Calibration of the neural posterior's top-1 probability within five equal-count bins of its entropy, before and "
           f"after one global temperature fitted on the training participants of each fold (temperatures {min(t):.2f} to {max(t):.2f}). "
           f"Gap is the mean top-1 probability minus the observed accuracy of the neural argmax, in percentage points; intervals are 95% intervals "
           f"from resampling participants (2,000 resamples). Expected calibration error (ten equal-width confidence bins): "
           f"{d['ece_raw']:.3f} before and {d['ece_scaled']:.3f} after scaling. At a given scaled top-1 probability, the log-odds that the neural argmax "
           f"is correct changed by {e['point']:+.2f} per standard deviation of entropy (95% interval, {e['ci'][0]:+.2f} to {e['ci'][1]:+.2f}). "
           f"Bin 1 holds selections whose posterior sits at the 1e-12 probability floor (entropy about 1.4e-09 bits), so bins 1 and 2 are separated at numerical precision.")
    head = ["Entropy bin", "Selections", "Entropy range (bits)", "Observed accuracy", "Mean top-1 probability", "Mean top-1 probability after scaling",
            "Gap before scaling (points)", "Gap after scaling (points)"]
    return cap + "\n\n" + table(head, rows)


def etable29() -> str | None:
    d = load("precision_contrast.json")
    if not d:
        return None
    rows = []
    for model, entry in d.items():
        stored = entry["stored_prior"]
        rows.append([f"{model}, stored prior", "", "", f"{stored['fixed_net_gain']:.4f}", f"{stored['adaptive_net_gain']:.4f}",
                     f"{pp(stored['diff_adaptive_minus_fixed'])} ({pp(stored['ci_crossed'][0])} to {pp(stored['ci_crossed'][1])})",
                     f"{pp(stored['ci_participant'][0])} to {pp(stored['ci_participant'][1])}", "", ""])
        for label, v in entry["versions"].items():
            if "skipped" in v:
                rows.append([f"{model}, {label}", "skipped: " + v["skipped"], "", "", "", "", "", "", ""])
                continue
            betas = ", ".join(f"{c['fixed_beta']:g}" for c in v["fold_choices"])
            anchors = ", ".join(f"({c['anchor'][0]:g}, {c['anchor'][1]:g})" for c in v["fold_choices"])
            rows.append([f"{model}, {label}", f"{v['contexts_with_changed_top_symbol']} of 951", f"{v['max_abs_difference_to_stored']:.2e}",
                         f"{v['fixed_net_gain']:.4f}", f"{v['adaptive_net_gain']:.4f}",
                         f"{pp(v['diff_adaptive_minus_fixed'])} ({pp(v['ci_crossed'][0])} to {pp(v['ci_crossed'][1])})",
                         f"{pp(v['ci_participant'][0])} to {pp(v['ci_participant'][1])}",
                         f"{v['n_decisions_changed_fixed']} / {v['n_decisions_changed_adaptive']}", f"{betas}; {anchors}"])
    head = ["Prior version", "Contexts with a changed top-ranked symbol", "Largest absolute difference to the stored prior",
            "Tuned fixed arm, net correct gain", "Tuned adaptive arm, net correct gain", "Difference, adaptive minus fixed (points; crossed 95% interval)",
            "Participant-only 95% interval (points)", "Selections whose outcome differs from the stored prior, fixed / adaptive arm",
            "Chosen weight and anchor in the five folds"]
    cap = ("Table eTable29. Fair comparison of a tuned fixed weight with a tuned adaptive weight (nested anchor selection) when the language-model prior is "
           "scored in reduced numerical precision. GPT-2 was scored on all 951 contexts on the CPU in 32-bit, bfloat16 and float16 precision with the scorer "
           "used for the stored prior, and each version replaced the stored prior for every selection. Net correct gain is in absolute units; differences "
           "are in percentage points.")
    return cap + "\n\n" + table(head, rows)


def etable30() -> str | None:
    q = load("decoded_fair_Qwen_Qwen2.5-1.5B.json")
    if not q:
        return None
    base = ROOT / "output" / "revision"
    runs = [("GPT-2", json.loads((base / "decoded_fair_gpt2.json").read_text())),
            ("5-gram, Kneser-Ney", json.loads((base / "decoded_fair_ngram5_kn.json").read_text())),
            ("Qwen2.5-1.5B", q)]
    rows = []
    for name, d in runs:
        f = d["fixed_policy_replay"]
        m = f["decoded_minus_ground_truth"]
        betas = ", ".join(f"{c['fixed_beta']:g}" for c in d["folds"])
        anchors = ", ".join(f"({c['anchor'][0]:g}, {c['anchor'][1]:g})" for c in d["folds"])
        rows.append([name, f"{f['beta']:g}", f"{f['ground_truth_prefix_net_correct_gain']:.4f}", f"{f['decoded_history_net_correct_gain']:.4f}",
                     f"{m['point']:+.4f} ({m['lower']:+.4f} to {m['upper']:+.4f})",
                     f"{100 * (1 - f['decoded_history_net_correct_gain'] / f['ground_truth_prefix_net_correct_gain']):.0f}%",
                     betas, anchors, f"{d['mean_fixed_net_gain']:.4f}", f"{d['mean_adaptive_net_gain']:.4f}",
                     f"{d['diff_adaptive_minus_fixed']:+.4f} ({d['ci_crossed'][0]:+.4f} to {d['ci_crossed'][1]:+.4f})",
                     f"{d['n_language_model_calls']:,}"])
    head = ["Prior", "Weight tuned under the true prefix", "Net correct gain, true prefix", "Net correct gain, decoded history, same weight",
            "Difference, decoded minus true prefix (95% CI)", "Share of the benefit lost", "Best fixed weight in the five folds, decoded history",
            "Anchor chosen in the five folds", "Fixed arm, net correct gain, decoded history", "Adaptive arm, net correct gain, decoded history",
            "Adaptive minus fixed (crossed 95% CI)", "Distinct decoded contexts scored"]
    cap = ("Table eTable30. Replay with decoded history for GPT-2, the Kneser-Ney 5-gram and Qwen2.5-1.5B. The language model sees the symbols the fused decoder "
           "emitted earlier in the phrase instead of the true prefix; no correction of an error is possible. The fixed policy is replayed at the weight tuned under "
           "the true prefix (participant bootstrap interval). In the fair comparison both arms are tuned inside the decoded-history setting on the training "
           "participants of each of five folds (crossed participant-and-context interval). Qwen2.5-1.5B was queried on the CPU in 32-bit precision.")
    return cap + "\n\n" + table(head, rows)


def etable31() -> str:
    d = load("envelope_check.json")
    rows = []
    for name, p in d["priors"].items():
        s = p["share_one_symbol"]
        rows.append([name, f"{100 * s['grid_argmax']:.2f}", f"{100 * s['open']:.2f}", f"{100 * s['closed']:.2f}",
                     str(p["one_symbol_on_grid_gains_symbol"]), str(p["open_differs_from_grid_argmax"]), str(p["grid_has_tie"]),
                     str(p["walk_differs_from_open"])])
    t = d["totals"]
    rows.append(["All 24 priors", "", "", "", str(t["one_symbol_on_grid_gains_symbol"]), str(t["open_differs_from_grid_argmax"]),
                 str(t["grid_has_tie"]), str(t["walk_differs_from_open"])])
    head = ["Prior", "One reachable symbol on the five-point grid (%)", "One reachable symbol, exact over 0.25 to 4 (%)",
            "One reachable symbol, exact set with ties counted (%)", "Selections with one grid symbol that gain a symbol between grid points",
            "Selections whose exact set differs from the grid set", "Selections with a tie at a grid weight",
            "Selections where the envelope walk and the independent sets differ"]
    cap = (f"Table eTable31. Tie-aware check of the reachable-symbol shares over the default adaptive range (0.25 to 4) for all 24 priors "
           f"({d['selection_prior_pairs']:,} selection-by-prior pairs). The grid set is the argmax at the five grid weights; the exact set is the set of symbols "
           f"that win on an open sub-interval, from the winner in every interval between consecutive crossings of the 36 score lines; with ties counted, "
           f"a symbol within 1e-12 of the maximum at a grid weight, a crossing or an end of the range is also reachable. Every set also holds the neural-only symbol.")
    return cap + "\n\n" + table(head, rows)


def main() -> None:
    blocks = [etable26(), etable26b(), etable27(), etable27b(), etable28(), etable29(), etable30(), etable31()]
    out = "\n\n".join(b for b in blocks if b)
    (ADDITIONAL / "etables_additional.txt").write_text(out + "\n")
    print(f"wrote {ADDITIONAL / 'etables_additional.txt'} ({len(out)} characters)")


if __name__ == "__main__":
    main()
