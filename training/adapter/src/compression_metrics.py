"""Paired comparison of a fixed TT sample. All reports must cover the same ordered items."""
import math


def paired(a, b):
    pairs = list(zip(a, b, strict=True))
    wins = pairs.count(("0", "1"))
    losses = pairs.count(("1", "0"))
    n = wins + losses
    # Exact two-sided McNemar test conditional on discordant items.
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)
    return {"newly_correct": wins, "newly_wrong": losses,
            "delta_points": round(100 * (wins - losses) / len(a), 3), "mcnemar_p": round(p, 6)}


def summarize(reports):
    reference = reports["bf16"]["suites"]
    if not reference or any(score["correct"] == 0 for score in reference.values()):
        raise ValueError("Cannot compute retention without a correct BF16 answer per suite")
    results = {}
    answers = {}
    for name in sorted(reports, key=lambda key: (key != "bf16", key.endswith("distilled"))):
        report = reports[name]
        if report["suites"].keys() != reference.keys():
            raise ValueError("Different benchmark suites")
        answers[name] = ""
        suites = {}
        for suite, base in reference.items():
            score = report["suites"][suite]
            outcomes = score["outcomes"]
            if (score["items_sha256"] != base["items_sha256"] or len(outcomes) != base["total"]
                    or score["total"] != len(outcomes) or set(outcomes) - set("01")
                    or score["correct"] != outcomes.count("1")):
                raise ValueError(f"Incompatible scores for {name}/{suite}")
            answers[name] += outcomes
            suites[suite] = {"accuracy_pct": round(100 * score["correct"] / score["total"], 2),
                             "retained_pct": round(100 * score["correct"] / base["correct"], 2)}
        correct = answers[name].count("1")
        ratio = correct / answers["bf16"].count("1")
        results[name] = {
            "correct": correct, "total": len(answers[name]), "suites": suites,
            "accuracy_pct": round(100 * correct / len(answers[name]), 2), "retained_pct": round(ratio * 100, 2),
            "pilot_pass": ratio >= .95 and all(report["suites"][s]["correct"] >= .9 * b["correct"]
                                               for s, b in reference.items()),
            "vs_bf16": paired(answers["bf16"], answers[name]),
        }
        if name.endswith("distilled"):
            results[name]["vs_packed"] = paired(answers[name.replace("distilled", "packed")], answers[name])
    return {name: results[name] for name in reports}


def combined_reports(primary, holdout):
    """Pool only the three variants present in both disjoint samples."""
    pooled = {}
    for name, later in holdout.items():
        suites = {}
        for suite, second in later["suites"].items():
            first = primary[name]["suites"][suite]
            suites[suite] = {
                "outcomes": first["outcomes"] + second["outcomes"],
                "correct": first["correct"] + second["correct"],
                "total": first["total"] + second["total"],
                "items_sha256": [first["items_sha256"], second["items_sha256"]],
            }
        pooled[name] = {"suites": suites}
    return pooled
