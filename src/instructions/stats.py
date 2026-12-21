from collections import Counter

from .run import best_rows, result_files
from .schema import HUMOROUS

REALEDIT_OPERATIONS = {"Remove": 31.9, "Enhance": 14.5, "Add": 12.5, "Change-Color": 11.5, "Restore": 9.7,
                       "Replace": 8.4, "Open-Ended": 7.9, "Image-Formatting": 3.4, "Other": 0.1}


def load_run(run_id: str) -> dict[str, dict]:
    client, prompt = run_id.split(":")
    return best_rows(result_files(client, prompt))


def stats(run_id: str) -> dict:
    rows = list(load_run(run_id).values())
    if not rows:
        raise SystemExit(f"no results for {run_id}")
    ops = Counter(category["operation"] for row in rows for category in row["categories"])
    subjects = Counter(category["subject"] for row in rows for category in row["categories"])
    n_ops = sum(ops.values()) or 1
    problems = Counter(problem.split(" '")[0] for row in rows for problem in row["problems"])
    return {
        "run": run_id,
        "requests": len(rows),
        "with_problems": sum(bool(row["problems"]) for row in rows),
        "usable": sum(bool(row["instruction"] and row["categories"]) for row in rows),
        "problems": dict(problems.most_common()),
        "humorous": sum(row["instruction"] == HUMOROUS for row in rows),
        "categories_per_request": dict(sorted(Counter(len(row["categories"]) for row in rows).items())),
        "operations_percent": {op: {"ours": round(100 * ops[op] / n_ops, 1), "realedit": REALEDIT_OPERATIONS[op]}
                               for op in REALEDIT_OPERATIONS},
        "subjects_percent": {subject: round(100 * count / n_ops, 1) for subject, count in subjects.most_common()},
    }


def kappa(first: list[str], second: list[str]) -> float:
    total = len(first)
    if not total:
        return 0.0
    observed = sum(first_label == second_label for first_label, second_label in zip(first, second)) / total
    first_counts, second_counts = Counter(first), Counter(second)
    expected = sum(first_counts[label] * second_counts[label] for label in first_counts) / (total * total)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def agree(run_a: str, run_b: str) -> dict:
    first, second = load_run(run_a), load_run(run_b)
    common = [sample_id for sample_id in first
              if sample_id in second and first[sample_id]["categories"] and second[sample_id]["categories"]]

    def pairs(row: dict) -> set:
        return {(category["operation"], category["subject"]) for category in row["categories"]}

    def ops(row: dict) -> set:
        return {category["operation"] for category in row["categories"]}

    def first_operation(row: dict) -> str:
        return row["categories"][0]["operation"]

    jaccard = [len(pairs(first[sample_id]) & pairs(second[sample_id]))
               / len(pairs(first[sample_id]) | pairs(second[sample_id])) for sample_id in common]
    return {
        "runs": [run_a, run_b],
        "requests_compared": len(common),
        "same_categories": round(sum(pairs(first[sample_id]) == pairs(second[sample_id]) for sample_id in common)
                                 / max(len(common), 1), 3),
        "same_operations": round(sum(ops(first[sample_id]) == ops(second[sample_id]) for sample_id in common)
                                 / max(len(common), 1), 3),
        "mean_jaccard_categories": round(sum(jaccard) / max(len(jaccard), 1), 3),
        "first_operation_kappa": round(kappa([first_operation(first[sample_id]) for sample_id in common],
                                              [first_operation(second[sample_id]) for sample_id in common]), 3),
        "humorous_agreement": round(sum((first[sample_id]["instruction"] == HUMOROUS)
                                        == (second[sample_id]["instruction"] == HUMOROUS)
                                        for sample_id in common) / max(len(common), 1), 3),
    }
