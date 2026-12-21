import hashlib
import itertools
import json
from collections import defaultdict

from ..common.io import write_json
from .base import scored_models, set_dir
from .voting import METHODS, combine, load_scores


def counts(scores: dict[str, float], labels: dict[str, int], threshold: float) -> tuple[int, int, int, int]:
    image_ids = [image_id for image_id in labels if image_id in scores]
    flagged = {image_id for image_id in image_ids if scores[image_id] >= threshold}
    tp = sum(1 for image_id in flagged if labels[image_id])
    fp = len(flagged) - tp
    fn = sum(1 for image_id in image_ids if labels[image_id] and image_id not in flagged)
    return tp, fp, fn, len(image_ids) - tp - fp - fn


def precision_recall_f1(scores: dict[str, float], labels: dict[str, int], threshold: float) -> dict:
    tp, fp, fn, tn = counts(scores, labels, threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": tp + fp + fn + tn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def confusion(scores: dict[str, float], labels: dict[str, int], threshold: float) -> dict:
    tp, fp, fn, tn = counts(scores, labels, threshold)
    total = tp + fp + fn + tn
    return {"accuracy": round((tp + tn) / total, 4) if total else 0.0,
            "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def roc_auc(scores: dict[str, float], labels: dict[str, int]) -> float | None:
    positives = sorted(scores[image_id] for image_id in labels if image_id in scores and labels[image_id])
    negatives = sorted(scores[image_id] for image_id in labels if image_id in scores and not labels[image_id])
    if not positives or not negatives:
        return None
    wins, below, below_or_equal = 0.0, 0, 0
    for score in positives:
        while below < len(negatives) and negatives[below] < score:
            below += 1
        below_or_equal = max(below_or_equal, below)
        while below_or_equal < len(negatives) and negatives[below_or_equal] == score:
            below_or_equal += 1
        wins += below + (below_or_equal - below) / 2
    return round(wins / (len(positives) * len(negatives)), 4)


def average_precision(scores: dict[str, float], labels: dict[str, int]) -> float | None:
    ranked = sorted((image_id for image_id in labels if image_id in scores), key=lambda image_id: -scores[image_id])
    n_positive = sum(labels[image_id] for image_id in ranked)
    if not n_positive:
        return None
    hits, total = 0, 0.0
    for rank, image_id in enumerate(ranked, 1):
        if labels[image_id]:
            hits += 1
            total += hits / rank
    return round(total / n_positive, 4)


def best_f1(scores: dict[str, float], labels: dict[str, int]) -> dict:
    best = {"f1": 0.0, "threshold": None}
    for threshold in sorted({scores[image_id] for image_id in labels if image_id in scores}):
        f1 = precision_recall_f1(scores, labels, threshold)["f1"]
        if f1 > best["f1"]:
            best = {"f1": f1, "threshold": threshold}
    return best


OPTIMISTIC = ("pooled metrics (f1, best, voting, choice f1 and f1_gain) use the labels the thresholds and the "
              "choice were made on: optimistic; held_out / f1_held_out are measured on the other half")


def split_halves(labels: dict[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    choose, held_out = {}, {}
    for image_id, label in labels.items():
        odd = int(hashlib.sha1(image_id.encode("utf-8")).hexdigest(), 16) % 2
        (held_out if odd else choose)[image_id] = label
    if any(len(set(half.values())) < 2 for half in (choose, held_out)):
        return labels, labels
    return choose, held_out


def held_out_report(scores: dict[str, float], choose: dict[str, int], held_out: dict[str, int],
                    threshold: float) -> dict:
    best = best_f1(scores, choose)
    at_best = precision_recall_f1(scores, held_out, best["threshold"]) if best["threshold"] is not None else None
    return {**precision_recall_f1(scores, held_out, threshold), "fpr": confusion(scores, held_out, threshold)["fpr"],
            "f1_choose": precision_recall_f1(scores, choose, threshold)["f1"], "n_choose": len(choose),
            "best_threshold": best["threshold"], "best_f1": at_best["f1"] if at_best else 0.0}


def common_labels(labels: dict[str, int], scores: dict[str, dict[str, float]]) -> dict[str, int]:
    return {image_id: label for image_id, label in labels.items()
            if all(image_id in model_scores for model_scores in scores.values())}


def per_class(scores: dict[str, float], labels: dict[str, int], threshold: float) -> dict | None:
    groups = defaultdict(list)
    for image_id in labels:
        if image_id in scores and image_id.count("/") >= 2:
            groups["/".join(image_id.split("/")[:2])].append(scores[image_id] >= threshold)
    return {group: round(sum(flags) / len(flags), 4) for group, flags in sorted(groups.items())} or None


def by_set(scores: dict[str, float], labels: dict[str, int], threshold: float) -> dict:
    groups = defaultdict(dict)
    for image_id, label in labels.items():
        groups[image_id.split("/")[0]][image_id] = label
    return {name: {**precision_recall_f1(scores, group, threshold),
                   "accuracy": confusion(scores, group, threshold)["accuracy"]}
            for name, group in sorted(groups.items())}


def report_for(scores: dict[str, float], labels: dict[str, int], threshold: float, benchmark: bool) -> dict:
    out = {**precision_recall_f1(scores, labels, threshold), **confusion(scores, labels, threshold),
           "threshold": threshold, "roc_auc": roc_auc(scores, labels),
           "average_precision": average_precision(scores, labels), "best": best_f1(scores, labels)}
    if benchmark:
        out["by_set"] = by_set(scores, labels, threshold)
        out["flagged_per_class"] = per_class(scores, labels, threshold)
    return out


def subset_votes(scores: dict[str, dict[str, float]], labels: dict[str, int], cfg: dict,
                 seconds: dict[str, float | None], top: int = 15) -> list[dict]:
    thresholds, weights, threshold = cfg.get("thresholds", {}), cfg.get("weights", {}), cfg.get("threshold", 0.5)
    choose, held_out = split_halves(labels)
    rows = []
    for size in range(2, len(scores) + 1):
        for subset in itertools.combinations(sorted(scores), size):
            for method in METHODS:
                if method == "weighted" and not weights:
                    continue
                combined = combine({model: scores[model] for model in subset}, method, thresholds, weights)
                rows.append({"models": list(subset), "method": method,
                             **precision_recall_f1(combined, labels, threshold),
                             "accuracy": confusion(combined, labels, threshold)["accuracy"],
                             "roc_auc": roc_auc(combined, labels),
                             "f1_choose": precision_recall_f1(combined, choose, threshold)["f1"],
                             "f1_held_out": precision_recall_f1(combined, held_out, threshold)["f1"],
                             "seconds_per_image": round(sum(seconds.get(model) or 0 for model in subset), 4)})
    rows.sort(key=lambda row: (-row["f1_choose"], row["seconds_per_image"]))
    return rows[:top]


def evaluate(task: str, cfg: dict, on: str = "dataset", models: list[str] | None = None) -> dict:
    if on != "benchmark":
        raise SystemExit("only the benchmark has labels: use --on benchmark")
    from .benchmark import read_labels
    folder = set_dir(task, on)
    all_labels = read_labels(task)
    models = models or scored_models(task, on)
    if not all_labels:
        raise SystemExit(f"no labels for {task} on the {on}")
    thresholds = cfg.get("thresholds", {})
    scores = load_scores(task, models, on)
    labels = common_labels(all_labels, scores)
    if not labels:
        raise SystemExit(f"no labelled {task} image is scored by every model of {models}")
    choose, held_out = split_halves(labels)
    report = {"task": task, "on": on, "labels": len(all_labels), "positives": sum(all_labels.values()),
              "common": len(labels), "common_positives": sum(labels.values()),
              "not_scored": {model: sum(image_id not in scores[model] for image_id in all_labels) for model in models},
              "split": {"choose": len(choose), "held_out": len(held_out), "usable": choose is not held_out},
              "optimistic": OPTIMISTIC,
              "models": {}, "voting": {}}
    for model in models:
        meta_path = folder / f"{model}.meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        threshold = thresholds.get(model, 0.5)
        report["models"][model] = {
            **report_for(scores[model], labels, threshold, on == "benchmark"),
            "held_out": held_out_report(scores[model], choose, held_out, threshold),
            "seconds_per_image": meta.get("seconds_per_image"), "latency_ms": meta.get("latency_ms"),
            "batch_size": meta.get("batch_size"), "gpu": meta.get("gpu")}
    if len(models) > 1:
        report.update(compare_votes(scores, labels, cfg, report["models"], on == "benchmark"))
    write_json(folder / "evaluation.json", report)
    return report


def compare_votes(scores: dict[str, dict[str, float]], labels: dict[str, int], cfg: dict, model_reports: dict,
                  benchmark: bool) -> dict:
    thresholds, weights, threshold = cfg.get("thresholds", {}), cfg.get("weights", {}), cfg.get("threshold", 0.5)
    choose, held_out = split_halves(labels)
    voting = {}
    for method in METHODS:
        combined = combine(scores, method, thresholds, weights)
        voting[method] = {**report_for(combined, labels, threshold, benchmark),
                          "held_out": held_out_report(combined, choose, held_out, threshold)}
    seconds = {model: result["seconds_per_image"] for model, result in model_reports.items()}
    votes = subset_votes(scores, labels, cfg, seconds)
    single = max(model_reports, key=lambda model: (model_reports[model]["held_out"]["f1_choose"],
                                                   -(seconds[model] or 0)))
    single_held_out = model_reports[single]["held_out"]["f1"]
    vote = votes[0]
    choice = {
        "single": {"model": single, "f1": model_reports[single]["f1"], "f1_held_out": single_held_out,
                   "seconds_per_image": seconds[single]},
        "vote": vote, "f1_gain": round(vote["f1"] - model_reports[single]["f1"], 4),
        "f1_gain_held_out": round(vote["f1_held_out"] - single_held_out, 4),
        "time_ratio": round(vote["seconds_per_image"] / seconds[single], 2) if seconds[single] else None}
    return {"voting": voting, "voting_seconds_per_image": round(sum(value or 0 for value in seconds.values()), 4),
            "subset_votes": votes, "choice": choice}


def three_decimals(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def one_decimal(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def write_markdown(report: dict) -> str:
    models = sorted(report["models"].items(), key=lambda item: -item[1]["f1"])
    common, split = report.get("common", report["labels"]), report.get("split", {})
    lines = [f"# {report['task']} detectors on the {report['on']} (n = {common} images scored by every model, "
             f"{report.get('common_positives', report['positives'])} positive; {report['labels']} labelled)", "",
             "Threshold 0.5 unless set in configs/filters.toml. Latency: one image (batch 1) after a warm-up, "
             "decoding excluded; throughput: batched, in ms per image.", "",
             "Accuracy to ROC-AUC are pooled over all n images, the labels the thresholds and the choice were made "
             "on, so they are optimistic. " + (
                 f"Held-out: the choice and the best-F1 threshold are picked on one half (n = {split['choose']}) "
                 f"and F1 is measured on the other (n = {split['held_out']})." if split.get("usable") else
                 "No held-out split (a half would lack positives or negatives): held-out columns are pooled too."),
             "",
             "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Latency p50 (ms) | Latency p95 (ms) | "
             "Throughput (ms/img) | Held-out F1 | Held-out F1 (best threshold of the other half) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model, result in models:
        latency = result.get("latency_ms") or {}
        seconds = result.get("seconds_per_image")
        held = result.get("held_out") or {}
        lines.append(f"| {model} | {three_decimals(result['accuracy'])} | {three_decimals(result['precision'])} | "
                     f"{three_decimals(result['recall'])} | {three_decimals(result['f1'])} | "
                     f"{three_decimals(result['roc_auc'])} | {one_decimal(latency.get('p50'))} | "
                     f"{one_decimal(latency.get('p95'))} | {one_decimal(seconds * 1000 if seconds else None)} | "
                     f"{three_decimals(held.get('f1'))} | {three_decimals(held.get('best_f1'))} |")
    set_names = sorted({name for _, result in models for name in (result.get("by_set") or {})})
    if len(set_names) > 1:
        lines += ["", "F1 (accuracy) by set:", "", "| Model | " + " | ".join(set_names) + " |",
                  "|---|" + "---:|" * len(set_names)]
        for model, result in models:
            cells = [f"{three_decimals(result['by_set'][name]['f1'])} "
                     f"({three_decimals(result['by_set'][name]['accuracy'])})" if name in result["by_set"] else "-"
                     for name in set_names]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
    if report.get("subset_votes"):
        lines += ["", "Best votes over subsets of models (ranked by F1 on the choose half):", "",
                  "| Models | Method | Accuracy | Precision | Recall | F1 | Held-out F1 | Throughput (ms/img, sum) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for vote in report["subset_votes"][:10]:
            lines.append(f"| {' + '.join(vote['models'])} | {vote['method']} | {three_decimals(vote['accuracy'])} | "
                         f"{three_decimals(vote['precision'])} | {three_decimals(vote['recall'])} | "
                         f"{three_decimals(vote['f1'])} | {three_decimals(vote.get('f1_held_out'))} | "
                         f"{one_decimal(vote['seconds_per_image'] * 1000)} |")
        choice = report["choice"]
        lines += ["", f"Choice (on the choose half): best single model `{choice['single']['model']}` "
                      f"(F1 {three_decimals(choice['single']['f1'])}, held-out "
                      f"{three_decimals(choice['single'].get('f1_held_out'))}); "
                      f"best vote {' + '.join(choice['vote']['models'])} "
                      f"({choice['vote']['method']}, F1 {three_decimals(choice['vote']['f1'])}, held-out "
                      f"{three_decimals(choice['vote'].get('f1_held_out'))}): F1 gain {choice['f1_gain']:+.3f} "
                      f"(held-out {choice.get('f1_gain_held_out', 0.0):+.3f}) for {choice['time_ratio']} times "
                      f"the time."]
    text = "\n".join(lines) + "\n"
    (set_dir(report["task"], report["on"]) / "evaluation.md").write_text(text)
    return text
