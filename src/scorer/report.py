import json

from ..common.io import file_sha256, iter_jsonl, write_json
from ..paths import DATA_DIR, FINAL_PAIRS, OUTPUT_DIR, SCORER_DIR
from .evaluate import (BASELINES_DIR, baseline_exclusions, baseline_scores, ceiling_votes, eval_data,
                       evaluate_scores, pair_key, paired_difference, scored_pairs, subset_accuracy)
from .latency import LATENCY_FILE, load_latency


def load_runs() -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((SCORER_DIR / "runs").glob("*/metrics.json"))]


def run_scores(name: str) -> dict[str, float]:
    return {row["image_id"]: row["score"] for row in iter_jsonl(SCORER_DIR / "runs" / name / "scores.jsonl")}


def load_latencies() -> dict[str, dict]:
    scorer = load_latency(LATENCY_FILE)
    latencies = {**scorer.get("runs", {}), **scorer.get("baselines", {})}
    for path in sorted(BASELINES_DIR.glob("*.latency.json")):
        latencies[path.name.removesuffix(".latency.json")] = load_latency(path)
    return latencies


def interval(result: dict) -> str:
    low, high = result.get("ci95") or (None, None)
    return f"{result['accuracy']} [{low}; {high}]" if result.get("accuracy") is not None else "-"


def label_version() -> dict:
    review_dir = OUTPUT_DIR / "review"
    applied = sorted(review_dir.glob("round-*/applied.json"))
    if FINAL_PAIRS.exists() and applied:
        current = file_sha256(FINAL_PAIRS)
        rounds = [int(path.parent.name.removeprefix("round-")) for path in applied
                  if json.loads(path.read_text(encoding="utf-8")).get("pairs_sha256") == current]
        if rounds:
            last = max(rounds)
            reviewed = {row["id"] for number in range(1, last + 1)
                        for row in iter_jsonl(review_dir / f"round-{number:02d}" / "selected.jsonl")}
            return {"adaptive": True, "status": f"reviewed labels (rounds 1-{last})", "reviewed_samples": reviewed}
    if FINAL_PAIRS.resolve() != (DATA_DIR / "pairs.jsonl").resolve():
        return {"adaptive": None, "status": f"labels from {FINAL_PAIRS} (review rounds not found)",
                "reviewed_samples": set()}
    return {"adaptive": False, "status": "original labels", "reviewed_samples": set()}


def test_subsets(test_pairs: list[dict], models: dict[str, dict[str, float]], baseline_names: list[str],
                 selected: str | None, rankings: dict[str, dict], reviewed: set[str]) -> dict:
    directional = [pair for pair in test_pairs if pair["p_a"] != 0.5]
    common = directional
    for name in baseline_names + ([selected] if selected else []):
        common = scored_pairs(common, models[name])
    common_keys = dict.fromkeys(map(pair_key, common), 1)
    ceiling = ceiling_votes(test_pairs, rankings)
    unreviewed = dict.fromkeys((pair_key(pair) for pair in directional if pair["id"] not in reviewed), 1)
    subsets = {}
    for name, scores in models.items():
        subsets[name] = {"common": subset_accuracy(test_pairs, scores, common_keys),
                         "ceiling": subset_accuracy(test_pairs, scores, ceiling),
                         "unreviewed": subset_accuracy(test_pairs, scores, unreviewed) if reviewed else None}
    return {"common_pairs": len(common_keys), "ceiling_pairs": len(ceiling), "unreviewed_pairs": len(unreviewed),
            "reviewed_test_pairs": len(directional) - len(unreviewed), "models": subsets}


def subset_lines(subsets: dict, test_accuracy: dict, human_ceiling, labels: dict) -> list[str]:
    reviewed = bool(labels["reviewed_samples"])
    lines = ["", "## Test subsets (every model on the same pairs)", "",
             f"Common pairs: the {subsets['common_pairs']} test pairs scored by every baseline and the selected run "
             f"(baselines compared on one pair set). Ceiling pairs: the {subsets['ceiling_pairs']} test pairs the "
             f"human ceiling ({human_ceiling}) is computed on; 'vote-weighted' counts each pair as often as the "
             f"ceiling does, the number to compare with it.", ""]
    header = "| model | test, all pairs | common pairs | ceiling pairs | ceiling pairs, vote-weighted |"
    rule = "|---|---|---|---|---|"
    if reviewed:
        lines[-2] += (f" Unreviewed pairs: the {subsets['unreviewed_pairs']} test pairs of samples no review round "
                      f"chose.")
        header, rule = header + " unreviewed pairs |", rule + "---|"
    lines += [header, rule]
    for name, result in sorted(subsets["models"].items(), key=lambda item: -(item[1]["common"]["accuracy"] or 0)):
        row = (f"| {name} | {test_accuracy.get(name)} | {result['common']['accuracy']} | "
               f"{result['ceiling']['accuracy']} ({result['ceiling']['pairs']}) | "
               f"{result['ceiling']['weighted_accuracy']} |")
        if reviewed:
            row += f" {result['unreviewed']['accuracy']} ({result['unreviewed']['pairs']}) |"
        lines.append(row)
    return lines


def report(version: str = "all") -> dict:
    pairs, rankings = eval_data(version)
    runs = load_runs()
    all_baseline_scores = baseline_scores()
    excluded = baseline_exclusions()
    baselines = {name: evaluate_scores(scores, pairs, rankings) for name, scores in all_baseline_scores.items()}
    selected = max(runs, key=lambda run: run["ensemble"]["dev"]["accuracy"] or 0)["name"] if runs else None
    labels = label_version()

    lines = []
    if labels["adaptive"] is not False:
        lines += [f"**Adaptive test labels ({labels['status']}).** The samples reviewed were chosen with the "
                  "out-of-fold predictions of mlp-siglip, test samples included, so the reviewed test labels "
                  "favour that model family: compare models on the unreviewed test pairs (Test subsets) and with "
                  "the original labels, and never select on test.", ""]
    lines += ["## Our scorer runs (ensemble over seeds; seed mean +- sd in brackets)", "",
              "| run | status | dev | test (95% CI) | test pairs | test per-sample mean | test seeds | test confident "
              "| test top-1 | best epochs |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for run in sorted(runs, key=lambda run: -(run["ensemble"]["dev"]["accuracy"] or 0)):
        dev, test, seeds = run["ensemble"]["dev"], run["ensemble"]["test"], run["seed_summary"]
        lines.append(f"| {run['name']} | {'selected' if run['name'] == selected else 'for comparison'} | "
                     f"{dev['accuracy']} | {interval(test)} | {test['pairs']} | "
                     f"{test.get('sample_mean_accuracy', '-')} | "
                     f"{seeds['test_mean']} +- {seeds['test_sd']} | "
                     f"{test['confident_accuracy']} | {test['top1']} (chance {test['top1_chance']}) | "
                     f"{[row['best_epoch'] for row in run['seeds']]} |")
    lines += ["", "## Zero-shot baselines (none uses our labels)", "",
              "Each on the pairs it scored (see Test subsets for one common pair set); excluded edits: rows without "
              "a valid score (null, or a VLM answer that could not be parsed).", "",
              "| baseline | dev | test (95% CI) | test pairs | test per-sample mean | test confident | test top-1 "
              "| excluded edits |",
              "|---|---|---|---|---|---|---|---|"]
    for name, result in sorted(baselines.items(), key=lambda item: -(item[1]["test"]["accuracy"] or 0)):
        dev, test = result["dev"], result["test"]
        lines.append(f"| {name} | {dev['accuracy'] if dev['pairs'] else '-'} | {interval(test)} | {test['pairs']} | "
                     f"{test['sample_mean_accuracy']} | {test['confident_accuracy']} | "
                     f"{test['top1']} (chance {test['top1_chance']}) | {excluded.get(name, 0)} |")

    human_path = SCORER_DIR / "baselines.json"
    human = json.loads(human_path.read_text(encoding="utf-8")).get("human", {}) if human_path.exists() else {}
    test_human = human.get("test", {})
    models = {run["name"]: run_scores(run["name"]) for run in runs}
    models.update(all_baseline_scores)
    test_accuracy = {run["name"]: run["ensemble"]["test"]["accuracy"] for run in runs}
    test_accuracy.update({name: result["test"]["accuracy"] for name, result in baselines.items()})
    subsets = test_subsets(pairs.get("test", []), models, sorted(all_baseline_scores), selected, rankings,
                           labels["reviewed_samples"])
    lines += subset_lines(subsets, test_accuracy, test_human.get("annotator_vs_other_two"), labels)

    differences = {}
    if selected:
        selected_scores = models[selected]
        for name, scores in all_baseline_scores.items():
            differences[name] = paired_difference(pairs.get("test", []), selected_scores, scores)
        lines += ["", f"## {selected} minus each baseline (test, same pairs)", "",
                  "| baseline | pairs | difference (95% CI) |", "|---|---|---|"]
        for name, result in sorted(differences.items(), key=lambda item: -(item[1]["difference"] or 0)):
            low, high = result["ci95"]
            lines.append(f"| {name} | {result['pairs']} | {result['difference']} [{low}; {high}] |")

    latencies = load_latencies()
    if latencies:
        lines += ["", "## Latency of one request (2 edits of a pair, batch 1, after warm-up)", "",
                  "| model | kind | median ms | p90 ms | peak GPU memory GB (all GPUs used) | GPUs used | GPU "
                  "| test accuracy |",
                  "|---|---|---|---|---|---|---|---|"]
        run_names = {run["name"] for run in runs}
        for name, latency in sorted(latencies.items(), key=lambda item: item[1]["median_ms"]):
            lines.append(f"| {name} | {'our run' if name in run_names else 'zero-shot'} | {latency['median_ms']} | "
                         f"{latency['p90_ms']} | {latency.get('peak_gpu_memory_gb')} | "
                         f"{latency.get('gpus_used', '-')} | {latency.get('gpu') or latency.get('device')} | "
                         f"{test_accuracy.get(name, '-')} |")

    if test_human.get("annotator_vs_other_two") is not None:
        lines += ["", f"Human ceiling (test): one annotator agrees with the other two (when they agree) on "
                      f"{test_human['annotator_vs_other_two']} of the votes, counted on {subsets['ceiling_pairs']} "
                      f"of the test pairs only; model accuracy on those pairs is in Test subsets."]
    (SCORER_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = {"selected": selected, "human": human,
              "labels": {"adaptive_test_labels": labels["adaptive"], "status": labels["status"],
                         "reviewed_samples": len(labels["reviewed_samples"])},
              "runs": {run["name"]: {"dev": run["ensemble"]["dev"]["accuracy"],
                                     "test": run["ensemble"]["test"]["accuracy"],
                                     "test_ci95": run["ensemble"]["test"]["ci95"],
                                     "test_pairs": run["ensemble"]["test"]["pairs"],
                                     "test_sample_mean": run["ensemble"]["test"].get("sample_mean_accuracy"),
                                     **run["seed_summary"]}
                       for run in runs},
              "baselines": {name: {"dev": result["dev"]["accuracy"], "test": result["test"]["accuracy"],
                                   "test_ci95": result["test"]["ci95"], "test_pairs": result["test"]["pairs"],
                                   "test_sample_mean": result["test"]["sample_mean_accuracy"],
                                   "excluded_edits": excluded.get(name, 0)}
                            for name, result in baselines.items()},
              "test_subsets": subsets, "selected_minus_baseline": differences, "latency": latencies}
    write_json(SCORER_DIR / "report.json", result)
    return result
