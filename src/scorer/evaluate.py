from collections import defaultdict

import numpy as np

from ..common.io import iter_jsonl, write_json, write_jsonl
from ..paths import SCORER_DIR
from .data import load_pairs, load_rankings
from .embed import load_embeddings

CONFIDENT = 0.8
EVAL_SPLITS = ("dev", "test")
SIMILARITY_BASELINES = {"clip-score": "clip-l14", "pickscore": "pickscore", "siglip": "siglip", "hpsv2.1": "hpsv2"}
BASELINES_DIR = SCORER_DIR / "baselines"


def hit(score_a: float, score_b: float, a_wins: bool) -> float:
    return 0.5 if score_a == score_b else float((score_a > score_b) == a_wins)


def mean_or_none(values) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def bootstrap_ci(per_sample: dict[str, list[float]], n_boot: int = 1000, seed: int = 0) -> list:
    sums = np.array([sum(hits) for hits in per_sample.values()])
    counts = np.array([len(hits) for hits in per_sample.values()])
    if len(sums) < 2:
        return [None, None]
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    accuracy = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [round(float(value), 4) for value in np.percentile(accuracy, [2.5, 97.5])]


def top1(pairs: list[dict], scores: dict[str, float], rankings: dict[str, dict]) -> dict:
    hits, chance = [], []
    for sample_id in sorted({pair["id"] for pair in pairs}):
        ranking = rankings.get(sample_id, {})
        order = ranking.get("ranking")
        if not order or any(f"{sample_id}/{key}" not in scores for key in order):
            continue
        final_best = set(ranking.get("best") or order[:1])
        sample_scores = {key: scores[f"{sample_id}/{key}"] for key in order}
        best = [key for key in order if sample_scores[key] == max(sample_scores.values())]
        hits.append(len(final_best.intersection(best)) / len(best))
        chance.append(len(final_best) / len(order))
    return {"top1_samples": len(hits), "top1": mean_or_none(hits), "top1_chance": mean_or_none(chance)}


def scored_pairs(pairs: list[dict], scores: dict[str, float]) -> list[dict]:
    return [pair for pair in pairs
            if f"{pair['id']}/{pair['a']}" in scores and f"{pair['id']}/{pair['b']}" in scores]


def pair_hit(pair: dict, scores: dict[str, float]) -> float:
    return hit(scores[f"{pair['id']}/{pair['a']}"], scores[f"{pair['id']}/{pair['b']}"], pair["winner"] == pair["a"])


def pair_metrics(pairs: list[dict], scores: dict[str, float], rankings: dict[str, dict]) -> dict:
    neutral_samples = {pair["id"] for pair in pairs if pair["p_a"] == 0.5}
    neutral_pairs = sum(pair["p_a"] == 0.5 for pair in scored_pairs(pairs, scores))
    pairs = [pair for pair in pairs if pair["p_a"] != 0.5]
    per_sample, by_source, confident = defaultdict(list), defaultdict(list), []
    weighted_hits = weight_total = 0.0
    for pair in scored_pairs(pairs, scores):
        pair_result = pair_hit(pair, scores)
        per_sample[pair["id"]].append(pair_result)
        by_source[rankings.get(pair["id"], {}).get("source") or "unknown"].append(pair_result)
        weight = abs(2 * pair["p_a"] - 1)
        weighted_hits += weight * pair_result
        weight_total += weight
        if max(pair["p_a"], 1 - pair["p_a"]) >= CONFIDENT:
            confident.append(pair_result)
    hits = [pair_result for sample_hits in per_sample.values() for pair_result in sample_hits]
    return {"pairs": len(hits), "neutral_pairs": neutral_pairs, "accuracy": mean_or_none(hits),
            "ci95": bootstrap_ci(per_sample), "samples": len(per_sample),
            "sample_mean_accuracy": mean_or_none([sum(sample_hits) / len(sample_hits)
                                                  for sample_hits in per_sample.values()]),
            "weighted_accuracy": round(weighted_hits / weight_total, 4) if weight_total else None,
            "confident_pairs": len(confident), "confident_accuracy": mean_or_none(confident),
            "by_source": {source: {"pairs": len(source_hits), "accuracy": mean_or_none(source_hits)}
                          for source, source_hits in sorted(by_source.items())},
            **top1([pair for pair in pairs if pair["id"] not in neutral_samples], scores, rankings)}


def paired_difference(pairs: list[dict], scores_a: dict[str, float], scores_b: dict[str, float],
                      n_boot: int = 1000, seed: int = 0) -> dict:
    per_sample = defaultdict(lambda: [0.0, 0.0, 0])
    for pair in scored_pairs(scored_pairs(pairs, scores_a), scores_b):
        if pair["p_a"] == 0.5:
            continue
        totals = per_sample[pair["id"]]
        totals[0] += pair_hit(pair, scores_a)
        totals[1] += pair_hit(pair, scores_b)
        totals[2] += 1
    if not per_sample:
        return {"pairs": 0, "difference": None, "ci95": [None, None]}
    table = np.array(list(per_sample.values()))
    difference = (table[:, 0].sum() - table[:, 1].sum()) / table[:, 2].sum()
    draws = np.random.default_rng(seed).integers(0, len(table), size=(n_boot, len(table)))
    resampled = (table[draws, 0].sum(axis=1) - table[draws, 1].sum(axis=1)) / table[draws, 2].sum(axis=1)
    return {"pairs": int(table[:, 2].sum()), "difference": round(float(difference), 4),
            "ci95": [round(float(value), 4) for value in np.percentile(resampled, [2.5, 97.5])]}


def eval_data(version: str = "all") -> tuple[dict[str, list[dict]], dict[str, dict]]:
    pairs = defaultdict(list)
    for pair in load_pairs(version):
        pairs[pair["split"]].append(pair)
    return dict(pairs), load_rankings(version)


def evaluate_scores(scores: dict[str, float], pairs: dict[str, list[dict]], rankings: dict[str, dict],
                    splits=EVAL_SPLITS) -> dict:
    return {split: pair_metrics(pairs.get(split, []), scores, rankings) for split in splits}


def pair_key(pair: dict) -> tuple[str, str, str]:
    return pair["id"], pair["a"], pair["b"]


def annotator_votes(pair: dict, rankings: dict[str, dict]) -> dict[str, bool]:
    return {slot: order.index(pair["a"]) < order.index(pair["b"])
            for slot, order in rankings.get(pair["id"], {}).get("rankings", {}).items()}


def ceiling_votes(pairs: list[dict], rankings: dict[str, dict]) -> dict[tuple[str, str, str], int]:
    counts = {}
    for pair in pairs:
        if pair["p_a"] == 0.5:
            continue
        votes = annotator_votes(pair, rankings)
        count = sum(1 for slot in votes
                    if len(votes) - 1 >= 2 and len({vote for other, vote in votes.items() if other != slot}) == 1)
        if count:
            counts[pair_key(pair)] = count
    return counts


def subset_accuracy(pairs: list[dict], scores: dict[str, float], weights: dict[tuple, float]) -> dict:
    kept = [pair for pair in scored_pairs(pairs, scores) if pair_key(pair) in weights]
    hits = [pair_hit(pair, scores) for pair in kept]
    total = sum(weights[pair_key(pair)] for pair in kept)
    return {"pairs": len(kept), "accuracy": mean_or_none(hits),
            "weighted_accuracy": round(sum(weights[pair_key(pair)] * pair_hit_value
                                           for pair, pair_hit_value in zip(kept, hits)) / total, 4) if total else None}


def human_agreement(pairs: list[dict], rankings: dict[str, dict]) -> dict:
    with_final, leave_one_out = [], []
    for pair in pairs:
        if pair["p_a"] == 0.5:
            continue
        votes = annotator_votes(pair, rankings)
        for slot, prefers_a in votes.items():
            with_final.append(prefers_a == (pair["winner"] == pair["a"]))
            others = {other: vote for other, vote in votes.items() if other != slot}
            if len(others) >= 2 and len(set(others.values())) == 1:
                leave_one_out.append(prefers_a == next(iter(others.values())))
    return {"annotator_vs_final": mean_or_none(with_final), "annotator_vs_other_two": mean_or_none(leave_one_out),
            "votes": len(with_final), "votes_with_agreeing_others": len(leave_one_out),
            "ceiling_pairs": len(ceiling_votes(pairs, rankings)),
            "split_pairs": sum(pair["p_a"] != 0.5 for pair in pairs)}


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(first @ second) / norm if norm > 0 else 0.0


def similarity_name(name: str, text_kind: str) -> str:
    return name if text_kind == "instruction" else f"{name}-{text_kind}"


def similarity_scores(text_kind: str = "instruction") -> dict[str, dict[str, float]]:
    out = {}
    for name, backbone in SIMILARITY_BASELINES.items():
        images, texts = load_embeddings(backbone, "images"), load_embeddings(backbone, f"texts-{text_kind}")
        if images and texts:
            out[name] = {image_id: cosine(vector, texts[image_id.split("/")[0]])
                         for image_id, vector in images.items()
                         if not image_id.endswith("/original") and image_id.split("/")[0] in texts}
    return out


def valid_score(row: dict) -> bool:
    score = row.get("score")
    return score is not None and np.isfinite(score) and row.get("parsed") is not False


def baseline_rows():
    for path in sorted(BASELINES_DIR.glob("*.jsonl")):
        name = path.name.split(".part-")[0].removesuffix(".jsonl")
        for row in iter_jsonl(path):
            yield name, row


def baseline_scores() -> dict[str, dict[str, float]]:
    out = defaultdict(dict)
    for name, row in baseline_rows():
        if valid_score(row):
            out[name][row["image_id"]] = row["score"]
    return dict(out)


def baseline_exclusions() -> dict[str, int]:
    tried, valid = defaultdict(set), defaultdict(set)
    for name, row in baseline_rows():
        tried[name].add(row["image_id"])
        if valid_score(row):
            valid[name].add(row["image_id"])
    return {name: len(image_ids - valid[name]) for name, image_ids in sorted(tried.items())}


def baselines(version: str = "all", text_kind: str = "instruction") -> dict:
    for name, scores in similarity_scores(text_kind).items():
        write_jsonl(BASELINES_DIR / f"{similarity_name(name, text_kind)}.jsonl",
                    ({"image_id": image_id, "score": round(score, 6)} for image_id, score in sorted(scores.items())))
    pairs, rankings = eval_data(version)
    report = {"version": version, "text": text_kind,
              "human": {split: human_agreement(pairs.get(split, []), rankings) for split in EVAL_SPLITS},
              "baselines": {name: evaluate_scores(scores, pairs, rankings)
                            for name, scores in baseline_scores().items()},
              "excluded_edits": baseline_exclusions()}
    write_json(SCORER_DIR / "baselines.json", report)
    return report
