import argparse
import itertools
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from ..common.io import iter_jsonl
from ..paths import PROVENANCE, RANKING_DIR
from .merge import load, read_results

UPVOTE_REF = re.compile(r"-e(\d+)_")
P_MIN, P_MAX = 0.5, 0.95


def sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))


def log_odds(probability: float) -> float:
    return math.log(probability / (1 - probability))


def upvote_orders(ids: set[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    orders, sources = {}, {}
    for record in iter_jsonl(PROVENANCE):
        if record["id"] not in ids:
            continue
        sources[record["id"]] = record["source"]
        if record["source"] == "realedit":
            rank = {Path(edit["image"]).stem: int(UPVOTE_REF.search(edit["ref"]).group(1)) for edit in record["edits"]}
            orders[record["id"]] = sorted(rank, key=rank.get)
    return orders, sources


def votes_of(sample_records: dict) -> tuple[dict[str, list[str]], dict[str, str]]:
    ranked, skipped = {}, {}
    for slot, record in sample_records.items():
        if record["skipped"]:
            skipped[slot] = record["skip_reason"]
        else:
            ranked[slot] = record["ranking"]
    return ranked, skipped


def pair_signs(ranking: list[str], keys: list[str]) -> dict[tuple[str, str], int]:
    pos = {key: index for index, key in enumerate(ranking)}
    return {(first, second): 1 if pos[first] < pos[second] else -1 for first, second in itertools.combinations(keys, 2)}


def estimate_weights(units: list[dict[str, int]], iterations: int = 1000) -> tuple[dict, dict]:
    shared, agreed = Counter(), Counter()
    for unit in units:
        for first, second in itertools.combinations(sorted(unit), 2):
            shared[(first, second)] += 1
            agreed[(first, second)] += unit[first] == unit[second]
    voters = sorted({voter for unit in units for voter in unit})
    links = defaultdict(list)
    for (first, second), count in shared.items():
        correlation = 2 * agreed[(first, second)] / count - 1
        links[first].append((second, count, correlation))
        links[second].append((first, count, correlation))
    skill = dict.fromkeys(voters, 0.3)
    for _ in range(iterations):
        largest_change = 0.0
        for voter in voters:
            numerator = sum(count * correlation * skill[other] for other, count, correlation in links[voter])
            denominator = sum(count * skill[other] ** 2 for other, count, _ in links[voter])
            updated = min(max(numerator / denominator, 0.0), 2 * P_MAX - 1) if denominator else 0.0
            largest_change = max(largest_change, abs(updated - skill[voter]))
            skill[voter] = updated
        if largest_change < 1e-12:
            break
    accuracy = {voter: (1 + skill[voter]) / 2 for voter in voters}
    weights = {voter: log_odds(accuracy[voter]) if accuracy[voter] > P_MIN else 0.0 for voter in voters}
    return weights, accuracy


def best_order(keys: list[str], logp: dict[tuple[str, str], float], tie: list[str]) -> list[str]:
    size = len(keys)
    full = (1 << size) - 1
    gain = [[logp[(keys[row], keys[column])] if row != column else 0.0 for column in range(size)]
            for row in range(size)]
    rank_of = {key: row for row, key in enumerate(tie)}

    @cache
    def solve(mask: int) -> tuple[float, tuple[int, ...]]:
        if mask == full:
            return 0.0, ()
        best = None
        for index in sorted((index for index in range(size) if not mask >> index & 1),
                            key=lambda index: rank_of[keys[index]]):
            immediate = sum(gain[index][other] for other in range(size) if other != index and not mask >> other & 1)
            rest, order = solve(mask | 1 << index)
            if best is None or immediate + rest > best[0] + 1e-12:
                best = (immediate + rest, (index, *order))
        return best

    return [keys[row] for row in solve(0)[1]]


@dataclass
class VoterModel:
    weights: dict[str, float]
    accuracy: dict[str, float]
    noisy: set[str]
    reference_weight: float
    stand_in_weight: float


@dataclass
class Tally:
    status: Counter = field(default_factory=Counter)
    stand_ins: Counter = field(default_factory=Counter)
    hard_replaced: int = 0
    pairs_of_ranked: int = 0
    confidences: list = field(default_factory=list)
    final_equals_upvote: list = field(default_factory=lambda: [0, 0])
    upvote_agrees_with_team: list = field(default_factory=lambda: [0, 0])


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.rank finalize",
                                     description="Turn the merged team rankings into final rankings and soft labels.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--reviews", type=Path, help="overlay completed review rounds from this private review root")
    parser.add_argument("--community-weight", type=float, default=0.5,
                        help="weight of the upvote order, as a multiple of the median human weight")
    parser.add_argument("--stand-in", choices=("none", "upvote"), default="none",
                        help="replace the missing results of assigned slots by the upvote order (RealEdit only)")
    parser.add_argument("--min-accuracy", type=float, default=0.0,
                        help="with --stand-in: members with a lower estimated accuracy are replaced too")
    parser.add_argument("--hard-margin", type=float, default=0.0,
                        help="with --stand-in: pairs with |P - 0.5| at most this take the upvote order")
    return parser.parse_args(argv)


def fit_voters(samples: dict, keys: dict, settings: argparse.Namespace) -> VoterModel:
    units = [{voter: pair_signs(ranking, keys[sid])[pair] for voter, ranking in ranked.items()}
             for sid, (ranked, skipped) in samples.items() if not skipped
             for pair in itertools.combinations(keys[sid], 2)]
    weights, accuracy = estimate_weights(units)
    noisy = ({voter for voter in weights if accuracy[voter] < settings.min_accuracy}
             if settings.stand_in != "none" else set())
    kept = [weight for voter, weight in weights.items() if voter not in noisy and weight > 0]
    if not kept:
        raise SystemExit("no member has an estimated accuracy above 0.5 (after leaving out the noisy members), so "
                         "the upvote order and stand-in weights cannot be set: finalize needs results from at least "
                         "2 members who ranked the same samples")
    typical = statistics.median(kept)
    return VoterModel(weights, accuracy, noisy, settings.community_weight * typical, typical)


def pair_probabilities(keys: list[str], active: dict, ref: list[str] | None, n_stand: int, model: VoterModel,
                       hard_margin: float, tally: Tally) -> tuple[dict, set]:
    signs = {voter: pair_signs(ranking, keys) for voter, ranking in active.items()}
    ref_signs = pair_signs(ref, keys) if ref else {}
    upvote_weight = model.reference_weight + model.stand_in_weight * n_stand
    prob, hard_pairs = {}, set()
    for first, second in itertools.combinations(keys, 2):
        team_logit = sum(model.weights[voter] * signs[voter][(first, second)] for voter in active)
        prob[(first, second)] = sigmoid(team_logit + upvote_weight * ref_signs.get((first, second), 0))
        tally.pairs_of_ranked += 1
        if ref and hard_margin > 0 and abs(prob[(first, second)] - 0.5) <= hard_margin:
            prob[(first, second)] = sigmoid(model.stand_in_weight * ref_signs[(first, second)])
            hard_pairs.add((first, second))
            tally.hard_replaced += 1
        if ref and team_logit != 0:
            tally.upvote_agrees_with_team[0] += (team_logit > 0) == (ref_signs[(first, second)] > 0)
            tally.upvote_agrees_with_team[1] += 1
    return prob, hard_pairs


def decide_sample(base: dict, keys: list[str], ranked: dict, skipped: dict, assigned: set, ref: list[str] | None,
                  model: VoterModel, settings: argparse.Namespace, tally: Tally) -> tuple[dict, list[dict]]:
    base = {**base, "rankings": dict(ranked), "skips": skipped}
    missing = sorted(assigned - set(ranked) - set(skipped)) if settings.stand_in != "none" else []
    replaced = sorted(voter for voter in {*ranked, *skipped} if voter in model.noisy)
    if missing:
        base["stand_ins"] = missing
    if replaced:
        base["replaced"] = replaced
    active = {voter: ranking for voter, ranking in ranked.items() if voter not in model.noisy}
    counted_skips = [voter for voter in skipped if voter not in model.noisy]
    if counted_skips or (missing and not ref) or not (active or ref):
        status = "skipped" if counted_skips else "missing"
        tally.status[status] += 1
        return {**base, "status": status, "ranking": None}, []
    n_stand = len(missing) + (len(replaced) if ref else 0)
    tally.stand_ins[n_stand] += 1
    prob, hard_pairs = pair_probabilities(keys, active, ref, n_stand, model, settings.hard_margin, tally)
    logp = {}
    for (first, second), first_wins in prob.items():
        logp[(first, second)] = math.log(max(first_wins, 1e-12))
        logp[(second, first)] = math.log(max(1 - first_wins, 1e-12))
    order = best_order(keys, logp, ref or keys)
    position = {edit: index for index, edit in enumerate(order)}
    adjacent = [prob[(upper, lower)] if (upper, lower) in prob else 1 - prob[(lower, upper)]
                for upper, lower in zip(order, order[1:])]
    human_weight = sum(model.weights[voter] for voter in active)
    status = "ranked" if human_weight > 0 or n_stand else "reference only" if ref else "no information"
    tally.status[status] += 1
    confidence = round(sum(adjacent) / len(adjacent), 3)
    tally.confidences.append(confidence)
    if ref:
        tally.final_equals_upvote[0] += order == ref
        tally.final_equals_upvote[1] += 1
    row = {**base, "status": status, "ranking": order, "confidence": confidence, "upvote_order": ref}
    pair_rows = [{"id": base["id"], "a": first, "b": second, "p_a": round(first_wins, 4),
                  "winner": first if position[first] < position[second] else second, "status": status,
                  **({"hard": True} if (first, second) in hard_pairs else {})}
                 for (first, second), first_wins in prob.items()]
    return row, pair_rows


def ratio(counts: list[int]) -> float | None:
    return round(counts[0] / counts[1], 3) if counts[1] else None


def build_summary(settings: argparse.Namespace, n_samples: int, model: VoterModel, tally: Tally) -> dict:
    def slot_number(voter: str) -> int:
        return int(voter[1:])

    confidences = tally.confidences
    return {
        "version": settings.version,
        "samples": n_samples,
        "status": dict(tally.status),
        "voters": {voter: {"accuracy": round(model.accuracy[voter], 3), "weight": round(model.weights[voter], 3)}
                   for voter in sorted(model.weights, key=slot_number)},
        "upvote_order_weight": round(model.reference_weight, 3),
        "stand_in": {"mode": settings.stand_in, "weight_per_missing_slot": round(model.stand_in_weight, 3),
                     "min_accuracy": settings.min_accuracy, "replaced_members": sorted(model.noisy, key=slot_number),
                     "hard_margin": settings.hard_margin, "hard_pairs_replaced": tally.hard_replaced,
                     "pairs_of_ranked_samples": tally.pairs_of_ranked,
                     "ranked_samples_by_stand_ins": {str(count): samples
                                                     for count, samples in sorted(tally.stand_ins.items())}}
        if settings.stand_in != "none" else None,
        "confidence": {"mean": round(statistics.mean(confidences), 3) if confidences else None,
                       "quartiles": [round(quartile, 3) for quartile in statistics.quantiles(confidences, n=4)]
                       if len(confidences) >= 2 else None},
        "final_equals_upvote_order": ratio(tally.final_equals_upvote),
        "upvote_order_agrees_with_team_pairs": ratio(tally.upvote_agrees_with_team),
    }


def print_summary(summary: dict, out: Path) -> None:
    print(f"{summary['samples']} samples: {summary['status']}")
    print("voter accuracy (weight): " + ", ".join(f"{voter} {values['accuracy']} ({values['weight']})"
                                                  for voter, values in summary["voters"].items()))
    print(f"upvote order weight {summary['upvote_order_weight']}; confidence {summary['confidence']}")
    print(f"upvote order agrees with the team on {summary['upvote_order_agrees_with_team_pairs']} of pairs; "
          f"final ranking equals the upvote order in {summary['final_equals_upvote_order']} of RealEdit samples")
    print(f"wrote {out}/rankings.jsonl, pairs.jsonl, summary.json")


def main(argv: list[str] | None = None) -> None:
    settings = parse_args(argv)
    chunk_of, team, keys = load(settings.version)
    records, _, _ = read_results(settings.version, chunk_of, team, keys)
    upvotes, sources = upvote_orders(set(chunk_of))
    samples = {sid: votes_of(records.get(sid, {})) for sid in chunk_of}
    model = fit_voters(samples, keys, settings)

    out = RANKING_DIR / settings.version / "final"
    out.mkdir(exist_ok=True)
    tally = Tally()
    with open(out / "rankings.jsonl", "w") as rankings_file, open(out / "pairs.jsonl", "w") as pairs_file:
        for sid in chunk_of:
            ranked, skipped = samples[sid]
            base = {"id": sid, "source": sources.get(sid), "chunk": chunk_of[sid], "n_edits": len(keys[sid])}
            row, pair_rows = decide_sample(base, keys[sid], ranked, skipped, team[chunk_of[sid]], upvotes.get(sid),
                                           model, settings, tally)
            rankings_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            pairs_file.writelines(json.dumps(pair) + "\n" for pair in pair_rows)

    summary = build_summary(settings, len(chunk_of), model, tally)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if settings.reviews:
        from .review.apply import apply_final_directory
        apply_final_directory(out, settings.reviews)
    print_summary(summary, out)


if __name__ == "__main__":
    main()
