import argparse
import csv
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..common.io import iter_jsonl
from ..paths import RANKING_DIR, SAMPLES_JSONL


def load(version: str):
    manifest = json.loads((RANKING_DIR / version / "manifest.json").read_text())
    chunk_of = {sid: chunk for chunk, ids in manifest["chunks"].items() for sid in ids}
    team = defaultdict(set)
    with open(RANKING_DIR / version / "assignments.csv") as stream:
        for row in csv.DictReader(stream):
            team[row["chunk"]].add(row["annotator"])
    keys = {sample["id"]: sorted(Path(edit["image"]).stem for edit in sample["edits"])
            for sample in iter_jsonl(SAMPLES_JSONL) if sample["id"] in chunk_of}
    return chunk_of, team, keys


def read_results(version: str, chunk_of: dict, team: dict, keys: dict):
    records, names, seconds, errors = defaultdict(dict), defaultdict(Counter), defaultdict(list), []
    for path in sorted((RANKING_DIR / version / "results").glob("R*/*.json")):
        slot, document = path.parent.name, json.loads(path.read_text(encoding="utf-8"))
        if slot not in team.get(document["chunk"], ()):
            errors.append(f"{path}: {slot} is not assigned to {document['chunk']}")
            continue
        names[slot][document["annotator"]] += 1
        for sid, record in document["records"].items():
            if chunk_of.get(sid) != document["chunk"]:
                errors.append(f"{path}: sample {sid} is not in {document['chunk']}")
            elif sid in records and slot in records[sid]:
                errors.append(f"{path}: sample {sid} appears twice for {slot}")
            elif not record["skipped"] and sorted(record["ranking"] or []) != keys[sid]:
                errors.append(f"{path}: sample {sid} has an incomplete or invalid ranking")
            elif record["skipped"] and not (record.get("skip_reason") or "").strip():
                errors.append(f"{path}: sample {sid} is skipped without a reason")
            else:
                records[sid][slot] = record
                if record.get("seconds") is not None:
                    seconds[slot].append(record["seconds"])
    if errors:
        sys.exit("invalid results:\n" + "\n".join(errors[:30]))
    return records, names, seconds


def prefers(ranking: list[str], first: str, second: str) -> str:
    return first if ranking.index(first) < ranking.index(second) else second


def alpha_nominal(units: list[list[str]]) -> float | None:
    coincidences = Counter()
    for vals in units:
        raters = len(vals)
        if raters < 2:
            continue
        for first, second in itertools.permutations(range(raters), 2):
            coincidences[(vals[first], vals[second])] += 1 / (raters - 1)
    value_totals = Counter()
    for (value, _), weight in coincidences.items():
        value_totals[value] += weight
    total = sum(value_totals.values())
    if total < 2:
        return None
    observed = sum(weight for (value, other_value), weight in coincidences.items() if value != other_value) / total
    expected = sum(value_totals[value] * value_totals[other_value] for value in value_totals
                   for other_value in value_totals if value != other_value) / (total * (total - 1))
    return 1 - observed / expected if expected else None


def share(numerator: float, denominator: float, digits: int = 3) -> float | None:
    return round(numerator / denominator, digits) if denominator else None


@dataclass
class Agreement:
    pair_votes: defaultdict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    leave_one_out: defaultdict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    top1: defaultdict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    chance_top1: defaultdict = field(default_factory=lambda: defaultdict(float))
    units: list = field(default_factory=list)
    n_pairs: int = 0
    n_labelled: int = 0
    confidence: Counter = field(default_factory=Counter)
    status: Counter = field(default_factory=Counter)
    all_top1_same: int = 0
    three_ranked: int = 0


def count_pair(first: str, second: str, votes: dict[str, str], stats: Agreement) -> dict:
    stats.units.append([vote == first for vote in votes.values()])
    for first_slot, second_slot in itertools.combinations(sorted(votes), 2):
        stats.pair_votes[(first_slot, second_slot)][0] += votes[first_slot] == votes[second_slot]
        stats.pair_votes[(first_slot, second_slot)][1] += 1
    if len(votes) == 3:
        for slot in votes:
            others = [vote for other, vote in votes.items() if other != slot]
            if others[0] == others[1]:
                stats.leave_one_out[slot][0] += votes[slot] == others[0]
                stats.leave_one_out[slot][1] += 1
    counts = Counter(votes.values())
    first_votes, second_votes = counts[first], counts[second]
    stats.n_pairs += 1
    label = first if first_votes > second_votes else second if second_votes > first_votes else None
    if label:
        stats.n_labelled += 1
        stats.confidence[f"{max(first_votes, second_votes)}/{first_votes + second_votes}"] += 1
    return {"a": first, "b": second, "votes_a": first_votes, "votes_b": second_votes, "label": label,
            "confidence": round(max(first_votes, second_votes) / (first_votes + second_votes), 3) if label else None}


def write_labels(out: Path, chunk_of: dict, team: dict, keys: dict, records: dict) -> Agreement:
    stats = Agreement()
    with open(out / "rankings.jsonl", "w") as rankings_file, open(out / "pairs.jsonl", "w") as pairs_file:
        for sid in chunk_of:
            recs = records.get(sid, {})
            ranked = {slot: record["ranking"] for slot, record in recs.items() if not record["skipped"]}
            skipped = {slot: record["skip_reason"] for slot, record in recs.items() if record["skipped"]}
            missing = sorted(team[chunk_of[sid]] - set(recs))
            usable = len(ranked) >= 2 and len(skipped) < 2
            stats.status["usable" if usable else "skipped by 2 or more" if len(skipped) >= 2
                         else "fewer than 2 rankings"] += 1
            rankings_file.write(json.dumps({"id": sid, "chunk": chunk_of[sid], "n_edits": len(keys[sid]),
                                            "rankings": ranked, "skips": skipped, "missing": missing,
                                            "usable": usable}, ensure_ascii=False) + "\n")
            for slot, ranking in ranked.items():
                stats.top1[slot][0] += ranking[0] == keys[sid][0]
                stats.top1[slot][1] += 1
                stats.chance_top1[slot] += 1 / len(ranking)
            if len(ranked) == 3:
                stats.three_ranked += 1
                stats.all_top1_same += len({ranking[0] for ranking in ranked.values()}) == 1
            if not usable:
                continue
            for first, second in itertools.combinations(keys[sid], 2):
                votes = {slot: prefers(ranking, first, second) for slot, ranking in ranked.items()}
                pairs_file.write(json.dumps({"id": sid, **count_pair(first, second, votes, stats)}) + "\n")
    return stats


def slot_statistics(slots: list[str], records: dict, names: dict, seconds: dict, stats: Agreement) -> dict:
    per_slot = {}
    for slot in slots:
        shared = [votes for pair, votes in stats.pair_votes.items() if slot in pair]
        rec = [record for sample in records.values() for other, record in sample.items() if other == slot]
        if not rec:
            per_slot[slot] = {"names": {}, "samples": 0}
            continue
        per_slot[slot] = {
            "names": dict(names[slot]),
            "samples": len(rec),
            "skipped": sum(record["skipped"] for record in rec),
            "agreement_with_others": share(sum(votes[0] for votes in shared), sum(votes[1] for votes in shared)),
            "agreement_with_majority_of_other_two": share(*stats.leave_one_out[slot]),
            "median_seconds": round(statistics.median(seconds[slot]), 1) if seconds[slot] else None,
            "rank1_is_first_edit": share(*stats.top1[slot]),
            "rank1_is_first_edit_by_chance": share(stats.chance_top1[slot], stats.top1[slot][1]),
        }
    return per_slot


def print_summary(summary: dict, out: Path) -> None:
    def shown(value):
        return "-" if value is None else value

    print(f"{summary['samples']} samples: {summary['sample_status']}")
    print(f"{summary['pairs_of_usable_samples']} pairs in usable samples, {summary['pairs_labelled']} labelled; "
          f"confidence {summary['label_confidence']}")
    print(f"pairwise agreement {summary['pairwise_agreement']}, "
          f"Krippendorff alpha {summary['krippendorff_alpha_pairs']}, "
          f"same best edit by all three {summary['same_best_edit_all_three']}")
    print(f"{'slot':5}{'samples':>8}{'skip':>6}{'agree':>7}{'vs maj':>8}{'sec':>7}{'top=01':>8}{'chance':>8}  names")
    for slot, values in summary["annotators"].items():
        if not values["samples"]:
            print(f"{slot:5}{0:8}  (no results)")
            continue
        print(f"{slot:5}{values['samples']:8}{values['skipped']:6}{shown(values['agreement_with_others']):>7}"
              f"{values['agreement_with_majority_of_other_two'] or 0:8}{values['median_seconds'] or 0:7}"
              f"{shown(values['rank1_is_first_edit']):>8}{shown(values['rank1_is_first_edit_by_chance']):>8}"
              f"  {', '.join(values['names'])}")
    print(f"wrote {out}/rankings.jsonl, pairs.jsonl, summary.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.rank merge",
                                     description="Check the ranking results and measure annotator agreement.")
    parser.add_argument("--version", default="v1")
    args = parser.parse_args(argv)
    chunk_of, team, keys = load(args.version)
    records, names, seconds = read_results(args.version, chunk_of, team, keys)
    out = RANKING_DIR / args.version / "labels"
    out.mkdir(exist_ok=True)

    slots = sorted({slot for members in team.values() for slot in members}, key=lambda slot: int(slot[1:]))
    stats = write_labels(out, chunk_of, team, keys, records)
    alpha = alpha_nominal(stats.units)
    summary = {
        "version": args.version,
        "samples": len(chunk_of),
        "sample_status": dict(stats.status),
        "pairs_of_usable_samples": stats.n_pairs,
        "pairs_labelled": stats.n_labelled,
        "label_confidence": dict(stats.confidence),
        "pairwise_agreement": share(sum(votes[0] for votes in stats.pair_votes.values()),
                                    sum(votes[1] for votes in stats.pair_votes.values())),
        "krippendorff_alpha_pairs": round(alpha, 3) if alpha is not None else None,
        "same_best_edit_all_three": share(stats.all_top1_same, stats.three_ranked),
        "annotators": slot_statistics(slots, records, names, seconds, stats),
        "annotator_pair_agreement": {f"{first}-{second}": share(*votes)
                                     for (first, second), votes in sorted(stats.pair_votes.items())},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print_summary(summary, out)


if __name__ == "__main__":
    main()
