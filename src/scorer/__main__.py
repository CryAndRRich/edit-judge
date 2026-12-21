import argparse
import json


def parse_shard(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    index, count = (int(part) for part in text.split("/"))
    if not 0 <= index < count:
        raise SystemExit(f"bad shard {text!r}: expected i/n with 0 <= i < n")
    return index, count


def split_names(text: str | None) -> list[str] | None:
    return [name.strip() for name in text.split(",") if name.strip()] if text else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.scorer", description="Train and evaluate the edit scorer.")
    parser.add_argument("command", choices=["list", "embed", "baselines", "train", "latency", "report", "reward",
                                                      "rewards", "oof"])
    parser.add_argument("--round", type=int, help="oof: review round 1..5")
    parser.add_argument("--backbones", help="embed: comma-separated backbones (default: all)")
    parser.add_argument("--gpus", type=int, help="embed: one process per GPU (default: run here)")
    parser.add_argument("--model", help="reward: the reward model")
    parser.add_argument("--models", help="rewards: comma-separated reward models, in this order")
    parser.add_argument("--split", default="test", help="reward, rewards: the split to score (default test)")
    parser.add_argument("--text", help="instruction or request (default: the config's)")
    parser.add_argument("--version", help="ranking version: all, v1 or v2 (default: the config's; v1, v2 need work/)")
    parser.add_argument("--limit", type=int, help="embed: samples; reward, rewards: edits per model")
    parser.add_argument("--max-hours", type=float, help="reward, rewards: stop before the next batch after this")
    parser.add_argument("--shard", help="embed, reward, rewards: i/n, this process's share")
    parser.add_argument("--device")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="embed, latency, reward: allow a large run without a GPU")
    parser.add_argument("--workers", type=int, help="embed: DataLoader workers (default 4 on a GPU, else 0)")
    parser.add_argument("--run", action="append", help="train, latency: only these runs")
    parser.add_argument("--output-name", help="train: save one configured run under a new name (preserve the baseline)")
    parser.add_argument("--pairs", type=int, help="latency: requests timed (default 50)")
    parser.add_argument("--config", default="configs/scorer.toml")
    return parser


def list_command(args, cfg, version, text_kind, parser):
    from .backbones import BACKBONES
    from .rewards import REWARD_MODELS
    return {"backbones": sorted(BACKBONES), "runs": [run["name"] for run in cfg.get("runs", [])],
            "reward_models": list(REWARD_MODELS)}


def embed_command(args, cfg, version, text_kind, parser):
    from .embed import embed, embed_on_gpus
    backbones = split_names(args.backbones) or cfg.get("embed", {}).get("backbones")
    if args.gpus:
        return embed_on_gpus(backbones, args.limit, args.gpus)
    return embed(backbones, version, args.limit, args.device, args.allow_cpu, args.workers, parse_shard(args.shard))


def baselines_command(args, cfg, version, text_kind, parser):
    from .evaluate import baselines
    report = baselines(version, text_kind)
    return {"human": report["human"], "excluded_edits": report["excluded_edits"],
            "baselines": {name: {split: metrics[split]["accuracy"] for split in metrics}
                          for name, metrics in report["baselines"].items()}}


def oof_command(args, cfg, version, text_kind, parser):
    if args.round is None:
        parser.error("oof requires --round")
    from .oof import run
    return run(args.round, args.config, args.device, args.allow_cpu, args.max_hours)


def train_command(args, cfg, version, text_kind, parser):
    from .train import train_run
    runs = [run for run in cfg.get("runs", []) if not args.run or run["name"] in args.run]
    if args.run and len(runs) != len(set(args.run)):
        parser.error(f"unknown run in {args.run}; configured: {[run['name'] for run in cfg.get('runs', [])]}")
    if args.output_name:
        from ..rank.review.common import safe_key
        safe_key(args.output_name)
        if len(runs) != 1:
            parser.error("--output-name requires exactly one selected --run")
        runs = [{**runs[0], "name": args.output_name}]
    result = []
    for run in runs:
        result.append(train_run(run, cfg.get("train"), version, args.device))
        print(json.dumps(result[-1]), flush=True)
    return result


def latency_command(args, cfg, version, text_kind, parser):
    from .latency import LATENCY_PAIRS, scorer_latency
    return scorer_latency(args.run, args.pairs or LATENCY_PAIRS, args.device, args.allow_cpu, text_kind=text_kind)


def report_command(args, cfg, version, text_kind, parser):
    from .report import report
    return report(version)


def reward_command(args, cfg, version, text_kind, parser):
    if not args.model:
        parser.error("reward needs --model")
    from .rewards import get_reward_model
    from .rewards.base import run
    return run(get_reward_model(args.model), args.split, text_kind, args.limit, args.device, args.allow_cpu,
               parse_shard(args.shard), args.max_hours)


def rewards_command(args, cfg, version, text_kind, parser):
    from .rewards import REWARD_MODELS, run_all
    return run_all(split_names(args.models) or list(REWARD_MODELS), args.split, text_kind, args.max_hours or 10.0,
                   args.limit, parse_shard(args.shard))


COMMANDS = {"list": list_command, "embed": embed_command, "baselines": baselines_command, "oof": oof_command,
            "train": train_command, "latency": latency_command, "report": report_command,
            "reward": reward_command, "rewards": rewards_command}


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    from .train import load_config
    cfg = load_config(args.config)
    version = args.version or cfg.get("version", "all")
    text_kind = args.text or cfg.get("train", {}).get("text", "instruction")
    if args.command != "list":
        from .data import ensure_duplicates
        ensure_duplicates()
    result = COMMANDS[args.command](args, cfg, version, text_kind, parser)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    if isinstance(result, dict) and result.get("failed"):
        raise SystemExit(f"failed: {result['failed']}")


if __name__ == "__main__":
    main()
