import argparse
import json

from . import prompts
from .clients import CLIENTS, get_client
from .complete import complete, merge
from .run import reparse, run
from .stats import agree, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.instructions", description="Analyse edit requests with a VLM.")
    parser.add_argument("command", choices=["list", "run", "stats", "agree", "reparse", "complete", "merge"])
    parser.add_argument("--client")
    parser.add_argument("--prompt", default="analyze")
    parser.add_argument("--version", type=int, help="prompt version (default: the latest)")
    parser.add_argument("--sample", type=int, help="run: fixed random subset of N requests")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="run: allow a large run without a GPU (approved runs only)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--shard", help="run: I/N, this process takes requests I, I+N, I+2N, ... (0 <= I < N)")
    parser.add_argument("--max-hours", type=float, help="run: stop before the next batch after H hours")
    parser.add_argument("--run", action="append", help="stats/agree: CLIENT:PROMPT, e.g. qwen2.5-vl-7b:analyze_v2")
    args = parser.parse_args(argv)

    if args.command == "list":
        result = {"clients": sorted(CLIENTS), "prompts": {name: prompts.versions(name)
                                                          for name in ("analyze", "categorize")}}
    elif args.command == "run":
        if not args.client:
            parser.error("run needs --client")
        shard = None
        if args.shard:
            shard_index, shard_count = (int(part) for part in args.shard.split("/"))
            if not 0 <= shard_index < shard_count:
                parser.error("--shard must be I/N with 0 <= I < N")
            shard = (shard_index, shard_count)
        result = run(get_client(args.client), args.prompt, args.version, args.limit, args.sample, args.seed,
                     args.device, args.allow_cpu, args.max_tokens, shard, args.max_hours)
    elif args.command in ("complete", "merge"):
        if not args.client:
            parser.error(f"{args.command} needs --client")
        if args.command == "merge":
            result = merge(args.client)
        else:
            result = complete(get_client(args.client), args.max_hours, args.device, args.allow_cpu, args.max_tokens,
                              args.limit)
    elif args.command in ("stats", "reparse"):
        if not args.run:
            parser.error(f"{args.command} needs --run CLIENT:PROMPT")
        result = (stats if args.command == "stats" else reparse)(args.run[0])
    else:
        if not args.run or len(args.run) != 2:
            parser.error("agree needs two --run")
        result = agree(*args.run)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
