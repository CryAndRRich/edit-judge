import argparse
import json
import logging
import sys

from .build import DELETE_FLAG, MIN_EDITS, MIN_SIDE, Builder, DatasetProtected, prune


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.process",
                                     description="Build the dataset from the raw crawl and normalize its images.")
    parser.add_argument("command", choices=["build", "prune", "cycle", "normalize", "pack"])
    parser.add_argument("--dry-run", action="store_true", help="build, normalize: report without writing")
    parser.add_argument("--rebuild", action="store_true",
                        help="build: recreate data/samples from all of data/raw/ "
                             "(only valid while no raw files were pruned)")
    parser.add_argument(DELETE_FLAG, dest="allow_full_rebuild", action="store_true",
                        help="build, cycle: allow a full build, which deletes data/images and the build indexes "
                             "(refused anyway while data/images holds the final dataset)")
    parser.add_argument("--min-edits", type=int, default=MIN_EDITS)
    parser.add_argument("--min-side", type=int, default=MIN_SIDE, help="minimum shorter side of every image, in px")
    parser.add_argument("--regenerate-mineo-pairing", action="store_true",
                        help="rebuild data/raw/mineo/pairing.csv from the rules (discards manual corrections)")
    parser.add_argument("--source", action="append", help="prune/cycle: source name (prune: repeatable)")
    parser.add_argument("--batch", type=int, default=100, help="cycle: threads per round")
    parser.add_argument("--min-free-gb", type=float, default=15.0, help="cycle: stop below this free disk space")
    parser.add_argument("--max-minutes", type=float, default=30.0, help="cycle: total time budget")
    parser.add_argument("--round-minutes", type=float, default=3.0,
                        help="cycle: download time per round before building and pruning")
    parser.add_argument("--max-side", type=int, default=1024, help="normalize: longest image side, in px")
    parser.add_argument("--quality", type=int, default=92, help="normalize: JPEG quality")
    parser.add_argument("--workers", type=int, help="normalize: parallel processes (default: CPU count - 1)")
    parser.add_argument("--out", help="pack: zip file to write (default: work/exports/editjudge-data.zip)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    try:
        stats = run_command(args, parser)
    except DatasetProtected as exc:
        logging.error("refused: %s", exc)
        return 2
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def run_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if args.command == "build":
        if args.dry_run:
            print("note: --dry-run does not record decisions; "
                  "counts include already-decided candidates only on rebuild")
        stats = Builder(args.min_edits, args.min_side, args.regenerate_mineo_pairing).run(
            write=not args.dry_run, rebuild=args.rebuild, allow_full_rebuild=args.allow_full_rebuild)
    elif args.command == "prune":
        stats = prune(args.source)
    elif args.command == "pack":
        from pathlib import Path

        from .pack import pack
        stats = pack(Path(args.out) if args.out else None)
    elif args.command == "normalize":
        from .normalize import normalize
        stats = normalize(args.max_side, args.quality, args.workers, args.dry_run)
    else:
        if not args.source or len(args.source) != 1:
            parser.error("cycle needs exactly one --source")
        from .cycle import cycle
        stats = cycle(args.source[0], args.batch, args.min_free_gb, args.max_minutes, args.round_minutes,
                      args.allow_full_rebuild)
    return stats


if __name__ == "__main__":
    sys.exit(main())
