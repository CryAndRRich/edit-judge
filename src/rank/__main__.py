import sys

from . import chunks, export, finalize, merge


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m src.rank {plan,zip,app,results,merge,finalize,export,review-prepare,review-select,"
              "review-chunks,review-merge,review-apply,review-report,review-approve} ...")
        return
    if argv[0].startswith("review-"):
        from .review.cli import main as review_main
        review_main(argv)
    elif argv[0] == "merge":
        merge.main(argv[1:])
    elif argv[0] == "finalize":
        finalize.main(argv[1:])
    elif argv[0] == "export":
        export.main(argv[1:])
    else:
        chunks.main(argv)


if __name__ == "__main__":
    main()
