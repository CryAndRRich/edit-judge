CPU_LIMIT = 20


def pick_device(prefer: str | None = None) -> str:
    if prefer:
        return prefer
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def check_heavy_run(device: str, n_items: int | None, allow_cpu: bool = False) -> None:
    if device == "cuda" or allow_cpu:
        return
    if n_items is None or n_items > CPU_LIMIT:
        raise SystemExit(f"no GPU here ({device}): heavy runs go to Kaggle. Use --limit {CPU_LIMIT} or less for a "
                         f"local smoke test (or --allow-cpu if the run was explicitly approved).")
