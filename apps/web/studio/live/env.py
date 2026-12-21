import logging
import os
import sys

from ..catalog import REPO_ROOT

BACKEND = os.environ.get("EJ_WEB_BACKEND", "auto").lower()


def add_repo_path() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def use_real() -> bool:
    if BACKEND == "mock":
        return False
    if BACKEND == "real":
        return True
    return cuda_available()


def prefer_ipv4() -> None:
    import socket
    if getattr(socket.getaddrinfo, "prefers_ipv4", False):
        return
    resolve = socket.getaddrinfo

    def ipv4_first(*args, **kwargs):
        return sorted(resolve(*args, **kwargs), key=lambda address: address[0] != socket.AF_INET)

    ipv4_first.prefers_ipv4 = True
    socket.getaddrinfo = ipv4_first


QUIET_WARNINGS = (
    "torch.meshgrid", "xFormers is not available", "The parameter 'pretrained' is deprecated",
    "Arguments other than a weight enum", "Defaulting to unsafe serialization",
)


def quiet_libraries() -> None:
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    for message in QUIET_WARNINGS:
        warnings.filterwarnings("ignore", message=f".*{message}")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logging.getLogger("accelerate").setLevel(logging.WARNING)
    try:
        from diffusers.utils import logging as diffusers_logging
        from transformers.utils import logging as transformers_logging
        diffusers_logging.set_verbosity_error()
        diffusers_logging.disable_progress_bar()
        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
    except ImportError:
        pass


def server_defaults() -> None:
    if use_real():
        prefer_ipv4()
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        cache = REPO_ROOT / "work" / "hf_cache"
        os.environ.setdefault("HF_HOME", str(cache))
        os.environ.setdefault("TORCH_HOME", str(cache / "torch"))
        quiet_libraries()


def free_gb() -> float:
    import torch
    free, _ = torch.cuda.mem_get_info()
    return free / 1e9
