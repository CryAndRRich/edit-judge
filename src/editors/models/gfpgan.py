import contextlib
import hashlib
import sys
import tarfile

from ...paths import MODELS_DIR
from ..base import Editor
from .fetch import download, forget_modules, release_file

URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
SIZE_BYTES = 348632874
FACE_MODELS = {
    "detection_Resnet50_Final.pth":
        ("https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth", 109497761),
    "parsing_parsenet.pth":
        ("https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth", 85331193),
}
BASICSR_URL = "https://files.pythonhosted.org/packages/source/b/basicsr/basicsr-1.4.2.tar.gz"
BASICSR_SHA256 = "b89b595a87ef964cda9913b4d99380ddb6554c965577c0c10cb7b78e31301e87"
BASICSR_BYTES = 172524
UPSCALE = 1
WEIGHT = 0.5


def patch_torchvision() -> None:
    try:
        import torchvision.transforms.functional_tensor  # noqa
    except ImportError:
        import torchvision.transforms.functional as functional
        sys.modules["torchvision.transforms.functional_tensor"] = functional


def basicsr_code():
    folder = MODELS_DIR / "basicsr-1.4.2"
    if not (folder / "basicsr" / "version.py").exists():
        archive = release_file(BASICSR_URL, MODELS_DIR, BASICSR_BYTES)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != BASICSR_SHA256:
            archive.unlink()
            raise RuntimeError(f"{archive}: sha256 {digest}, expected {BASICSR_SHA256}")
        with tarfile.open(archive) as tar:
            tar.extractall(MODELS_DIR, filter="data")
        archive.unlink()
    return folder


class GFPGAN(Editor):
    name = "gfpgan"
    local_dirs = ("gfpgan", "basicsr-1.4.2")
    download_gb = 0.55
    model_id = URL
    tasks = ("restore",)
    uses_mask = False
    install = ("--no-deps gfpgan==1.3.8 facexlib==0.3.0",
               "filterpy==1.4.5")
    settings = {"weights": "GFPGANv1.4.pth (release v1.3.0)", "arch": "clean", "channel_multiplier": 2,
                "upscale": UPSCALE, "bg_upsampler": None, "weight": WEIGHT, "detector": "retinaface_resnet50",
                "parse": "parsenet", "dtype": "fp32", "prompt": "ignored"}

    def fetch(self) -> None:
        download(URL, SIZE_BYTES)
        basicsr_code()
        for url, size in FACE_MODELS.values():
            release_file(url, MODELS_DIR / "gfpgan" / "weights", size)

    def load(self, device: str) -> None:
        import torch

        folder = str(basicsr_code())
        forget_modules("basicsr", "gfpgan", "facexlib")
        if folder in sys.path:
            sys.path.remove(folder)
        sys.path.insert(0, folder)
        patch_torchvision()
        from gfpgan import GFPGANer

        self.torch = torch
        weights = download(URL, SIZE_BYTES)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(MODELS_DIR):
            self.restorer = GFPGANer(model_path=str(weights), upscale=UPSCALE, arch="clean", channel_multiplier=2,
                                     bg_upsampler=None, device=torch.device(device))
        for file_name, (_, size) in FACE_MODELS.items():
            path = MODELS_DIR / "gfpgan" / "weights" / file_name
            found = path.stat().st_size
            if found != size:
                path.unlink()
                raise RuntimeError(f"{path}: got {found} bytes, expected {size}")

    def edit(self, image, mask, prompt: str, seed: int = 0):
        import numpy as np
        from PIL import Image

        self.torch.manual_seed(seed)
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        restored = self.restorer.enhance(bgr, has_aligned=False, only_center_face=False, paste_back=True,
                                         weight=WEIGHT)[2]
        return Image.fromarray(np.ascontiguousarray(restored[:, :, ::-1]))
