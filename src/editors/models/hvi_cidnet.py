import sys

from ..base import Editor
from .fetch import repository_code

REPO = "Fediory/HVI-CIDNet"
COMMIT = "eb43d7d91e9a336c66856824ff9e4603ae41f408"
MODEL = "Fediory/HVI-CIDNet-Generalization"
REVISION = "51481ef2546f870060c43eb6d6525399f5b3d2d3"
WEIGHTS = "model.safetensors"
SIZE_BYTES = 7920332
MODULO = 8
ALPHA_S = 1.0
ALPHA_I = 1.0
GAMMA = 1.0


class HVICIDNet(Editor):
    name = "hvi-cidnet"
    repos = (MODEL,)
    local_dirs = (f"HVI-CIDNet-{COMMIT}",)
    download_gb = 0.05
    model_id = f"{MODEL}@{REVISION[:7]} (code {COMMIT[:7]})"
    tasks = ("enhance",)
    ops = ("light",)
    uses_mask = False
    settings = {"weights": "generalization", "alpha_s": ALPHA_S, "alpha_i": ALPHA_I, "gamma": GAMMA,
                "pad_modulo": MODULO, "dtype": "fp32"}

    def fetch(self) -> None:
        from huggingface_hub import hf_hub_download
        repository_code(REPO, COMMIT)
        hf_hub_download(MODEL, WEIGHTS, revision=REVISION)

    def load(self, device: str) -> None:
        import os

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        sys.path.insert(0, str(repository_code(REPO, COMMIT)))
        from net.CIDNet import CIDNet

        weights_path = hf_hub_download(MODEL, WEIGHTS, revision=REVISION)
        if os.path.getsize(weights_path) != SIZE_BYTES:
            raise RuntimeError(f"{weights_path}: {os.path.getsize(weights_path)} bytes, expected {SIZE_BYTES}")
        model = CIDNet()
        model.load_state_dict(load_file(weights_path), strict=True)
        model.trans.alpha_s = ALPHA_S
        model.trans.alpha = ALPHA_I
        model.trans.gated = True
        model.trans.gated2 = True
        self.model = model.to(device).eval()
        self.torch, self.device = torch, device

    def edit(self, image, mask, prompt: str, seed: int = 0):
        import numpy as np
        from PIL import Image

        torch = self.torch
        height, width = image.height, image.width
        pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)
        pixels = pixels.permute(2, 0, 1)[None].to(self.device)
        pixels = torch.nn.functional.pad(pixels, (0, -width % MODULO, 0, -height % MODULO), mode="reflect")
        with torch.inference_mode():
            result = self.model(pixels ** GAMMA)
        result = result.clamp(0, 1)[0, :, :height, :width].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((result * 255).round().astype(np.uint8))
