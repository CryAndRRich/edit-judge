from ..base import Editor
from .fetch import download

URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
SIZE_BYTES = 205803670
MODULO = 8


class Lama(Editor):
    name = "lama"
    model_id = URL
    tasks = ("remove",)
    settings = {"size": "original", "pad_modulo": MODULO}
    download_gb = 0.21

    def fetch(self) -> None:
        download(URL, SIZE_BYTES)

    def load(self, device: str) -> None:
        import torch
        self.torch, self.device = torch, device
        self.model = torch.jit.load(str(download(URL, SIZE_BYTES)), map_location=device).eval()

    def edit(self, image, mask, prompt: str, seed: int = 0):
        import numpy as np
        from PIL import Image

        torch = self.torch
        height, width = image.height, image.width
        pad_h, pad_w = -height % MODULO, -width % MODULO
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
        holes = (np.asarray(mask, dtype=np.float32)[None] > 0).astype(np.float32)
        pixels = np.pad(pixels, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric")
        holes = np.pad(holes, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric")
        with torch.inference_mode():
            result = self.model(torch.from_numpy(pixels)[None].to(self.device),
                                torch.from_numpy(holes)[None].to(self.device))
        result = result[0].permute(1, 2, 0).cpu().numpy()[:height, :width]
        return Image.fromarray(np.clip(result * 255, 0, 255).astype(np.uint8))
