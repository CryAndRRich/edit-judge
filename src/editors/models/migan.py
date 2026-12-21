from ..base import Editor
from .fetch import download

URL = "https://github.com/Sanster/models/releases/download/migan/migan_traced.pt"
SIZE_BYTES = 27048675
MD5 = "76eb3b1a71c400ee3290524f7a11b89c"
SIZE = 512
MARGIN = 128


class MIGAN(Editor):
    name = "migan"
    model_id = f"{URL} (md5 {MD5[:8]})"
    tasks = ("remove",)
    settings = {"size": SIZE, "crop_margin": MARGIN}
    download_gb = 0.03

    def fetch(self) -> None:
        download(URL, SIZE_BYTES)

    def load(self, device: str) -> None:
        import hashlib

        import torch
        path = download(URL, SIZE_BYTES)
        if hashlib.md5(path.read_bytes()).hexdigest() != MD5:
            raise RuntimeError(f"{path}: MD5 does not match {MD5}")
        self.torch, self.device = torch, device
        self.model = torch.jit.load(str(path), map_location=device).eval()

    def edit(self, image, mask, prompt: str, seed: int = 0):
        import numpy as np
        from PIL import Image

        torch = self.torch
        left, top, right, bottom = mask.getbbox()
        left, top = max(0, left - MARGIN), max(0, top - MARGIN)
        right, bottom = min(image.width, right + MARGIN), min(image.height, bottom + MARGIN)
        crop, crop_mask = image.crop((left, top, right, bottom)), mask.crop((left, top, right, bottom))
        scale = SIZE / max(crop.size)
        size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
        small = np.asarray(crop.resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 127.5 - 1
        holes = (np.asarray(crop_mask.resize(size, Image.Resampling.NEAREST)) > 120).astype(np.float32)
        pad = ((0, SIZE - size[1]), (0, SIZE - size[0]))
        small = np.pad(small, (*pad, (0, 0)), mode="symmetric")
        holes = np.pad(holes, pad, mode="symmetric")
        pixels = torch.from_numpy(small).permute(2, 0, 1)[None].to(self.device)
        holes_t = torch.from_numpy(holes)[None, None].to(self.device)
        with torch.inference_mode():
            out = self.model(torch.cat([0.5 - holes_t, pixels * (1 - holes_t)], dim=1))
        out = (out[0].permute(1, 2, 0) * 127.5 + 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        filled = Image.fromarray(out[:size[1], :size[0]]).resize(crop.size, Image.Resampling.BICUBIC)
        result = image.copy()
        result.paste(Image.composite(filled, crop, crop_mask), (left, top))
        return result
