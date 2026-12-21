import logging
import os
import threading
from pathlib import Path

from ..catalog import WEB_DIR
from .editing_model import EditingModel
from .imageops import to_array, to_image

log = logging.getLogger("studio.models")

CACHE_DIR = Path(os.environ.get("EJ_WEB_CACHE") or WEB_DIR / "studio" / ".cache")
ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
ESRGAN_MAX_SIDE = int(os.environ.get("EJ_WEB_ESRGAN_MAX_SIDE", "512"))


def missing_mps_op(error: Exception) -> bool:
    message = str(error).lower()
    if "out of memory" in message:
        return False
    return (isinstance(error, NotImplementedError) or "not implemented" in message
            or "not currently implemented" in message)


class RealESRGAN(EditingModel):
    backend = "real"
    max_side = ESRGAN_MAX_SIDE
    _model = None
    _device = None
    _lock = threading.Lock()

    @classmethod
    def weights(cls) -> Path:
        path = CACHE_DIR / "models" / "RealESRGAN_x4plus.pth"
        if not path.exists():
            import requests
            path.parent.mkdir(parents=True, exist_ok=True)
            log.info("downloading Real-ESRGAN x4plus weights (64 MB) from %s", ESRGAN_URL)
            partial = path.with_suffix(".part")
            with requests.get(ESRGAN_URL, stream=True, timeout=60) as response:
                response.raise_for_status()
                with open(partial, "wb") as out:
                    for chunk in response.iter_content(1 << 20):
                        out.write(chunk)
            partial.rename(path)
        return path

    @classmethod
    def load(cls):
        if cls._model is None:
            import torch
            from spandrel import ModelLoader
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            model = ModelLoader().load_from_file(str(cls.weights())).eval()
            cls._model, cls._device = model.to(device), device
            log.info("Real-ESRGAN x4plus loaded on %s", device)
        return cls._model

    def edit(self, image, route):
        import torch
        with self._lock:
            model = self.load()
            tensor = torch.from_numpy(to_array(image)).permute(2, 0, 1).unsqueeze(0)
            try:
                with torch.inference_mode():
                    output = model(tensor.to(self._device))
            except (NotImplementedError, RuntimeError) as error:
                if self._device != "mps" or not missing_mps_op(error):
                    raise
                log.warning("Real-ESRGAN on %s failed (%s); falling back to the CPU", self._device, error)
                RealESRGAN._model, RealESRGAN._device = model.to("cpu"), "cpu"
                with torch.inference_mode():
                    output = RealESRGAN._model(tensor)
            array = output.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
            del output, tensor
            if RealESRGAN._device == "mps":
                torch.mps.empty_cache()
            elif RealESRGAN._device == "cuda":
                torch.cuda.empty_cache()
        return to_image(array)
