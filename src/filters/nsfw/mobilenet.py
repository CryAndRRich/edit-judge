import fcntl
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from ...paths import MODELS_DIR
from ..base import Detector
from .opennsfw2 import tf_memory_growth

URL = "https://github.com/GantMan/nsfw_model/releases/download/1.2.0/mobilenet_v2_140_224.1.zip"
LABELS = ["drawings", "hentai", "neutral", "porn", "sexy"]
POSITIVE = [1, 3, 4]


def download_model(folder, requests) -> None:
    folder.parent.mkdir(parents=True, exist_ok=True)
    with open(folder.parent / f".{folder.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if list(folder.rglob("saved_model.pb")):
            return
        staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}-", dir=folder.parent))
        try:
            zip_path = staging / "model.zip"
            with requests.get(URL, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                with open(zip_path, "wb") as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
            extracted = staging / "model"
            with zipfile.ZipFile(zip_path) as archive:
                members = archive.namelist()
                if any(not (extracted / member).resolve().is_relative_to(extracted.resolve()) for member in members):
                    raise ValueError("unsafe path in the model zip")
                archive.extractall(extracted)
            shutil.rmtree(folder, ignore_errors=True)
            os.replace(extracted, folder)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


class MobileNetNSFW(Detector):
    task, name, model_id, batch_size = "nsfw", "mobilenet", URL, 32
    install = ("tensorflow>=2.20,<2.22 opennsfw2[keras3]==0.19.0",)

    def load(self, device):
        import numpy as np
        import requests
        tf = tf_memory_growth()
        self.np, self.tf = np, tf
        folder = MODELS_DIR / "mobilenet_v2_140_224"
        download_model(folder, requests)
        model_dir = next(folder.rglob("saved_model.pb")).parent
        if (model_dir / "class_labels.txt").read_text().split() != LABELS:
            raise ValueError("unexpected class order in the checkpoint")
        self.tf_device = "/GPU:0" if device == "cuda" else "/CPU:0"
        with tf.device(self.tf_device):
            self.model = tf.saved_model.load(str(model_dir))
        self.fn = self.model.signatures["serving_default"]
        self.input_name = next(iter(self.fn.structured_input_signature[1]))

    def score(self, images):
        batch = self.np.stack([self.np.asarray(image.resize((224, 224), resample=0), dtype=self.np.float32) / 255.0
                               for image in images])
        with self.tf.device(self.tf_device):
            probs = next(iter(self.fn(**{self.input_name: self.tf.convert_to_tensor(batch)}).values())).numpy()
        return self.np.clip(probs[:, POSITIVE].sum(axis=1), 0, 1).tolist()
