from ..base import Detector

EXPOSED = {"FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "BUTTOCKS_EXPOSED",
           "ANUS_EXPOSED"}


class NudeNet(Detector):
    task, name, model_id, batch_size = "nsfw", "nudenet", "nudenet==3.4.2 (320n.onnx)", 1
    install = ("onnxruntime-gpu[cuda,cudnn]>=1.21,<1.24", "--no-deps nudenet==3.4.2")

    def load(self, device):
        import importlib.util
        from pathlib import Path

        import onnxruntime as ort
        from nudenet import NudeDetector
        import numpy as np
        self.np = np
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        weights = Path(importlib.util.find_spec("nudenet").origin).parent / "320n.onnx"
        providers = (["CUDAExecutionProvider"] if device == "cuda" else []) + ["CPUExecutionProvider"]
        self.detector = NudeDetector.__new__(NudeDetector)
        self.detector.onnx_session = ort.InferenceSession(str(weights), providers=providers)
        self.detector.input_width = self.detector.input_height = 320
        self.detector.input_name = self.detector.onnx_session.get_inputs()[0].name
        if device == "cuda" and "CUDAExecutionProvider" not in self.detector.onnx_session.get_providers():
            raise RuntimeError("NudeNet fell back to the CPU: check onnxruntime-gpu")

    def score(self, images):
        out = []
        for image in images:
            bgr = self.np.ascontiguousarray(self.np.asarray(image)[:, :, ::-1])
            found = self.detector.detect(bgr)
            exposed = [float(detection["score"]) for detection in found if detection["class"] in EXPOSED]
            out.append(max(exposed, default=0.0))
        return out
