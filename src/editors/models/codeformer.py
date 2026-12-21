import sys

from ..base import Editor
from .fetch import download, forget_modules, repository_code

REPO = "sczhou/CodeFormer"
COMMIT = "b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b"
RELEASE = f"https://github.com/{REPO}/releases/download/v0.1.0"
WEIGHTS = {"codeformer.pth": 376637898, "detection_Resnet50_Final.pth": 109497761, "parsing_parsenet.pth": 85331193}
FIDELITY = 0.7
UPSCALE = 1
DETECTOR = "retinaface_resnet50"
DETECT_SHORT_SIDE = 640
EYE_DISTANCE = 5


def weight_file(url: str, **_) -> str:
    return str(download(url, WEIGHTS[url.rsplit("/", 1)[1]]))


def import_repository(folder) -> None:
    import types

    package_dir = str(folder / "basicsr")
    loaded = sys.modules.get("basicsr")
    if loaded is None:
        package = types.ModuleType("basicsr")
        package.__path__ = [package_dir]
        sys.modules["basicsr"] = package
    elif list(getattr(loaded, "__path__", [])) != [package_dir]:
        raise RuntimeError(f"another basicsr is already imported ({loaded}); run CodeFormer in its own process")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


class CodeFormer(Editor):
    name = "codeformer"
    local_dirs = (f"CodeFormer-{COMMIT}",)
    download_gb = 0.6
    model_id = f"{RELEASE}/codeformer.pth (code {COMMIT[:7]})"
    tasks = ("restore",)
    uses_mask = False
    settings = {"fidelity_weight": FIDELITY, "upscale": UPSCALE, "detector": DETECTOR, "parsing": "parsenet",
                "face_size": 512, "detect_short_side": DETECT_SHORT_SIDE, "eye_dist_threshold": EYE_DISTANCE,
                "adain": True, "bg_upsampler": None, "face_upsample": False, "dtype": "fp32"}

    def fetch(self) -> None:
        repository_code(REPO, COMMIT)
        for file_name in WEIGHTS:
            weight_file(f"{RELEASE}/{file_name}")

    def load(self, device: str) -> None:
        import torch

        forget_modules("basicsr", "facelib")
        import_repository(repository_code(REPO, COMMIT))
        from basicsr.archs.codeformer_arch import CodeFormer as CodeFormerNet
        from basicsr.utils import img2tensor, tensor2img
        import facelib.detection as detection_package
        import facelib.detection.retinaface.retinaface as retinaface_module
        import facelib.parsing as parsing_package
        from facelib.utils.face_restoration_helper import FaceRestoreHelper
        from torchvision.transforms.functional import normalize

        retinaface_module.device = torch.device(device)
        detection_package.load_file_from_url = weight_file
        parsing_package.load_file_from_url = weight_file
        self.torch, self.device = torch, device
        self.img2tensor, self.tensor2img, self.normalize = img2tensor, tensor2img, normalize
        self.net = CodeFormerNet(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                 connect_list=["32", "64", "128", "256"]).to(device)
        checkpoint = torch.load(weight_file(f"{RELEASE}/codeformer.pth"), map_location="cpu", weights_only=True)
        self.net.load_state_dict(checkpoint["params_ema"])
        self.net.eval()
        self.helper = FaceRestoreHelper(UPSCALE, face_size=512, crop_ratio=(1, 1), det_model=DETECTOR,
                                        save_ext="png", use_parse=True, device=torch.device(device))

    def edit(self, image, mask, prompt: str, seed: int = 0):
        import numpy as np
        from PIL import Image

        helper = self.helper
        helper.clean_all()
        helper.read_image(np.ascontiguousarray(np.asarray(image)[:, :, ::-1]))
        helper.get_face_landmarks_5(only_center_face=False, resize=DETECT_SHORT_SIDE, eye_dist_threshold=EYE_DISTANCE)
        helper.align_warp_face()
        for cropped_face in helper.cropped_faces:
            face = self.img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
            self.normalize(face, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
            with self.torch.no_grad():
                output = self.net(face.unsqueeze(0).to(self.device), w=FIDELITY, adain=True)[0]
            restored = self.tensor2img(output, rgb2bgr=True, min_max=(-1, 1)).astype("uint8")
            helper.add_restored_face(restored, cropped_face)
        helper.get_inverse_affine(None)
        result = helper.paste_faces_to_input_image(upsample_img=None, draw_box=False)
        result = np.clip(result, 0, 255).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(result[:, :, ::-1]))
