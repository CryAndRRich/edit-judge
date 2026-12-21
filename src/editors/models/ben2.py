from ..base import Editor

REPO = "PramaLLC/BEN2"
REVISION = "e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f"
BACKGROUND = (255, 255, 255)


class BEN2(Editor):
    name = "ben2"
    repos = (REPO,)
    download_gb = 0.4
    model_id = f"{REPO}@{REVISION[:7]}"
    tasks = ("formatting",)
    ops = ("cutout",)
    uses_mask = False
    settings = {"size": 1024, "refine_foreground": False, "autocast": "fp16", "background": "white"}

    def fetch(self) -> None:
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPO, "BEN2.py", revision=REVISION)
        hf_hub_download(REPO, "model.safetensors", revision=REVISION)

    def load(self, device: str) -> None:
        import importlib.util

        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        code = hf_hub_download(REPO, "BEN2.py", revision=REVISION)
        weights = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
        spec = importlib.util.spec_from_file_location("ben2_hf", code)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.BEN_Base()
        self.model.load_state_dict(load_file(weights), strict=True)
        self.model.to(device).eval()

    def edit(self, image, mask, prompt: str, seed: int = 0):
        from PIL import Image

        cutout = self.model.inference(image.copy(), refine_foreground=False)
        canvas = Image.new("RGB", cutout.size, BACKGROUND)
        canvas.paste(cutout.convert("RGB"), mask=cutout.getchannel("A"))
        return canvas
