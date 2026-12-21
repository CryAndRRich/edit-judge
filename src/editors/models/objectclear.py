import sys

from ..base import Editor
from .fetch import repository_code

REPO = "zjx0101/ObjectClear"
COMMIT = "c052d91ecd8772744a5ab97527441c813ab83009"
MODEL = "jixin0101/ObjectClear"
REVISION = "c73af80888dbd519819d0a521b5c8d0f3cda6859"
PROMPT = "remove the instance of object"
SHORT_SIDE = 512


def weights(fp16: bool) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL, revision=REVISION, ignore_patterns=(
        ["*model.safetensors", "*model.bin"] if fp16 else ["*.fp16.safetensors", "*.fp16.bin"]))


class ObjectClear(Editor):
    name = "objectclear"
    model_id = f"{MODEL}@{REVISION[:7]} (code {COMMIT[:7]})"
    tasks = ("remove",)
    settings = {"short_side": SHORT_SIDE, "steps": 20, "guidance": 2.5, "agf": True, "prompt": PROMPT}
    repos = (MODEL,)
    download_gb = 7.8

    def fetch(self) -> None:
        repository_code(REPO, COMMIT)
        weights(fp16=True)

    def load(self, device: str) -> None:
        import torch

        sys.path.insert(0, str(repository_code(REPO, COMMIT)))
        from objectclear.pipelines import ObjectClearPipeline
        from objectclear.utils import resize_by_short_side

        self.torch, self.device, self.resize = torch, device, resize_by_short_side
        fp16 = device == "cuda"
        self.pipe = ObjectClearPipeline.from_pretrained_with_custom_modules(
            weights(fp16), torch_dtype=torch.float16 if fp16 else torch.float32, apply_attention_guided_fusion=True,
            variant="fp16" if fp16 else None)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def edit(self, image, mask, prompt: str, seed: int = 0):
        from PIL import Image

        image = self.resize(image, SHORT_SIDE, resample=Image.BICUBIC)
        mask = self.resize(mask, SHORT_SIDE, resample=Image.NEAREST)
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        return self.pipe(prompt=PROMPT, image=image, mask_image=mask, generator=generator, num_inference_steps=20,
                         guidance_scale=2.5, height=image.height, width=image.width,
                         return_attn_map=False).images[0]
