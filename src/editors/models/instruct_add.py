from .. import TASKS
from ..base import Editor
from .fetch import pipeline_files

LONG_SIDE = 512


def working_size(width: int, height: int) -> tuple[int, int]:
    scale = LONG_SIDE / max(width, height)
    return max(8, round(width * scale / 8) * 8), max(8, round(height * scale / 8) * 8)


class InstructEdit(Editor):
    repo = ""
    revision = ""
    variant = None
    steps, guidance, image_guidance = 50, 7.0, 1.5
    tasks = TASKS
    uses_mask = False
    download_gb = 2.2

    def __init__(self):
        self.model_id = f"{self.repo}@{self.revision[:7]}"
        self.repos = (self.repo,)
        self.settings = {"long_side": LONG_SIDE, "steps": self.steps, "guidance": self.guidance,
                         "image_guidance": self.image_guidance, "scheduler": "EulerAncestral",
                         "prompt": "instruction"}

    def fetch(self) -> None:
        pipeline_files(self.repo, revision=self.revision, variant=self.variant, safety_checker=None)

    def load(self, device: str) -> None:
        import torch
        from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

        self.torch, self.device = torch, device
        self.pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            self.repo, revision=self.revision, variant=self.variant,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            safety_checker=None, requires_safety_checker=False).to(device)
        self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)

    def edit(self, image, mask, prompt: str, seed: int = 0):
        from PIL import Image

        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        return self.pipe(prompt, image=image.resize(working_size(*image.size), Image.Resampling.BICUBIC),
                         num_inference_steps=self.steps, guidance_scale=self.guidance,
                         image_guidance_scale=self.image_guidance, generator=generator).images[0]


class InstructAdd(InstructEdit):
    tasks = ("add_replace",)
    ops = ("add",)


class PaintByInpaint(InstructAdd):
    name = "paint-by-inpaint"
    repo = "paint-by-inpaint/add-finetuned-mb"
    revision = "bb8c6752143ec9fadebe6d9612d38d524f41d35a"
    steps, guidance, image_guidance = 50, 7.0, 1.5


class EraseDraw(InstructAdd):
    name = "erasedraw"
    download_gb = 4.3
    repo = "alpercanberk/erasedraw-v0.2"
    revision = "652876527032dd72d5b9d47cd9ed31670aa1f13d"
    steps, guidance, image_guidance = 10, 7.5, 1.0


class InstructPix2Pix(InstructEdit):
    name = "instruct-pix2pix"
    repo = "timbrooks/instruct-pix2pix"
    revision = "31519b5cb02a7fd89b906d88731cd4d6a7bbf88d"
    variant = "fp16"
    steps, guidance, image_guidance = 100, 7.5, 1.5


class MagicBrush(InstructEdit):
    name = "magicbrush"
    download_gb = 4.3
    repo = "vinesmsuic/magicbrush-jul7"
    revision = "d75a9f18439f67dbdc0ab113036f491ce2256c53"
    steps, guidance, image_guidance = 20, 7.0, 1.5


class RealEdit(InstructEdit):
    name = "realedit"
    download_gb = 4.3
    repo = "peter-sushko/RealEdit"
    revision = "49ae0e0507fe7a5ee30397aadd491414aecea45f"
    steps, guidance, image_guidance = 50, 7.5, 2.0
