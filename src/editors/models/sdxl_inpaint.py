from ..base import Editor
from .fetch import pipeline_files

MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
LONG_SIDE = 1024
STRENGTH = {"background": 1.0}


def working_size(width: int, height: int, long_side: int = LONG_SIDE) -> tuple[int, int]:
    scale = long_side / max(width, height)
    return max(8, round(width * scale / 8) * 8), max(8, round(height * scale / 8) * 8)


class SDXLInpaint(Editor):
    name = "sdxl-inpaint"
    repos = (MODEL,)
    download_gb = 7.0
    model_id = f"{MODEL} (fp16 variant)"
    tasks = ("add_replace", "change_color")
    ops = ("add", "replace", "background", "recolor")
    settings_version = 2
    settings = {"long_side": LONG_SIDE, "steps": 20, "guidance": 8.0, "strength": 0.99,
                "strength_by_op": STRENGTH, "prompt": "plan"}

    def fetch(self) -> None:
        pipeline_files(MODEL, variant="fp16")

    def load(self, device: str) -> None:
        import torch
        from diffusers import AutoPipelineForInpainting

        self.torch, self.device = torch, device
        fp16 = device == "cuda"
        self.pipe = AutoPipelineForInpainting.from_pretrained(
            MODEL, torch_dtype=torch.float16 if fp16 else torch.float32, variant="fp16" if fp16 else None).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def edit(self, image, mask, prompt: str, seed: int = 0):
        from PIL import Image

        width, height = working_size(*image.size)
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        return self.pipe(prompt=prompt, image=image.resize((width, height), Image.Resampling.BICUBIC),
                         mask_image=mask.resize((width, height), Image.Resampling.NEAREST), height=height,
                         width=width, guidance_scale=8.0, num_inference_steps=20,
                         strength=STRENGTH.get(self.op, 0.99),
                         generator=generator).images[0]


EXTEND_SCALE = 1.5
MAX_EXTEND_SCALE = 3.0
OVERLAP = 16
DIRECTIONS = ("left", "right", "top", "bottom", "horizontal", "vertical", "all")
DIRECTION_SYNONYMS = {
    "up": "top", "upward": "top", "upwards": "top", "above": "top", "upper": "top", "top side": "top",
    "down": "bottom", "downward": "bottom", "downwards": "bottom", "below": "bottom", "lower": "bottom",
    "bottom side": "bottom", "left side": "left", "right side": "right",
    "sides": "horizontal", "both": "horizontal", "both sides": "horizontal", "left and right": "horizontal",
    "left-right": "horizontal", "horizontally": "horizontal", "wider": "horizontal", "width": "horizontal",
    "top and bottom": "vertical", "up and down": "vertical", "vertically": "vertical", "taller": "vertical",
    "height": "vertical", "every side": "all", "all sides": "all", "around": "all", "outward": "all",
    "outwards": "all", "everywhere": "all", "all directions": "all", "every direction": "all",
}


def extend_direction(direction: str | None) -> str | None:
    text = " ".join(str(direction or "").lower().replace("_", " ").split()).strip(" .")
    if not text:
        return "all"
    if text in DIRECTIONS:
        return text
    return DIRECTION_SYNONYMS.get(text)


def extended_canvas(image, direction: str, scale: float):
    from PIL import Image, ImageDraw

    if direction not in DIRECTIONS:
        raise ValueError(f"unknown extend direction {direction!r} (extend_direction maps the plan's words)")
    grow_x = direction in ("left", "right", "horizontal", "all")
    grow_y = direction in ("top", "bottom", "vertical", "all")
    width = round(image.width * scale) if grow_x else image.width
    height = round(image.height * scale) if grow_y else image.height
    left = {"left": width - image.width, "right": 0}.get(direction, (width - image.width) // 2)
    top = {"top": height - image.height, "bottom": 0}.get(direction, (height - image.height) // 2)
    canvas = image.resize((width, height), Image.Resampling.BICUBIC)
    canvas.paste(image, (left, top))
    mask = Image.new("L", (width, height), 255)
    inner = [left + (OVERLAP if left else 0), top + (OVERLAP if top else 0),
             left + image.width - (OVERLAP if left + image.width < width else 0),
             top + image.height - (OVERLAP if top + image.height < height else 0)]
    ImageDraw.Draw(mask).rectangle([inner[0], inner[1], inner[2] - 1, inner[3] - 1], fill=0)
    return canvas, mask, (left, top, left + image.width, top + image.height)


class SDXLOutpaint(SDXLInpaint):
    name = "sdxl-outpaint"
    uses_plan = True
    tasks = ("formatting",)
    ops = ("format",)
    uses_mask = False
    settings = {"long_side": LONG_SIDE, "steps": 20, "guidance": 8.0, "strength": 1.0, "overlap": OVERLAP,
                "default_scale": EXTEND_SCALE, "max_scale": MAX_EXTEND_SCALE, "prompt": "plan"}

    def applies(self, sample, plan) -> bool:
        return (sample["op"] == "format" and plan is not None and plan.get("action") == "extend"
                and extend_direction(plan.get("direction")) is not None)

    def edit(self, image, mask, prompt: str, seed: int = 0):
        from PIL import Image

        scale = self.plan.get("scale") or EXTEND_SCALE
        scale = min(max(scale, 1.1), MAX_EXTEND_SCALE)
        canvas, border, _ = extended_canvas(image, extend_direction(self.plan.get("direction")), scale)
        width, height = working_size(*canvas.size)
        generator = self.torch.Generator(device=self.device).manual_seed(seed)
        painted = self.pipe(prompt=self.plan.get("prompt") or prompt,
                            image=canvas.resize((width, height), Image.Resampling.BICUBIC),
                            mask_image=border.resize((width, height), Image.Resampling.NEAREST), height=height,
                            width=width, guidance_scale=8.0, num_inference_steps=20, strength=1.0,
                            generator=generator).images[0].resize(canvas.size, Image.Resampling.LANCZOS)
        self.keep_size = False
        return Image.composite(painted, canvas, border)
