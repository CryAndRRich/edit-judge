import hashlib
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from ..request.router import GEOMETRY_INTENTS, Route
from .editing_model import EditingModel
from .imageops import (
    blend,
    colorize,
    composite,
    cutout,
    detail_region,
    ellipse_mask,
    foreground_mask,
    gamma,
    hsv_to_rgb,
    inpaint,
    limit_size,
    outpaint,
    recolor,
    rgb_to_hsv,
    to_array,
    to_image,
)
from .local_esrgan import ESRGAN_MAX_SIDE, RealESRGAN
from .mock_recipes import apply_intents, geometry

REAL_MODELS_ENABLED = os.environ.get("EJ_WEB_REAL_MODELS", "1") != "0"


@dataclass(frozen=True)
class Profile:
    strength: float = 1.0
    softness: float = 0.0
    drift: float = 0.0
    work_side: int | None = None


GENERALIST_PROFILES = {
    "realedit": Profile(strength=0.85, softness=0.3, drift=0.05, work_side=512),
    "magicbrush": Profile(strength=0.7, softness=0.35, drift=0.1, work_side=512),
}


class GeneralistMock(EditingModel):
    def edit(self, image, route):
        profile = GENERALIST_PROFILES[self.model_id]
        size = image.size
        work = limit_size(image, profile.work_side) if profile.work_side else image
        out = apply_intents(work, route, profile.strength)
        geometric = bool(set(route.intents) & GEOMETRY_INTENTS)
        if profile.work_side and not geometric:
            out = out.resize(size, Image.BICUBIC)
        if profile.softness:
            out = blend(out, out.filter(ImageFilter.GaussianBlur(1.2)), profile.softness)
        if profile.drift:
            seed = int(hashlib.md5((self.model_id + route.instruction).encode()).hexdigest()[:8], 16)
            direction = 1 if seed % 2 else -1
            hsv = rgb_to_hsv(to_array(out))
            hsv[..., 0] = (hsv[..., 0] + direction * profile.drift * 0.25) % 1
            hsv[..., 1] = np.clip(hsv[..., 1] * (1 + profile.drift), 0, 1)
            out = to_image(hsv_to_rgb(hsv))
        return out


REMOVAL_PROFILES = {"objectclear": (0.2, 22), "osor": (0.19, 20), "rorem": (0.18, 26), "lama": (0.16, 18),
                    "migan": (0.15, 16)}


class RemovalMock(EditingModel):
    def edit(self, image, route):
        fraction, radius = REMOVAL_PROFILES[self.model_id]
        out = inpaint(image, ellipse_mask(image.size, detail_region(image, fraction)), radius=radius)
        if self.model_id in ("rorem", "osor"):
            out = blend(out, out.filter(ImageFilter.GaussianBlur(0.8)), 0.25)
        return out


class CutoutMock(EditingModel):
    def edit(self, image, route):
        mask = foreground_mask(image)
        if self.model_id == "ben2":
            mask = np.clip((mask - 0.2) / 0.6, 0, 1)
        if "replace_bg" in route.intents:
            return composite(image, mask, Image.new("RGB", image.size, (235, 238, 245)))
        return cutout(image, mask, transparent=True)


class SDXLInpaintMock(EditingModel):
    def edit(self, image, route):
        work = limit_size(image, 1024)
        if self.model_id == "sdxl-outpaint" or "extend" in route.intents:
            return outpaint(work)
        if "recolor" in route.intents:
            return recolor(work, route.params.get("target_color", "red"), foreground_mask(work), 0.9)
        return apply_intents(work, Route(route.instruction, {intent: words for intent, words in route.intents.items()
                                                             if intent in ("add", "replace", "replace_bg")}
                                         or {"replace": ["edit"]}, {}, route.params), 1.0)


class EnhanceMock(EditingModel):
    def edit(self, image, route):
        intents = set(route.intents)
        mid = self.model_id
        if mid == "vosr":
            out = image.filter(ImageFilter.UnsharpMask(radius=2, percent=140, threshold=2))
            out = blend(out, out.filter(ImageFilter.DETAIL), 0.5)
            if "upscale" in intents:
                out = out.resize((image.width * 2, image.height * 2), Image.LANCZOS).filter(
                    ImageFilter.UnsharpMask(radius=2, percent=80, threshold=2))
            return out
        if mid == "hvi-cidnet":
            out = gamma(image, 0.62)
            return ImageEnhance.Contrast(out).enhance(1.08)
        if mid == "instructir":
            out = image
            if intents & {"denoise"}:
                out = out.filter(ImageFilter.MedianFilter(3))
            if intents & {"deblur", "sharpen", "upscale"}:
                out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=90, threshold=3))
            if intents & {"brighten"}:
                out = gamma(out, 0.8)
            if intents & {"enhance", "contrast"} or out is image:
                out = ImageEnhance.Contrast(ImageOps.autocontrast(out, cutoff=0.3)).enhance(1.05)
            return out
        raise KeyError(mid)


class RestoreMock(EditingModel):
    def edit(self, image, route):
        mid = self.model_id
        smooth = image.filter(ImageFilter.SMOOTH_MORE)
        sharp = smooth.filter(ImageFilter.UnsharpMask(radius=2, percent=110 if mid == "gfpgan" else 90, threshold=2))
        return blend(image, sharp, 0.85 if mid == "codeformer" else 1.0)


class AddMock(EditingModel):
    def edit(self, image, route):
        work = limit_size(image, 512)
        add = {intent: words for intent, words in route.intents.items() if intent == "add"} or {"add": ["object"]}
        out = apply_intents(work, Route(route.instruction, add, {}, route.params), 0.9)
        return out.resize(image.size, Image.BICUBIC)


class DDColorMock(EditingModel):
    def edit(self, image, route):
        return colorize(image, 0.85)


class PlainCode(EditingModel):
    backend = "real"
    max_side = 4096

    def edit(self, image, route):
        out = image
        if "bw" in route.intents:
            out = ImageOps.grayscale(out).convert("RGB")
        return geometry(out, route)


HANDLERS: dict[str, type[EditingModel]] = {
    **dict.fromkeys(GENERALIST_PROFILES, GeneralistMock),
    **dict.fromkeys(REMOVAL_PROFILES, RemovalMock),
    "sdxl-inpaint": SDXLInpaintMock, "sdxl-outpaint": SDXLInpaintMock,
    "erasedraw": AddMock, "paint-by-inpaint": AddMock,
    "vosr": EnhanceMock, "hvi-cidnet": EnhanceMock, "instructir": EnhanceMock,
    "realesrgan": RealESRGAN,
    "codeformer": RestoreMock, "gfpgan": RestoreMock,
    "ddcolor": DDColorMock,
    "ben2": CutoutMock, "birefnet": CutoutMock,
    "plain-code": PlainCode,
}


def make_model(model_id: str) -> EditingModel:
    handler = HANDLERS[model_id]
    if handler is RealESRGAN and not REAL_MODELS_ENABLED:
        return UpscaleFallback(model_id)
    return handler(model_id)


class UpscaleFallback(EditingModel):
    max_side = ESRGAN_MAX_SIDE

    def edit(self, image, route):
        return image.resize((image.width * 4, image.height * 4), Image.LANCZOS).filter(
            ImageFilter.UnsharpMask(radius=2, percent=60, threshold=2))
