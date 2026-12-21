import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from ..request.router import Route
from .imageops import (
    blend,
    center_crop,
    channel_gain,
    colorize,
    composite,
    cutout,
    detail_region,
    ellipse_mask,
    foreground_mask,
    gamma,
    hsv_to_rgb,
    inpaint,
    outpaint,
    painterly,
    recolor,
    rgb_to_hsv,
    to_array,
    to_image,
)


def apply_intents(image: Image.Image, route: Route, strength: float = 1.0, transparent: bool = False,
                  upscale: float = 1.0) -> Image.Image:
    intents, params = route.intents, route.params
    out = image.convert("RGB")
    amount = strength
    if "remove_bg" in intents:
        out = cutout(out, foreground_mask(out), transparent)
        if transparent:
            return out
    if "replace_bg" in intents:
        mask = foreground_mask(out)
        background = ImageEnhance.Color(out.filter(ImageFilter.GaussianBlur(18))).enhance(1.6)
        background = channel_gain(background, (0.85, 1.0, 1.25))
        out = composite(out, mask, background)
    if "blur_bg" in intents:
        out = composite(out, foreground_mask(out), out.filter(ImageFilter.GaussianBlur(6 + 6 * amount)))
    if "remove_object" in intents:
        out = inpaint(out, ellipse_mask(out.size, detail_region(out)))
    if "add" in intents or "replace" in intents:
        style = route.instruction.lower()
        if any(word in style for word in ("paint", "van gogh", "cartoon", "anime", "sketch", "tranh", "hoạt hình")):
            out = blend(out, painterly(out), 0.75 * amount)
        else:
            mask = foreground_mask(out) * ellipse_mask(out.size, (out.width // 4, 0, 3 * out.width // 4,
                                                                  out.height // 2))
            hsv = rgb_to_hsv(to_array(out))
            hsv[..., 0] = (hsv[..., 0] + 0.12 * amount) % 1
            hsv[..., 1] = np.clip(hsv[..., 1] * 1.3, 0, 1)
            edited = hsv_to_rgb(hsv)
            out = to_image(to_array(out) * (1 - mask[..., None]) + edited * mask[..., None])
    if "recolor" in intents:
        out = recolor(out, params.get("target_color", "red"), foreground_mask(out), min(1.0, 0.85 * amount))
    if "bw" in intents:
        gray = ImageOps.grayscale(out).convert("RGB")
        if "sepia" in route.instruction.lower():
            gray = channel_gain(gray, (1.07, 0.95, 0.78))
        out = gray
    if "colorize" in intents:
        out = colorize(out, min(1.0, 0.9 * amount))
    if "brighten" in intents:
        out = ImageEnhance.Brightness(gamma(out, 1 - 0.28 * amount)).enhance(1 + 0.08 * amount)
    if "darken" in intents:
        out = ImageEnhance.Brightness(gamma(out, 1 + 0.3 * amount)).enhance(1 - 0.05 * amount)
    if "contrast" in intents:
        out = ImageEnhance.Color(ImageEnhance.Contrast(out).enhance(1 + 0.22 * amount)).enhance(1 + 0.3 * amount)
    if "warm" in intents:
        out = channel_gain(out, (1 + 0.07 * amount, 1 + 0.02 * amount, 1 - 0.07 * amount))
    if "cool" in intents:
        out = channel_gain(out, (1 - 0.06 * amount, 1.0, 1 + 0.07 * amount))
    if "restore" in intents:
        out = out.filter(ImageFilter.MedianFilter(3))
        out = ImageOps.autocontrast(out, cutoff=1)
        out = ImageEnhance.Color(out).enhance(1 + 0.2 * amount)
        out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=int(90 * amount), threshold=3))
    if "denoise" in intents:
        out = blend(out, out.filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.SMOOTH_MORE), 0.8 * min(amount, 1))
    if "deblur" in intents or "face" in intents:
        out = out.filter(ImageFilter.UnsharpMask(radius=3, percent=int(130 * amount), threshold=2))
    if "sharpen" in intents:
        out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=int(150 * amount), threshold=2))
    if "enhance" in intents:
        out = ImageOps.autocontrast(out, cutoff=0.5)
        out = ImageEnhance.Color(out).enhance(1 + 0.12 * amount)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.5, percent=int(70 * amount), threshold=3))
    if "upscale" in intents and upscale > 1:
        out = out.resize((round(out.width * upscale), round(out.height * upscale)), Image.LANCZOS)
        out = out.filter(ImageFilter.UnsharpMask(radius=2, percent=int(110 * amount), threshold=2))
    out = geometry(out, route)
    if not intents:
        out = ImageOps.autocontrast(out, cutoff=0.5)
        out = ImageEnhance.Color(out).enhance(1 + 0.1 * amount)
    return out


def geometry(image: Image.Image, route: Route) -> Image.Image:
    intents, params = route.intents, route.params
    out = image
    if "crop" in intents or "square" in intents or ("aspect" in params and "extend" not in intents):
        out = center_crop(out, tuple(params["aspect"]) if params.get("aspect") else None)
    if "rotate" in intents:
        out = out.rotate(params.get("rotate_degrees", 90), expand=True, resample=Image.BICUBIC,
                         fillcolor=(255, 255, 255) if out.mode == "RGB" else None)
    if "flip" in intents:
        out = ImageOps.flip(out) if params.get("flip") == "vertical" else ImageOps.mirror(out)
    if "resize" in intents:
        if params.get("size"):
            out = out.resize(tuple(params["size"]), Image.LANCZOS)
        else:
            scale = params.get("scale") or (0.5 if any(word in route.instruction.lower() for word in
                                                       ("smaller", "shrink", "thu nhỏ", "nhỏ hơn", "down")) else 2)
            out = out.resize((max(1, round(out.width * scale)), max(1, round(out.height * scale))), Image.LANCZOS)
    if "extend" in intents:
        out = outpaint(out)
    return out
