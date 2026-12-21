import math

import numpy as np
from PIL import Image, ImageOps

from ..request.router import GEOMETRY_INTENTS, HUES, Route
from .image_features import (
    Features,
    correlation,
    flatten,
    gray_thumb,
    measure,
    quality,
    subject_mask,
    tanh,
)

PROXY_LABEL = "Proxy score (heuristic)"


LOOSE_FIDELITY = {"add", "replace", "replace_bg", "remove_bg", "colorize", "bw", "recolor", "blur_bg"}


SKIP_QUALITY = {"brighten": {"exposure", "clip"}, "darken": {"exposure", "clip"}, "bw": {"color"},
                "colorize": {"color"}, "recolor": {"color"}, "denoise": {"sharp"}, "blur_bg": {"sharp"},
                "contrast": {"clip"}, "remove_bg": {"exposure", "contrast", "sharp", "color", "clip"},
                "replace_bg": {"exposure", "contrast", "color"}, "extend": {"sharp"}}


class ProxyScorer:
    name = "proxy"
    label = PROXY_LABEL
    kind = "proxy"

    def breakdown(self, original: Image.Image, edit: Image.Image, route: Route,
                  original_features: Features | None = None) -> dict:
        before = original_features or measure(original)
        after = measure(edit)
        intents, params = route.intents, route.params
        same_size = (before.width, before.height) == (after.width, after.height)
        thumb_o, thumb_e = gray_thumb(original), gray_thumb(edit)
        color_o = np.asarray(flatten(original).resize((96, 96), Image.BILINEAR), np.float32) / 255
        color_e = np.asarray(flatten(edit).resize((96, 96), Image.BILINEAR), np.float32) / 255
        change = float(np.abs(color_o - color_e).mean())
        unchanged = same_size and change < 0.004 and edit.mode == original.mode

        per_intent = {}
        for intent in intents or {"_generic": []}:
            per_intent[intent] = 0.0 if unchanged else round(self.align(intent, before, after, original, edit, params,
                                                                        thumb_o, thumb_e), 4)
        alignment = float(np.mean(list(per_intent.values()))) if per_intent else 0.0
        skip = set().union(*(SKIP_QUALITY.get(intent, set()) for intent in intents)) if intents else set()
        quality_delta = tanh((quality(after, skip) - quality(before, skip)) / 0.15)

        if set(intents) & GEOMETRY_INTENTS:
            fidelity, corr = 0.0, None
        elif "remove_bg" in intents:
            subject = subject_mask(edit)
            if subject.mean() < 0.03:
                corr, fidelity = 0.0, -1.0
            else:
                corr = correlation(thumb_o[subject], thumb_e[subject])
                fidelity = float(np.clip((corr - 0.5) / 0.5, -1, 0))
        elif set(intents) & LOOSE_FIDELITY:
            height, width = thumb_o.shape
            centre = (slice(height // 4, 3 * height // 4), slice(width // 4, 3 * width // 4))
            corr = correlation(thumb_o[centre], thumb_e[centre])
            fidelity = float(np.clip((corr - 0.5) / 0.5, -1, 0))
        else:
            corr = correlation(thumb_o, thumb_e)
            fidelity = float(np.clip((corr - 0.85) / 0.15, -1, 0))

        score = 0.55 * alignment + 0.25 * quality_delta + 0.2 * fidelity
        return {"score": round(float(np.clip(score, -1, 1)), 4), "alignment": round(alignment, 4),
                "quality": round(quality_delta, 4), "fidelity": round(fidelity, 4),
                "structure_correlation": None if corr is None else round(corr, 4), "change": round(change, 4),
                "unchanged": unchanged, "intents": per_intent,
                "metrics": {"luminance": [round(before.luminance, 3), round(after.luminance, 3)],
                            "sharpness": [round(before.sharpness, 4), round(after.sharpness, 4)],
                            "colorfulness": [round(before.colorfulness, 3), round(after.colorfulness, 3)],
                            "noise": [round(before.noise, 4), round(after.noise, 4)],
                            "size": [[before.width, before.height], [after.width, after.height]]}}

    @staticmethod
    def align(intent, before: Features, after: Features, original, edit, params, thumb_o, thumb_e) -> float:
        ratio = lambda new, old: math.log(max(new, 1e-5) / max(old, 1e-5))
        sharpen = tanh(ratio(after.sharpness, before.sharpness) / 0.25)
        if intent == "brighten":
            return (tanh((after.luminance - before.luminance) / 0.06)
                    - float(np.clip((after.clipped - before.clipped) * 4, 0, 0.6)))
        if intent == "darken":
            return tanh((before.luminance - after.luminance) / 0.06)
        if intent == "contrast":
            return tanh(((after.contrast - before.contrast) / 0.03
                         + (after.colorfulness - before.colorfulness) / 0.04) / 2)
        if intent in ("sharpen", "deblur", "face"):
            return sharpen
        if intent == "denoise":
            return tanh((before.noise - after.noise) / max(before.noise, 1e-4) / 0.3)
        if intent == "upscale":
            pixels = math.log2(max(after.width * after.height, 1) / max(before.width * before.height, 1)) / 2
            return 0.7 * float(np.clip(pixels, -1, 1)) + 0.3 * sharpen
        if intent in ("enhance", "_generic"):
            return tanh((after.quality - before.quality) / 0.05)
        if intent == "restore":
            denoise = tanh((before.noise - after.noise) / max(before.noise, 1e-4) / 0.3)
            return (denoise + sharpen + tanh((after.quality - before.quality) / 0.05)) / 3
        if intent == "warm":
            return tanh((after.warmth - before.warmth) / 0.03)
        if intent == "cool":
            return tanh((before.warmth - after.warmth) / 0.03)
        if intent == "bw":
            return 1 - 2 * min(1.0, after.colorfulness / max(before.colorfulness, 0.02))
        if intent == "colorize":
            return tanh((after.colorfulness - before.colorfulness) / 0.05)
        if intent == "recolor":
            target = HUES.get(params.get("target_color", ""), None)
            if target is None:
                return tanh(float(np.abs(after.hue_hist - before.hue_hist).sum()) / 0.1)
            bins = [((target + offset) % 360) // 10 for offset in range(-20, 21, 10)]
            gained = float(after.hue_hist[bins].sum() - before.hue_hist[bins].sum())
            return tanh(gained / 0.06)
        if intent == "remove_bg":
            if edit.mode == "RGBA":
                return 2 * after.border_alpha - 1
            return tanh((before.border_std - after.border_std) / 0.04)
        if intent == "replace_bg":
            height, width = thumb_o.shape
            border = np.ones_like(thumb_o, bool)
            border[height // 5:4 * height // 5, width // 5:4 * width // 5] = False
            diff = np.abs(thumb_o - thumb_e)
            return tanh((diff[border].mean() - diff[~border].mean()) / 0.04)
        if intent == "blur_bg":
            drop = (before.border_sharpness - after.border_sharpness) / max(before.border_sharpness, 1e-5)
            kept = after.center_sharpness / max(before.center_sharpness, 1e-5)
            return tanh(drop / 0.3) * min(1.0, kept)
        if intent == "remove_object":
            if thumb_o.shape != thumb_e.shape:
                return -0.5
            diff = np.abs(thumb_o - thumb_e)
            changed = float((diff > 0.06).mean())
            if changed < 0.003:
                return -0.2
            local = 1 - abs(math.log(changed / 0.06)) / math.log(10)
            return float(np.clip(local, -1, 1))
        if intent in ("add", "replace"):
            change = float(np.abs(thumb_o - thumb_e).mean())
            return float(np.clip(1 - abs(math.log(max(change, 1e-4) / 0.05)) / math.log(5), -1, 1))
        if intent in ("crop", "square"):
            aspect = params.get("aspect")
            wanted = aspect[0] / aspect[1] if aspect else (before.width / before.height)
            crop_w, crop_h = (before.width, before.height)
            if aspect:
                wide = before.width / before.height > wanted
                crop_w, crop_h = ((round(before.height * wanted), before.height) if wide
                                  else (before.width, round(before.width / wanted)))
            else:
                crop_w, crop_h = round(before.width * 0.85), round(before.height * 0.85)
            left, top = (before.width - crop_w) // 2, (before.height - crop_h) // 2
            cropped = gray_thumb(flatten(original).crop((left, top, left + crop_w, top + crop_h)))
            zoomed_in = correlation(cropped, thumb_e) - correlation(thumb_o, thumb_e)
            fits = abs(math.log((after.width / after.height) / wanted)) < 0.05
            aspect_changed = abs(math.log((after.width / after.height) / (before.width / before.height))) > 0.05
            if aspect:
                return (0.5 if fits else -0.5) + (0.5 if zoomed_in > -0.05 and aspect_changed else -0.3)
            return tanh(zoomed_in / 0.05)
        if intent == "rotate":
            degrees = params.get("rotate_degrees", 90) % 360
            reference = original.rotate(degrees, expand=True)
            matches = correlation(gray_thumb(reference), thumb_e)
            same_size = (before.width, before.height) == (after.width, after.height)
            stays = correlation(thumb_o, thumb_e) if same_size else -1
            return tanh((matches - max(stays, 0.3)) / 0.15)
        if intent == "flip":
            mirrored = ImageOps.flip(original) if params.get("flip") == "vertical" else ImageOps.mirror(original)
            return tanh((correlation(gray_thumb(mirrored), thumb_e) - correlation(thumb_o, thumb_e)) / 0.1)
        if intent == "resize":
            if params.get("size"):
                wanted_w, wanted_h = params["size"]
                return 1.0 if (after.width, after.height) == (wanted_w, wanted_h) else \
                    float(np.clip(1 - abs(math.log(after.width / wanted_w)) - abs(math.log(after.height / wanted_h)),
                                  -1, 1))
            scale = params.get("scale")
            actual = after.width / before.width
            if scale:
                return float(np.clip(1 - abs(math.log(actual / scale)) / math.log(2), -1, 1))
            return 1.0 if abs(math.log(actual)) > 0.1 else -0.5
        if intent == "extend":
            flat, best_corr, best_fraction = flatten(edit), -1.0, 1.0
            for fraction in np.linspace(0.6, 1.0, 9):
                inner_w = round(after.width * fraction)
                inner_h = round(inner_w * before.height / before.width)
                if inner_h > after.height or inner_w < 8 or inner_h < 8:
                    continue
                left, top = (after.width - inner_w) // 2, (after.height - inner_h) // 2
                value = correlation(gray_thumb(flat.crop((left, top, left + inner_w, top + inner_h))), thumb_o)
                if value > best_corr:
                    best_corr, best_fraction = value, float(fraction)
            if best_fraction > 0.97 or best_corr < 0.5:
                return -0.6
            return 0.4 + 0.6 * best_corr
        return 0.0
