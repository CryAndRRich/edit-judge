import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

from ..models.imageops import limit_size


def flatten(image: Image.Image) -> Image.Image:
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


@dataclass
class Features:
    width: int
    height: int
    luminance: float
    contrast: float
    sharpness: float
    noise: float
    colorfulness: float
    clipped: float
    warmth: float
    hue_hist: np.ndarray
    border_std: float
    border_alpha: float
    border_sharpness: float
    center_sharpness: float
    quality: float


def laplacian(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    return np.abs(4 * gray - padded[:-2, 1:-1] - padded[2:, 1:-1] - padded[1:-1, :-2] - padded[1:-1, 2:])


def measure(image: Image.Image) -> Features:
    alpha = None
    if image.mode == "RGBA":
        alpha = np.asarray(limit_size(image, 512).getchannel("A"), np.float32) / 255
    flat = limit_size(flatten(image), 512)
    array = np.asarray(flat, np.float32) / 255
    red, green, blue = array[..., 0], array[..., 1], array[..., 2]
    luma = 0.299 * red + 0.587 * green + 0.114 * blue
    edges = laplacian(luma)
    median = np.asarray(Image.fromarray((luma * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(3)),
                        np.float32) / 255
    red_green, yellow_blue = red - green, 0.5 * (red + green) - blue
    colorful = (math.sqrt(red_green.std() ** 2 + yellow_blue.std() ** 2)
                + 0.3 * math.sqrt(red_green.mean() ** 2 + yellow_blue.mean() ** 2))
    maxc, minc = array.max(-1), array.min(-1)
    saturation = np.where(maxc > 1e-3, (maxc - minc) / np.maximum(maxc, 1e-3), 0)
    delta = np.maximum(maxc - minc, 1e-6)
    hue = np.select([maxc == red, maxc == green], [((green - blue) / delta) % 6, (blue - red) / delta + 2],
                    (red - green) / delta + 4) * 60
    vivid = (saturation > 0.3) & (maxc > 0.15)
    hue_hist = np.histogram(hue[vivid], bins=36, range=(0, 360))[0] / max(1, luma.size)
    grid_height, grid_width = luma.shape
    band = max(2, min(grid_height, grid_width) // 12)
    border = np.zeros_like(luma, bool)
    border[:band], border[-band:], border[:, :band], border[:, -band:] = True, True, True, True
    center = np.zeros_like(luma, bool)
    center[grid_height // 4:3 * grid_height // 4, grid_width // 4:3 * grid_width // 4] = True
    features = Features(
        width=image.width, height=image.height, luminance=float(luma.mean()), contrast=float(luma.std()),
        sharpness=float(edges.mean()), noise=float(np.abs(luma - median).mean()), colorfulness=float(colorful),
        clipped=float(((luma < 0.02) | (luma > 0.98)).mean()), warmth=float((red - blue).mean()), hue_hist=hue_hist,
        border_std=float(array[border].std(0).mean()),
        border_alpha=float((alpha[border] < 0.5).mean()) if alpha is not None else 0.0,
        border_sharpness=float(edges[border].mean()), center_sharpness=float(edges[center].mean()), quality=0.0)
    features.quality = quality(features)
    return features


QUALITY_WEIGHTS = {"exposure": 0.25, "contrast": 0.2, "sharp": 0.3, "color": 0.15, "noise": -0.15, "clip": -0.15}


def quality_terms(features: Features) -> dict[str, float]:
    return {"exposure": 1 - min(1.0, abs(features.luminance - 0.5) / 0.35),
            "contrast": min(1.0, features.contrast / 0.22),
            "sharp": float(np.clip(math.log(max(features.sharpness, 1e-4) / 0.005) / math.log(20), 0, 1)),
            "color": min(1.0, features.colorfulness / 0.25),
            "noise": float(np.clip(features.noise / 0.03, 0, 1)),
            "clip": float(np.clip(features.clipped * 5, 0, 1))}


def quality(features: Features, skip: set[str] = frozenset()) -> float:
    terms = quality_terms(features)
    return sum(QUALITY_WEIGHTS[name] * value for name, value in terms.items() if name not in skip)


def gray_thumb(image: Image.Image, size: tuple[int, int] = (96, 96)) -> np.ndarray:
    return np.asarray(flatten(image).convert("L").resize(size, Image.BILINEAR), np.float32) / 255


def subject_mask(edit: Image.Image, size: tuple[int, int] = (96, 96)) -> np.ndarray:
    if edit.mode == "RGBA":
        return np.asarray(edit.getchannel("A").resize(size, Image.BILINEAR), np.float32) / 255 > 0.5
    array = np.asarray(flatten(edit).resize(size, Image.BILINEAR), np.float32) / 255
    border = np.concatenate([array[:4].reshape(-1, 3), array[-4:].reshape(-1, 3), array[:, :4].reshape(-1, 3),
                             array[:, -4:].reshape(-1, 3)])
    return np.linalg.norm(array - np.median(border, 0), axis=-1) > 0.1


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    first, second = first - first.mean(), second - second.mean()
    denominator = math.sqrt(float((first * first).sum() * (second * second).sum()))
    return (float((first * second).sum() / denominator) if denominator > 1e-9
            else (1.0 if np.allclose(first, second) else 0.0))


def tanh(value: float) -> float:
    return float(math.tanh(value))
