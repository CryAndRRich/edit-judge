import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from ..request.router import HUES


def to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def to_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(array, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")


def blend(base: Image.Image, other: Image.Image, amount: float) -> Image.Image:
    if other.size != base.size:
        other = other.resize(base.size, Image.LANCZOS)
    return Image.blend(base.convert("RGB"), other.convert("RGB"), float(np.clip(amount, 0, 1)))


def limit_size(image: Image.Image, max_side: int) -> Image.Image:
    if max(image.size) <= max_side:
        return image
    scale = max_side / max(image.size)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)


def rgb_to_hsv(array: np.ndarray) -> np.ndarray:
    red, green, blue = array[..., 0], array[..., 1], array[..., 2]
    maxc, minc = array.max(-1), array.min(-1)
    value, delta = maxc, maxc - minc
    saturation = np.where(maxc > 1e-6, delta / np.maximum(maxc, 1e-6), 0)
    safe = np.maximum(delta, 1e-6)
    hue = np.select([maxc == red, maxc == green], [((green - blue) / safe) % 6, (blue - red) / safe + 2],
                    (red - green) / safe + 4)
    hue = np.where(delta > 1e-6, hue / 6.0, 0)
    return np.stack([hue, saturation, value], -1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    hue, saturation, value = hsv[..., 0] * 6, hsv[..., 1], hsv[..., 2]
    sector = np.floor(hue).astype(int) % 6
    fraction = hue - np.floor(hue)
    low = value * (1 - saturation)
    falling, rising = value * (1 - saturation * fraction), value * (1 - saturation * (1 - fraction))
    choices = [np.stack(order, -1) for order in ((value, rising, low), (falling, value, low), (low, value, rising),
                                                 (low, falling, value), (rising, low, value), (value, low, falling))]
    out = np.zeros_like(hsv)
    for index, choice in enumerate(choices):
        out = np.where((sector == index)[..., None], choice, out)
    return out


def otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=64)
    centers = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(hist)
    total = weight[-1]
    mean = np.cumsum(hist * centers)
    between = (mean[-1] * weight - mean * total) ** 2 / np.maximum(weight * (total - weight), 1e-9)
    return float(centers[int(np.argmax(between))])


def foreground_mask(image: Image.Image) -> np.ndarray:
    small = limit_size(image.convert("RGB"), 256)
    array = to_array(small.filter(ImageFilter.GaussianBlur(1.5)))
    height, width, _ = array.shape
    band = max(3, min(height, width) // 16)
    border = np.concatenate([array[:band].reshape(-1, 3), array[-band:].reshape(-1, 3),
                             array[:, :band].reshape(-1, 3), array[:, -band:].reshape(-1, 3)])
    mean, std = border.mean(0), border.std(0)
    distance = np.linalg.norm((array - mean) / (std + 0.06), axis=-1)
    rows, cols = np.mgrid[0:height, 0:width]
    prior = np.exp(-(((cols / width - 0.5) / 0.35) ** 2 + ((rows / height - 0.5) / 0.4) ** 2))
    saliency = distance * (0.35 + 0.65 * prior)
    mask = (saliency > otsu(saliency)).astype(np.uint8) * 255
    mask_image = Image.fromarray(mask, "L").filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask_image = fill_holes(mask_image)
    mask_image = mask_image.filter(ImageFilter.GaussianBlur(2)).resize(image.size, Image.BILINEAR)
    return np.asarray(mask_image, dtype=np.float32) / 255.0


def fill_holes(mask: Image.Image) -> Image.Image:
    padded = ImageOps.expand(mask.point(lambda value: 255 if value > 127 else 0), border=1, fill=0)
    ImageDraw.floodfill(padded, (0, 0), 128)
    array = np.asarray(padded)[1:-1, 1:-1]
    return Image.fromarray(np.where(array == 128, 0, 255).astype(np.uint8), "L")


def detail_region(image: Image.Image, fraction: float = 0.2) -> tuple[int, int, int, int]:
    small = limit_size(image.convert("RGB"), 192)
    array = to_array(small)
    height, width, _ = array.shape
    win_h, win_w = max(4, int(height * fraction)), max(4, int(width * fraction))

    def box_mean(values: np.ndarray, kernel_h: int, kernel_w: int) -> np.ndarray:
        integral = np.pad(values.cumsum(0).cumsum(1), ((1, 0), (1, 0)) + ((0, 0),) * (values.ndim - 2))
        sums = (integral[kernel_h:, kernel_w:] - integral[:-kernel_h, kernel_w:] - integral[kernel_h:, :-kernel_w]
                + integral[:-kernel_h, :-kernel_w])
        return sums / (kernel_h * kernel_w)

    inner = box_mean(array, win_h, win_w)
    outer = box_mean(array, 2 * win_h, 2 * win_w)
    offset_y, offset_x = win_h // 2, win_w // 2
    rows, cols = outer.shape[0], outer.shape[1]
    inner = inner[offset_y:offset_y + rows, offset_x:offset_x + cols]
    contrast = np.linalg.norm(inner - outer, axis=-1)
    gray = array.mean(-1)
    gradient = np.abs(np.diff(gray, axis=0, prepend=gray[:1])) + np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    detail = box_mean(gradient, win_h, win_w)[offset_y:offset_y + rows, offset_x:offset_x + cols]
    score = contrast * (0.5 + detail / (detail.max() + 1e-6))
    row, col = np.unravel_index(int(np.argmax(score)), score.shape)
    row, col = row + offset_y, col + offset_x
    scale_x, scale_y = image.width / width, image.height / height
    return int(col * scale_x), int(row * scale_y), int((col + win_w) * scale_x), int((row + win_h) * scale_y)


def inpaint(image: Image.Image, mask: np.ndarray, radius: int = 24) -> Image.Image:
    array = to_array(image)
    keep = 1 - mask
    scale = max(1, max(image.size) // 512)
    blur = lambda values: np.asarray(Image.fromarray((values * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius * scale)), dtype=np.float32) / 255
    numerator = np.stack([blur(np.clip(array[..., channel] * keep, 0, 1)) for channel in range(3)], -1)
    denominator = blur(keep)[..., None]
    fill = numerator / np.maximum(denominator, 1e-3)
    grain = (np.random.default_rng(0).normal(0, 0.012, array.shape)).astype(np.float32)
    return to_image(array * keep[..., None] + (fill + grain) * mask[..., None])


def ellipse_mask(size: tuple[int, int], box: tuple[int, int, int, int], feather: float = 0.25) -> np.ndarray:
    width, height = size
    left, top, right, bottom = box
    rows, cols = np.mgrid[0:height, 0:width]
    centre_x, centre_y = (left + right) / 2, (top + bottom) / 2
    radius_x, radius_y = max(2, (right - left) / 2), max(2, (bottom - top) / 2)
    distance = np.sqrt(((cols - centre_x) / radius_x) ** 2 + ((rows - centre_y) / radius_y) ** 2)
    return np.clip((1 + feather - distance) / feather, 0, 1).astype(np.float32)


def composite(foreground: Image.Image, mask: np.ndarray, background: Image.Image) -> Image.Image:
    front, back = to_array(foreground), to_array(background.resize(foreground.size))
    return to_image(front * mask[..., None] + back * (1 - mask[..., None]))


def cutout(image: Image.Image, mask: np.ndarray, transparent: bool) -> Image.Image:
    if transparent:
        rgba = image.convert("RGBA")
        rgba.putalpha(Image.fromarray((mask * 255).astype(np.uint8), "L"))
        return rgba
    return composite(image, mask, Image.new("RGB", image.size, (255, 255, 255)))


def recolor(image: Image.Image, color: str, mask: np.ndarray | None, strength: float = 1.0) -> Image.Image:
    array = to_array(image)
    if color in ("white", "black"):
        target = np.full_like(array, 0.95 if color == "white" else 0.08)
        luma = array.mean(-1, keepdims=True)
        out = target * 0.6 + luma * 0.4
    else:
        hsv = rgb_to_hsv(array)
        hsv[..., 0] = HUES.get(color, 0) / 360
        hsv[..., 1] = np.clip(np.maximum(hsv[..., 1], 0.55), 0, 1)
        out = hsv_to_rgb(hsv)
    weight = (mask if mask is not None else np.ones(array.shape[:2], np.float32))[..., None] * strength
    return to_image(array * (1 - weight) + out * weight)


def colorize(image: Image.Image, strength: float = 1.0) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    stops = np.array([0.0, 0.35, 0.7, 1.0])
    palette = np.array([[0.05, 0.07, 0.12], [0.30, 0.33, 0.38], [0.78, 0.64, 0.50], [1.0, 0.97, 0.92]])
    color = np.stack([np.interp(gray, stops, palette[:, channel]) for channel in range(3)], -1)
    original = to_array(image)
    return to_image(original * (1 - strength) + color * strength)


def outpaint(image: Image.Image, amount: float = 0.25) -> Image.Image:
    width, height = image.size
    pad_x = int(width * amount / 2)
    pad_y = int(height * amount / 2) if height > width else int(height * amount / 4)
    size = (width + 2 * pad_x, height + 2 * pad_y)
    stretched = image.resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(14))
    canvas = stretched.copy()
    canvas.paste(image, (pad_x, pad_y))
    margin = max(4, min(width, height) // 40)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((pad_x + margin, pad_y + margin, pad_x + width - margin, pad_y + height - margin),
                                   fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(margin / 1.5))
    return Image.composite(canvas, stretched, mask)


def center_crop(image: Image.Image, aspect: tuple[int, int] | None, keep: float = 0.85) -> Image.Image:
    width, height = image.size
    if aspect:
        ratio = aspect[0] / aspect[1]
        new_w, new_h = (int(height * ratio), height) if width / height > ratio else (width, int(width / ratio))
    else:
        new_w, new_h = int(width * keep), int(height * keep)
    left, top = (width - new_w) // 2, (height - new_h) // 2
    return image.crop((left, top, left + new_w, top + new_h))


def channel_gain(image: Image.Image, gains: tuple[float, float, float]) -> Image.Image:
    return to_image(to_array(image) * np.array(gains, np.float32))


def gamma(image: Image.Image, value: float) -> Image.Image:
    return to_image(np.power(to_array(image), value))


def painterly(image: Image.Image) -> Image.Image:
    return ImageEnhance.Color(image.filter(ImageFilter.ModeFilter(7)).filter(ImageFilter.EDGE_ENHANCE)).enhance(1.35)
