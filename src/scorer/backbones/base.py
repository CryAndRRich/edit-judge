import numpy as np

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Backbone:
    name: str = ""
    model_id: str = ""
    has_text: bool = True
    image_size: int = 224
    mean: tuple = OPENAI_MEAN
    std: tuple = OPENAI_STD

    def load(self, device: str) -> None:
        raise NotImplementedError

    def encode_pixels(self, pixels):
        raise NotImplementedError

    def encode_texts(self, texts: list[str]):
        return None

    def prepare(self, batch):
        import torch
        import torch.nn.functional as functional

        pixels = batch.float() / 255.0
        if pixels.shape[-1] != self.image_size:
            pixels = functional.interpolate(pixels, size=(self.image_size, self.image_size), mode="bicubic",
                                            align_corners=False, antialias=True).clamp(0, 1)
        mean = torch.tensor(self.mean, device=pixels.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=pixels.device).view(1, 3, 1, 1)
        return ((pixels - mean) / std).to(self.dtype)

    def encode_images(self, batch) -> np.ndarray:
        import torch
        with torch.inference_mode():
            return normalised(self.encode_pixels(self.prepare(batch)))

    def encode_text_batch(self, texts: list[str]) -> np.ndarray:
        import torch
        with torch.inference_mode():
            return normalised(self.encode_texts(texts))


def normalised(vectors) -> np.ndarray:
    vectors = vectors.float()
    return (vectors / vectors.norm(dim=-1, keepdim=True)).cpu().numpy()


def model_dtype(device: str):
    import torch
    return torch.float16 if device == "cuda" else torch.float32
