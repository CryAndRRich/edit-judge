from .base import Backbone, model_dtype

CHECKPOINT = ("xswu/HPSv2", "HPS_v2.1_compressed.pt")


class HPSv21(Backbone):
    name = "hpsv2"
    model_id = "xswu/HPSv2/HPS_v2.1_compressed.pt (open_clip ViT-H-14)"

    def load(self, device: str) -> None:
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download

        self.device, self.dtype = device, model_dtype(device)
        model = open_clip.create_model("ViT-H-14", pretrained=None)
        checkpoint = torch.load(hf_hub_download(*CHECKPOINT), map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        self.model = model.to(device=device, dtype=self.dtype).eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-H-14")

    def encode_pixels(self, pixels):
        return self.model.encode_image(pixels)

    def encode_texts(self, texts: list[str]):
        return self.model.encode_text(self.tokenizer(texts).to(self.device))
