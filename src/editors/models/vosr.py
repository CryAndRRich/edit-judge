import sys

from ..base import Editor
from .fetch import repository_code
from .instructir import pad_to_multiple

REPO = "cswry/VOSR"
COMMIT = "516f292b99cf23c76fdc33351e86dc4f97711fe8"
MODEL = "CSWRY/VOSR"
REVISION = "f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3"
WEIGHT_PATTERNS = ["VOSR2/*", "Qwen-Image-vae-2d/*", "torch_cache/*"]
PAD_MULTIPLE = 16
OVERRIDES = {"upscale": 1, "process_size": 512, "align_method": "wavelet", "tile_size": 512, "tile_overlap": 32,
             "vae_tile_size": None, "vae_tile_overlap": None, "posterior_mode": True, "infer_steps": 1}
HARMLESS_MISSING = ("num_batches_tracked",)


def check_keys(result) -> None:
    missing = [key for key in result.missing_keys if not key.endswith(HARMLESS_MISSING)]
    if missing:
        raise RuntimeError(f"VOSR checkpoint lacks {len(missing)} weights of the model (e.g. {missing[:5]}): the "
                           "module layout does not match")
    print(result, flush=True)


class VOSR(Editor):
    name = "vosr"
    local_dirs = (f"VOSR-{COMMIT}",)
    download_gb = 8.0
    model_id = f"{MODEL}@{REVISION[:7]} (code {COMMIT[:7]})"
    tasks = ("enhance", "restore")
    uses_mask = False
    install = ("fairscale==0.4.13",)
    settings = {"weights": "CSWRY/VOSR (VOSR2, Qwen-Image-vae-2d, torch_cache)", "upscale": 1,
                "process_size": 512, "tile_size": 512, "tile_overlap": 32, "infer_steps": 1,
                "align_method": "wavelet", "posterior_mode": True, "dtype": "fp32",
                "padding": f"reflect to a multiple of {PAD_MULTIPLE}", "prompt": "ignored"}

    def fetch(self) -> None:
        from huggingface_hub import snapshot_download
        repository = repository_code(REPO, COMMIT)
        snapshot_download(MODEL, revision=REVISION, local_dir=str(repository / "preset" / "ckpts"),
                          allow_patterns=WEIGHT_PATTERNS)

    def load(self, device: str) -> None:
        import argparse
        import json
        import os

        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        repository = repository_code(REPO, COMMIT)
        checkpoints = repository / "preset" / "ckpts"
        snapshot_download(MODEL, revision=REVISION, local_dir=str(checkpoints), allow_patterns=WEIGHT_PATTERNS)
        sys.path.insert(0, str(repository))
        previous_folder = os.getcwd()
        os.chdir(repository)
        try:
            import inference_vosr_onestep as script
            from models.lightningdit import LightningDiT
            from models.qwenimage_vae2d import AutoencoderKLQwenImage2D

            torch.hub.set_dir(str(checkpoints / "torch_cache"))
            weights_folder = checkpoints / "VOSR2"
            with open(weights_folder / "args.json") as handle:
                args = argparse.Namespace(**json.load(handle))
            for key, value in OVERRIDES.items():
                setattr(args, key, value)
            args.auxiliary_time_cond = bool(getattr(args, "auxiliary_time_cond", None) is not False)
            if args.ae_type != "qwen":
                raise RuntimeError(f"VOSR2 expected the qwen VAE, got {args.ae_type}")
            self.vae = AutoencoderKLQwenImage2D.from_pretrained(str(checkpoints / "Qwen-Image-vae-2d"))
            self.vae.to(device).eval()
            hub_code = checkpoints / "torch_cache" / "facebookresearch_dinov2_main"
            hub_load = torch.hub.load

            def local_hub(repo, model_name, *rest, **options):
                if repo == "facebookresearch/dinov2" and hub_code.is_dir():
                    return hub_load(str(hub_code), model_name, *rest, **{**options, "source": "local"})
                return hub_load(repo, model_name, *rest, **options)

            torch.hub.load = local_hub
            try:
                self.encoder = script.load_dinov2(args, device)
            finally:
                torch.hub.load = hub_load
            model = LightningDiT(
                input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=2 * 16, out_channels=16,
                hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
                z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=args.auxiliary_time_cond,
                use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
                use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift,
                num_fused_layers=len(args.layer_dinov2b_list))
            weights = next(path for path in (weights_folder / "clean_weights" / "ema_model.safetensors",
                                             weights_folder / "checkpoints" / "ema_model.safetensors",
                                             weights_folder / "ema_model.safetensors") if path.is_file())
            check_keys(model.load_state_dict(load_file(str(weights)), strict=False))
            model.to(device).eval()
            model.forward = model.forward_flexible
        finally:
            os.chdir(previous_folder)
        self.model, self.args, self.script, self.torch, self.device = model, args, script, torch, device

    def edit(self, image, mask, prompt: str, seed: int = 0):
        import numpy as np
        from PIL import Image

        torch = self.torch
        width, height = image.size
        padded = Image.fromarray(pad_to_multiple(np.asarray(image), PAD_MULTIPLE)[0])
        pixels = torch.from_numpy(np.asarray(padded, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        pixels = pixels.to(self.device) * 2.0 - 1.0
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            result = self.script.tiled_latent_inference(self.model, self.vae, self.encoder, pixels, self.args,
                                                        device=self.device, light_decoder=None)
        result = torch.nan_to_num(result[0].float() * 0.5 + 0.5, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        array = (result * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        output = self.script.wavelet_color_fix(Image.fromarray(array), padded)
        return output.crop((0, 0, width, height))
