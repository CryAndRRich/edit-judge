import importlib

BACKBONES: dict[str, str] = {
    "clip-l14": ".clip:ClipL14",
    "pickscore": ".clip:PickScore",
    "siglip": ".clip:SigLIP",
    "hpsv2": ".hpsv2:HPSv21",
    "dinov2": ".dino:DINOv2Base",
}


def get_backbone(name: str):
    target = BACKBONES.get(name)
    if target is None:
        raise SystemExit(f"no backbone {name!r}; registered: {sorted(BACKBONES)}")
    module, class_name = target.split(":")
    return getattr(importlib.import_module(module, __name__), class_name)()
