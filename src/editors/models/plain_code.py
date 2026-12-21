from ..base import Editor

ACTIONS = ("crop", "rotate", "flip", "resize", "grayscale")
MAX_LONG_SIDE = 2048
FILL = (255, 255, 255)


def carry_out(image, plan: dict):
    from PIL import Image, ImageOps

    action = plan["action"]
    if action == "crop":
        return image.crop(tuple(plan["box"])), True
    if action == "rotate":
        degrees = float(plan["degrees"])
        direction = plan.get("direction") or ""
        if "clockwise" in direction and not direction.startswith(("counter", "anti")):
            degrees = -abs(degrees)
        degrees %= 360
        if degrees % 90 == 0:
            return image.rotate(degrees, expand=True), degrees % 180 != 0
        return image.rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=FILL), False
    if action == "flip":
        vertical = (plan.get("direction") or "horizontal").startswith("vert")
        return (ImageOps.flip(image) if vertical else ImageOps.mirror(image)), False
    if action == "resize":
        if float(plan["scale"]) <= 0:
            raise ValueError(f"resize by a scale of {plan['scale']}")
        factor = min(float(plan["scale"]), MAX_LONG_SIDE / max(image.size))
        size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        return image.resize(size, Image.Resampling.LANCZOS), True
    if action == "grayscale":
        return image.convert("L").convert("RGB"), False
    raise ValueError(f"plain code cannot {action!r}")


class PlainCode(Editor):
    name = "plain-code"
    uses_plan = True
    model_id = "PIL"
    tasks = ("formatting",)
    uses_mask = False
    settings_version = 2
    settings = {"actions": ACTIONS, "max_long_side": MAX_LONG_SIDE, "fill": "white"}

    def applies(self, sample, plan) -> bool:
        if sample["op"] != "format" or plan is None or plan.get("action") not in ACTIONS:
            return False
        needed = {"crop": "box", "rotate": "degrees", "resize": "scale"}.get(plan["action"])
        if needed is not None and plan.get(needed) is None:
            return False
        return plan["action"] != "resize" or float(plan["scale"]) > 0

    def load(self, device: str) -> None:
        pass

    def edit(self, image, mask, prompt: str, seed: int = 0):
        edited, resized = carry_out(image, self.plan)
        self.keep_size = not resized
        return edited
