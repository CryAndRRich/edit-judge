import hashlib
import inspect
import math
import re
import time

from ..common.device import check_heavy_run, pick_device
from ..common.io import append_jsonl, iter_jsonl
from ..paths import EDITORS_DIR, SAMPLES_DIR
from .plan import DEFAULT_CLIENT, DEFAULT_VERSION, keep_subjects, load_plans, plan_version, prompt_id
from .samples import load_task_samples

DINO_ID = "IDEA-Research/grounding-dino-base"
SAM_ID = "facebook/sam2.1-hiera-large"
BOX_THRESHOLD = 0.4
TEXT_THRESHOLD = 0.3
QWEN_BOX_MARGIN = 0.10
MAX_BOXES = 6
DILATE = {"remove": 15, "replace": 8, "add": 0, "background": 0, "recolor": 4}
MASK_OPS = tuple(DILATE)
KEEP_EDGE = 4
ANCHOR_GROW = 0.25
MAX_ADD_SHARE = 0.30
BODY_PARTS = {
    "face": ("beard", "facial hair", "moustache", "mustache", "goatee", "stubble", "sideburn", "glasses",
             "sunglasses", "spectacles", "makeup", "make-up", "lipstick", "eyeliner", "eyeshadow", "mascara",
             "freckle", "face paint", "eyebrow", "eyelash", "earring", "nose ring", "face mask"),
    "head": ("hat", "cap", "crown", "helmet", "hair", "wig", "headband", "halo", "horn", "tiara", "beanie",
             "bunny ears", "cat ears", "hood"),
}
GROUNDING = 4
MASKS_DIR = EDITORS_DIR / "masks"
MASKS_INDEX = MASKS_DIR / "masks.jsonl"


def mask_path(sample_id: str):
    return MASKS_DIR / f"{sample_id}.png"


def load_masks(version: int = DEFAULT_VERSION) -> dict[str, dict]:
    return {row["id"]: row for row in iter_jsonl(MASKS_INDEX)
            if row.get("plan") == prompt_id(version) and row.get("grounding", 1) == GROUNDING}


def mask_digest(mask) -> str:
    return hashlib.sha1(f"{mask.size}".encode() + mask.tobytes()).hexdigest()[:16]


def dino_text(phrase: str) -> str:
    return phrase.lower().strip().rstrip(".") + "."


def dilate(mask, pixels: int):
    from PIL import ImageFilter
    for _ in range(pixels):
        mask = mask.filter(ImageFilter.MaxFilter(3))
    return mask


def box_mask(size: tuple[int, int], boxes: list[list[float]]):
    from PIL import Image, ImageDraw
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for left, top, right, bottom in boxes:
        draw.rectangle([left, top, right, bottom], fill=255)
    return mask


def inside(box: list[float], region: list[float], margin: float = QWEN_BOX_MARGIN) -> bool:
    left, top, right, bottom = region
    margin_x, margin_y = (right - left) * margin, (bottom - top) * margin
    centre_x, centre_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return left - margin_x <= centre_x <= right + margin_x and top - margin_y <= centre_y <= bottom + margin_y


def choose_boxes(found: list[list[float]], qwen_box: list[int] | None, phrase: str) -> list[list]:
    if qwen_box is not None:
        kept = [[*box, phrase, "dino"] for box in found if inside(box, qwen_box)]
        return kept[:MAX_BOXES] or [[*qwen_box, 1.0, phrase, "qwen"]]
    return [[*found[0], phrase, "dino"]] if found else []


class Grounder:
    def load(self, device: str) -> None:
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model,
                                  Sam2Processor)

        self.torch, self.device = torch, device
        self.dino_processor = AutoProcessor.from_pretrained(DINO_ID)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(device).eval()
        self.sam_processor = Sam2Processor.from_pretrained(SAM_ID)
        self.sam = Sam2Model.from_pretrained(SAM_ID, dtype=torch.float32).to(device).eval()
        params = inspect.signature(self.dino_processor.post_process_grounded_object_detection).parameters
        self.threshold_arg = "box_threshold" if "box_threshold" in params else "threshold"

    def find(self, image, phrase: str) -> list[list[float]]:
        inputs = self.dino_processor(images=image, text=dino_text(phrase), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.dino(**inputs)
        result = self.dino_processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], **{self.threshold_arg: BOX_THRESHOLD}, text_threshold=TEXT_THRESHOLD,
            target_sizes=[image.size[::-1]])[0]
        boxes = [[*(round(float(value), 1) for value in box), round(float(score), 3)]
                 for box, score in zip(result["boxes"].tolist(), result["scores"].tolist())]
        return sorted(boxes, key=lambda box: -box[4])

    def segment(self, image, boxes: list[list[float]]):
        from PIL import Image
        inputs = self.sam_processor(images=image, input_boxes=[[[float(value) for value in box[:4]] for box in boxes]],
                                    return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        union = masks.reshape(-1, *masks.shape[-2:]).bool().any(0).numpy()
        return Image.fromarray(union.astype("uint8") * 255, mode="L")


def locate(grounder, image, phrases: list[str], qwen_boxes: list | None, drop_unboxed: bool = True) -> list[list]:
    qwen_boxes = list(qwen_boxes or [])
    qwen_boxes += [None] * (len(phrases) - len(qwen_boxes))
    if drop_unboxed and any(box is not None for box in qwen_boxes):
        kept = [(kept_phrase, kept_box) for kept_phrase, kept_box in zip(phrases, qwen_boxes) if kept_box is not None]
        phrases, qwen_boxes = [kept_phrase for kept_phrase, _ in kept], [kept_box for _, kept_box in kept]
    boxes = []
    for phrase, qwen_box in zip(phrases, qwen_boxes):
        boxes += choose_boxes(grounder.find(image, phrase), qwen_box, phrase)
    return boxes


def grown(boxes: list[list], size: tuple[int, int], share: float) -> list[int]:
    left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
    right, bottom = max(box[2] for box in boxes), max(box[3] for box in boxes)
    grow_x, grow_y = (right - left) * share, (bottom - top) * share
    return [round(max(0, left - grow_x)), round(max(0, top - grow_y)),
            round(min(size[0], right + grow_x)), round(min(size[1], bottom + grow_y))]


def body_part(instruction: str) -> str | None:
    text = instruction.lower()
    for part, words in BODY_PARTS.items():
        if any(re.search(rf"\b{re.escape(word)}(s|es)?\b", text) for word in words):
            return part
    return None


def capped(region: list[int], size: tuple[int, int], share: float = MAX_ADD_SHARE) -> list[int]:
    left, top, right, bottom = region
    limit = share * size[0] * size[1]
    if (right - left) * (bottom - top) <= limit:
        return region
    scale = math.sqrt(limit / ((right - left) * (bottom - top)))
    centre_x, centre_y = (left + right) / 2, (top + bottom) / 2
    half_w, half_h = (right - left) * scale / 2, (bottom - top) * scale / 2
    return [round(centre_x - half_w), round(centre_y - half_h), round(centre_x + half_w), round(centre_y + half_h)]


def needs_detectors(plan: dict, instruction: str = "") -> bool:
    return plan["op"] != "add" or bool(plan.get("anchor") or plan.get("keep") or body_part(instruction))


def sample_mask(grounder, image, plan: dict, instruction: str = ""):
    from PIL import ImageChops, ImageOps

    op = plan["op"]
    keep, keep_qwen = keep_subjects(plan)
    if op == "add":
        part = body_part(instruction)
        if part:
            pairs = [(subject, box) for subject, box in zip(keep, keep_qwen or [None] * len(keep))
                     if subject != plan.get("anchor")]
            keep, keep_qwen = [subject for subject, _ in pairs], [box for _, box in pairs]
            plan = {**plan, "anchor": part, "anchor_box": plan.get("anchor_box") or plan.get("box")}
        if plan.get("anchor"):
            anchor = locate(grounder, image, [plan["anchor"]], [plan.get("anchor_box")])
            if not anchor:
                return None, []
            region, boxes = grown(anchor, image.size, ANCHOR_GROW), [[*box[:6], "anchor:" + box[6]] for box in anchor]
        elif plan.get("box"):
            region, boxes = plan["box"], [[*plan["box"], 1.0, "new", "plan"]]
        else:
            return None, []
        region = capped(region, image.size)
        mask = box_mask(image.size, [region])
        if keep:
            centre = [(region[0] + region[2]) / 2, (region[1] + region[3]) / 2] * 2
            kept = [box for box in locate(grounder, image, keep, keep_qwen, drop_unboxed=False)
                    if not (plan.get("anchor") and inside(centre, box[:4], 0.0))]
            if kept:
                mask = ImageChops.subtract(mask, dilate(grounder.segment(image, kept), KEEP_EDGE))
                boxes += [[*box[:6], "keep:" + box[6]] for box in kept]
        return mask, boxes
    if op == "background":
        if not keep:
            return None, []
        boxes = [[*box[:6], "keep:" + box[6]] for box in locate(grounder, image, keep, keep_qwen, drop_unboxed=False)]
        if not boxes:
            return None, []
        return ImageOps.invert(dilate(grounder.segment(image, boxes), KEEP_EDGE)), boxes
    boxes = locate(grounder, image, plan["targets"], plan.get("target_boxes"))
    if not boxes:
        return None, []
    return grounder.segment(image, boxes), boxes


def final_mask(grounder, image, plan: dict, instruction: str = ""):
    mask, boxes = sample_mask(grounder, image, plan, instruction)
    if mask is None or not mask.getbbox():
        return None, boxes
    return dilate(mask, DILATE[plan["op"]]), boxes


def run(task: str, client_name: str = DEFAULT_CLIENT, version: int | None = None, limit: int | None = None,
        device: str | None = None, allow_cpu: bool = False) -> dict:
    from PIL import Image

    version = version or plan_version(task)
    samples = load_task_samples(task, limit)
    plans = load_plans(client_name, version)
    done = load_masks(version)
    todo = [candidate for candidate in samples if candidate["id"] not in done and candidate["op"] in MASK_OPS]
    device = pick_device(device)
    check_heavy_run(device, len(todo), allow_cpu)
    counts = {"ok": 0, "no-mask": 0, "no-plan": 0}
    if not todo:
        return {"task": task, "masked": 0, "already_done": len(samples)}
    grounder = None
    started = time.monotonic()
    for index, sample in enumerate(todo):
        plan = plans.get(sample["id"])
        if plan is None:
            counts["no-plan"] += 1
            print(f"{sample['id']}: no plan; run `plan` first", flush=True)
            continue
        plan = {**plan, "plan": prompt_id(version)}
        with Image.open(SAMPLES_DIR / sample["id"] / "original.jpg") as opened:
            image = opened.convert("RGB")
        if grounder is None and needs_detectors(plan, sample["instruction"]):
            grounder = Grounder()
            grounder.load(device)
            print(f"loaded Grounding DINO and SAM 2.1 on {device}", flush=True)
        mask, boxes = final_mask(grounder, image, plan, sample["instruction"])
        row = {"id": sample["id"], "op": plan["op"], "plan": prompt_id(version), "grounding": GROUNDING,
               "digest": None, "boxes": boxes}
        if mask is None:
            row.update(status="no-mask", coverage=0.0)
        else:
            mask_path(sample["id"]).parent.mkdir(parents=True, exist_ok=True)
            mask.save(mask_path(sample["id"]))
            row.update(status="ok", coverage=round(mask.histogram()[255] / (image.width * image.height), 4),
                       digest=mask_digest(mask))
        counts[row["status"]] += 1
        append_jsonl(MASKS_INDEX, [row])
        sources = ",".join(sorted({box[-1] for box in boxes})) or "-"
        print(f"mask {index + 1}/{len(todo)} {sample['id']} {plan['op']} {row['status']} {row['coverage']:.1%} "
              f"({len(boxes)} boxes: {sources})", flush=True)
    return {"task": task, **counts, "seconds": round(time.monotonic() - started, 1)}
