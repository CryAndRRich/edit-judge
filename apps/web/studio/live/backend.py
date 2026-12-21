import contextlib
import json
import logging
import re
import threading
import time
from pathlib import Path
from string import Template

from ..result_cache import EditContext
from .env import add_repo_path, free_gb
from .gpu_cache import GpuEditors

log = logging.getLogger("studio.live")


REQUEST_PROMPT = "request_v1"
REQUEST_TOKENS = 120
READER_GB = 17.0
GROUNDER_GB = 3.0
CONTEXT_VERSION = 1
PLANNED_OPS = {"remove": "remove", "add": "add_replace", "replace": "add_replace", "background": "add_replace",
               "recolor": "change_color", "format": "formatting"}


def sample_op(task: str, operations) -> str:
    ops = set(operations)
    if task == "remove":
        return "remove"
    if task == "add_replace":
        return "add" if "add" in ops else "background" if "cutout" in ops else "replace"
    if task == "change_color":
        return "colorize" if "colorize" in ops else "recolor"
    if task == "formatting":
        return "cutout" if "cutout" in ops else "format"
    if task == "enhance":
        return "light" if "lowlight" in ops else "enhance"
    if task == "restore":
        return "restore"
    return "open"


def context_version(understood) -> str:
    op = sample_op(understood.task, understood.operations)
    parts = [f"c{CONTEXT_VERSION}", REQUEST_PROMPT, op]
    if op in PLANNED_OPS:
        add_repo_path()
        from src.editors.grounding import GROUNDING
        from src.editors.plan import plan_version
        parts += [f"plan{plan_version(PLANNED_OPS[op])}", f"grounding{GROUNDING}"]
    return "-".join(parts)


def parse_instruction(answer: str) -> str | None:
    match = re.search(r"\{.*\}", answer, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    text = " ".join(str(data.get("instruction") or "").split()) if isinstance(data, dict) else ""
    return text or None


class LiveModels:

    def __init__(self):
        add_repo_path()
        self.client = None
        self.grounder = None
        self.editors = GpuEditors()
        self.lock = threading.RLock()
        self.error = None
        self.warming = None
        try:
            import torch
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except ImportError:
            pass

    def load_reader(self) -> None:
        if self.client is None:
            from src.editors.plan import DEFAULT_CLIENT
            from src.instructions.clients import get_client
            started = time.monotonic()
            self.editors.make_free(READER_GB)
            client = get_client(DEFAULT_CLIENT)
            client.load("cuda")
            self.client = client
            log.info("loaded %s in %.0f s", DEFAULT_CLIENT, time.monotonic() - started)

    def load_grounder(self) -> None:
        if self.grounder is None:
            from src.editors.grounding import Grounder
            started = time.monotonic()
            self.editors.make_free(GROUNDER_GB)
            grounder = Grounder()
            grounder.load("cuda")
            self.grounder = grounder
            log.info("loaded Grounding DINO and SAM 2.1 in %.0f s", time.monotonic() - started)

    def warm(self) -> None:
        try:
            self.warming = "Qwen2.5-VL-7B"
            with self.lock:
                self.load_reader()
            self.warming = "Grounding DINO and SAM 2.1"
            with self.lock:
                self.load_grounder()
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            log.exception("loading the live models failed")
        self.warming = None

    def warm_editors(self, editors: list[str]) -> None:
        for name in editors:
            if not self.editors.stats.get(name, "offload"):
                continue
            self.warming = name
            try:
                with self.lock:
                    if self.editors.where(name) == "disk":
                        self.editors.get(name)
            except Exception:
                log.exception("preloading %s failed", name)
        self.warming = None
        log.info("start-up loading done: %s", self.editors.info())

    def estimate(self, name: str) -> float | None:
        return self.editors.estimate(name)

    def pin(self, names) -> None:
        self.editors.pinned = set(names)

    def unpin(self, name: str) -> None:
        self.editors.pinned.discard(name)

    def english(self, image_path: Path, request: str) -> str | None:
        from src.editors.plan import PROMPTS_DIR
        template = Template((PROMPTS_DIR / f"{REQUEST_PROMPT}.txt").read_text(encoding="utf-8"))
        prompt = template.substitute(request=" ".join(request.split())[:600].replace('"', "'"))
        answer = self.client.generate(prompt, image_path, REQUEST_TOKENS)
        instruction = parse_instruction(answer)
        if instruction is None:
            log.warning("request not understood by Qwen (%r); the request is sent as written", answer[:200])
        return instruction

    def prepare(self, image_path: Path, image, understood) -> EditContext:
        from src.editors.grounding import MASK_OPS, final_mask, needs_detectors
        from src.editors.plan import plan_one, plan_version

        with self.lock:
            context = EditContext(instruction=understood.english, op=sample_op(understood.task,
                                                                                  understood.operations))
            started = time.monotonic()
            self.load_reader()
            context.instruction = self.english(image_path, understood.instruction) or understood.english
            context.seconds["read"] = round(time.monotonic() - started, 2)
            if context.op in PLANNED_OPS:
                started = time.monotonic()
                sample = {"id": image_path.parent.name, "instruction": context.instruction,
                          "request": understood.instruction, "op": context.op}
                context.plan = plan_one(self.client, sample, image_path, plan_version(PLANNED_OPS[context.op]))
                context.seconds["plan"] = round(time.monotonic() - started, 2)
                if context.plan["problems"]:
                    log.info("plan problems: %s", context.plan["problems"])
                if context.op in MASK_OPS:
                    started = time.monotonic()
                    try:
                        if needs_detectors(context.plan, context.instruction):
                            self.load_grounder()
                        context.mask, context.boxes = final_mask(self.grounder, image, context.plan,
                                                                 context.instruction)
                    except Exception:
                        log.exception("finding the region failed; the editors run without a mask")
                        context.mask, context.boxes, context.degraded = None, [], True
                    context.seconds["mask"] = round(time.monotonic() - started, 2)
            return context

    def edit(self, name: str, image, context: EditContext):
        import torch

        from src.editors import get_editor
        from src.editors.base import edit_one

        probe = get_editor(name)
        if not probe.applies({"op": context.op}, context.plan):
            raise ValueError(f"{name} does not apply to this request ({context.op})")
        if probe.uses_mask and context.mask is None:
            raise ValueError("the region to edit was not found in the photo")
        with self.lock:
            editor = self.editors.get(name)
            if editor.uses_mask:
                prompt = context.plan["prompt"] if context.plan else context.instruction
            else:
                prompt = context.instruction
            editor.op, editor.plan = context.op, context.plan
            started = time.monotonic()
            try:
                edited, status = edit_one(editor, image, context.mask, prompt)
            except torch.cuda.OutOfMemoryError:
                log.warning("%s ran out of GPU memory; dropping the other editors and trying again", name)
                self.editors.drop_all(keep=name)
                started = time.monotonic()
                edited, status = edit_one(editor, image, context.mask, prompt)
            self.editors.stats.record(name, edit_s=time.monotonic() - started)
            if status == "black":
                raise ValueError("the model returned a black image")
            return edited

    def info(self) -> dict:
        data = {"reader": self.client is not None, "grounder": self.grounder is not None, **self.editors.info(),
                "loading": self.warming, "error": self.error}
        with contextlib.suppress(Exception):
            data["gpu_free_gb"] = round(free_gb(), 1)
        return data
