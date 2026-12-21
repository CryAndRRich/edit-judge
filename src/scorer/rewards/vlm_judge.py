import json
import math
from pathlib import Path

from .base import RewardModel

COMMIT = "4609c5d2ebb62fdebf665d3c924686d896ef1f74"
BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
SCORE_RANGE = 25
MAX_PIXELS = 512 * 512
MIN_PIXELS = 64 * 28 * 28
MAX_NEW_TOKENS = 512


class VIEJudge(RewardModel):
    lora: str | None = None
    batch_size = 4
    latency_pairs = 20
    install = ("transformers>=4.56,<5 accelerate",
               f"git+https://github.com/VectorSpaceLab/EditScore.git@{COMMIT} --no-deps",
               "json-repair regex qwen-vl-utils peft")

    def load(self, device: str) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        from editscore import vie_prompts
        from editscore.mllm_tools.qwen25vl import apply_chat_template
        from editscore.utils import mllm_output_to_dict

        dtype = torch.float16 if device == "cuda" else torch.float32
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL, dtype=dtype, device_map="auto" if device == "cuda" else None)
        if self.lora:
            print(f"merged the LoRA into {merge_lora(model, self.lora)} layers", flush=True)
        self.model = model.eval()
        self.processor = AutoProcessor.from_pretrained(
            BASE_MODEL, size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS})
        self.processor.tokenizer.padding_side = "left"
        context = vie_prompts._context_no_delimit_reasoning_first
        self.consistency_prompt = "\n".join([context, vie_prompts._prompts_0shot_two_image_edit_rule,
                                             vie_prompts._prompts_0shot_tie_rule_SC.replace("10", str(SCORE_RANGE))])
        self.quality_prompt = "\n".join([context, vie_prompts._prompts_0shot_rule_PQ.replace("10", str(SCORE_RANGE))])
        self.chat_template, self.parse = apply_chat_template, mllm_output_to_dict

    def generate(self, texts: list[str], images: list) -> list[str]:
        import torch

        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        return [answer.strip() for answer in self.processor.batch_decode(
            output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]

    def scores_of(self, answer: str, text: str) -> tuple[list[float], bool]:
        parsed = self.parse(answer, give_up_parsing=False, text_prompt=text, score_range=SCORE_RANGE)
        values = parsed.get("score") if isinstance(parsed, dict) else None
        try:
            values = [float(value) for value in values]
        except (TypeError, ValueError):
            values = None
        if not values or any(not 0 <= value <= SCORE_RANGE for value in values):
            return [SCORE_RANGE / 2], False
        return values, True

    def score(self, batch):
        texts, images = [], []
        for item, original, edit in batch:
            texts.append(self.chat_template(self.consistency_prompt.replace("<instruction>", item.text), 2))
            images += [original, edit]
        for _, _, edit in batch:
            texts.append(self.chat_template(self.quality_prompt, 1))
            images.append(edit)
        answers = self.generate(texts, images)
        results = []
        for index, (item, _, _) in enumerate(batch):
            consistency_answer, quality_answer = answers[index], answers[len(batch) + index]
            consistency, consistency_parsed = self.scores_of(consistency_answer, item.text)
            quality, quality_parsed = self.scores_of(quality_answer, item.text)
            scale = SCORE_RANGE / 10
            semantic, perceptual = min(consistency) / scale, min(quality) / scale
            parsed = consistency_parsed and quality_parsed
            results.append({"score": round(math.sqrt(semantic * perceptual), 4) if parsed else None,
                            "prompt_following": round(consistency[0] / scale, 3),
                            "overediting": round(consistency[1] / scale, 3) if len(consistency) > 1 else None,
                            "perceptual_quality": round(perceptual, 3),
                            "parsed": parsed,
                            "sc_answer": consistency_answer[:1500], "pq_answer": quality_answer[:1500]})
        return results


def merge_lora(model, repo: str) -> int:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    config = json.loads(Path(hf_hub_download(repo, "adapter_config.json")).read_text())
    plain = (config.get("peft_type") == "LORA" and config.get("bias", "none") == "none" and not config.get("use_dora")
             and not config.get("use_rslora") and not config.get("modules_to_save") and not config.get("rank_pattern")
             and not config.get("alpha_pattern") and not config.get("fan_in_fan_out"))
    if not plain:
        raise SystemExit(f"{repo}: not a plain LoRA, merge it with PEFT instead")
    scaling = config["lora_alpha"] / config["r"]
    adapter = load_file(hf_hub_download(repo, "adapter_model.safetensors"))
    layers = dict(model.named_modules())
    merged = 0
    for key, down in adapter.items():
        if not key.endswith(".lora_A.weight"):
            continue
        name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        if name not in layers:
            raise SystemExit(f"{repo}: the model has no layer {name!r}")
        weight = layers[name].weight
        up = adapter[key.replace(".lora_A.", ".lora_B.")].to(weight.device, torch.float32)
        with torch.no_grad():
            weight.copy_((weight.float() + scaling * (up @ down.to(weight.device, torch.float32))).to(weight.dtype))
        merged += 1
    if merged * 2 != len(adapter):
        raise SystemExit(f"{repo}: {len(adapter)} tensors for {merged} layers")
    return merged


class QwenJudge(VIEJudge):
    name = "qwen-judge"
    model_id = f"{BASE_MODEL}, zero-shot, EditScore prompts (code {COMMIT[:7]})"


class EditScoreJudge(VIEJudge):
    name = "editscore"
    lora = "EditScore/EditScore-7B"
    model_id = f"{lora} LoRA on {BASE_MODEL} (code {COMMIT[:7]})"
