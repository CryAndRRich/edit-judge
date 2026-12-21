import json
import re

from .schema import (BACKGROUND_REMOVALS, COLOUR_VERBS, COLOUR_WORDS, ENHANCE_REMOVALS, FORMAT_WORDS, HUMOROUS,
                     OPERATION_WORDS, OPERATIONS, SUBJECT_WORDS, SUBJECTS, RequestAnalysis, normalize)

LOOSE_OPERATIONS = {word: name for name, words in OPERATION_WORDS.items() for word in words}
LOOSE_SUBJECTS = {word: name for name, words in SUBJECT_WORDS.items() for word in words}
PLACEHOLDER = {"operation": "Other", "subject": "Other"}


def word_key(text: str) -> str:
    return text.lower().replace("_", " ").replace("-", " ").strip(".").strip()


def loose_category(text: str) -> tuple[str, str]:
    words = text.replace("-", " ").split()
    if words and word_key(words[0]) in BACKGROUND_REMOVALS:
        return "Remove", "Background"
    operation = verb_operation(words)
    rest = words[1:] if operation else words
    for cut in (2, 1) if operation is None else ():
        if len(words) >= cut:
            head = " ".join(words[:cut])
            operation = normalize(head, OPERATIONS) or LOOSE_OPERATIONS.get(word_key(head))
            if operation:
                rest = words[cut:]
                break
    if operation == "Remove" and word_key(" ".join(rest)) in ENHANCE_REMOVALS:
        return "Enhance", "Other"
    for start in range(len(rest)):
        for cut in (2, 1):
            if start + cut <= len(rest):
                part = " ".join(rest[start:start + cut])
                subject = normalize(part, SUBJECTS) or LOOSE_SUBJECTS.get(word_key(part))
                if subject:
                    return operation or "Other", subject
    return operation or "Other", "Other"


def verb_operation(words: list[str]) -> str | None:
    if not words or word_key(words[0]) not in COLOUR_VERBS:
        return None
    later = {word_key(word) for word in words[1:]}
    if later & COLOUR_WORDS:
        return "Change-Color"
    if word_key(words[0]) == "make":
        return "Image-Formatting" if later & FORMAT_WORDS else "Other"
    return None


def first_subject(words: list[str]) -> tuple[str | None, int]:
    for cut in (2, 1):
        if len(words) >= cut:
            subject = normalize(" ".join(words[:cut]), SUBJECTS)
            if subject:
                return subject, cut
    return None, 0


def read_category(text: str) -> tuple[str | None, str | None, bool]:
    words = text.strip().strip("-*").split()
    for cut in (2, 1):
        if len(words) > cut:
            op = normalize(" ".join(words[:cut]), OPERATIONS)
            if op:
                rest = words[cut:]
                subject = normalize(" ".join(rest), SUBJECTS)
                if subject:
                    return op, subject, False
                subject, used = first_subject(rest)
                return op, subject, subject is not None and used < len(rest)
    if len(words) == 1:
        return normalize(words[0], OPERATIONS), None, False
    return None, None, False


def join_split_pairs(items: list[str]) -> list[str]:
    out, index = [], 0
    while index < len(items):
        if index + 1 < len(items) and normalize(items[index], OPERATIONS) and normalize(items[index + 1], SUBJECTS):
            out.append(f"{items[index]} {items[index + 1]}")
            index += 2
        else:
            out.append(items[index])
            index += 1
    return out


def first_json_object(text: str) -> tuple[dict | None, str | None]:
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start < 0:
        return None, "no JSON object"
    while start >= 0:
        try:
            data, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            return data, None
        start = text.find("{", start + 1)
    return None, "invalid JSON"


def category_text(raw) -> str:
    if isinstance(raw, dict):
        return " ".join(str(raw.get(key) or "").strip() for key in ("operation", "subject")).strip()
    return str(raw)


def parse_answer(text: str, sample_id: str, model: str, prompt: str) -> RequestAnalysis:
    problems = []
    data, problem = first_json_object(text)
    if problem:
        problems.append(problem)
    if isinstance(data, dict):
        instruction = str(data.get("instruction") or "").strip()
        raw_categories = data.get("categories") or []
        if isinstance(raw_categories, (str, dict)):
            raw_categories = [raw_categories]
    else:
        instruction = ""
        raw_categories = re.findall(r"^\s*[-*]?\s*([A-Za-z-]+(?: [A-Za-z/-]+){1,2})\s*$", text, re.M)
    if not instruction and not prompt.startswith("categorize"):
        problems.append("no instruction")
    if instruction.strip().strip(".").lower() == HUMOROUS:
        instruction = HUMOROUS
    categories = []
    for item in join_split_pairs([category_text(raw) for raw in raw_categories]):
        op, subject, extra = read_category(item)
        if op is None and subject is None and categories and normalize(item, SUBJECTS):
            problems.append(f"ignored bare subject {item!r}")
            continue
        if (op is None or subject is None) and isinstance(data, dict):
            op, subject = loose_category(item)
            problems.append(f"mapped {item!r} to '{op} {subject}'")
        if op is None or subject is None:
            problems.append(f"unknown category {item!r}")
            continue
        if extra:
            problems.append(f"extra words in {item!r}")
        if {"operation": op, "subject": subject} not in categories:
            categories.append({"operation": op, "subject": subject})
    if len(categories) > 1 and PLACEHOLDER in categories:
        categories.remove(PLACEHOLDER)
    if not categories:
        problems.append("no category")
    return RequestAnalysis(sample_id, model, prompt, instruction, categories, text, problems)
