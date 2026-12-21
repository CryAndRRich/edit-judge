import csv
import hashlib

REPO, REVISION = "peter-sushko/RealEdit", "e3a1da4e7a316a3aa4e302a582df3fee43d30db8"
FILES = ("RealEdit_train_split_urls.csv", "RealEdit_test_split_urls.csv")


def realedit_sample_id(post_id: str) -> str:
    return hashlib.sha1(f"realedit:{post_id}".encode()).hexdigest()[:12]


def realedit_instructions() -> dict[str, str]:
    from huggingface_hub import hf_hub_download
    instructions = {}
    for name in FILES:
        path = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION)
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                text = (row["instruction"] or "").strip()
                if text:
                    instructions.setdefault(realedit_sample_id(row["input_image_name"].rsplit(".", 1)[0]), text)
    return instructions
