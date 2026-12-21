from pathlib import Path


class Client:
    name: str = ""
    model_id: str = ""
    batch_size: int = 1

    def load(self, device: str) -> None:
        raise NotImplementedError

    def generate(self, prompt: str, image: Path | None = None, max_tokens: int = 256) -> str:
        raise NotImplementedError

    def generate_batch(self, prompts: list[str], images: list[Path | None], max_tokens: int = 256) -> list[str]:
        return [self.generate(prompt, image, max_tokens) for prompt, image in zip(prompts, images)]
