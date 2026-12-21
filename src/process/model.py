from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Edit:
    image: Path
    note: str | None = None
    ref: str = ""


@dataclass
class Candidate:
    source: str
    key: str
    request: str
    originals: list[Path | None]
    edits: list[Edit] = field(default_factory=list)
    trainable: bool = True
    complete: bool = True

    @property
    def files(self) -> list[Path]:
        return [original for original in self.originals if original is not None] + [edit.image for edit in self.edits]
