"""Load raw static docs from local files and ingest them into the database."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RawDocument:
    """A raw document loaded from a local file."""

    text: str
    source: str # filename - fed into metadata later


def load_static_docs_from_dir(docs_dir: Path | str) -> list[RawDocument]:
    """Load raw static docs from local files in a directory."""
    docs_dir = Path(docs_dir)
    raw_docs: list[RawDocument] = []
    for file_path in docs_dir.glob("*.md"):
        if file_path.is_file():
            text = file_path.read_text(encoding="utf-8")
            raw_docs.append(RawDocument(text=text, source=str(file_path)))
    return raw_docs