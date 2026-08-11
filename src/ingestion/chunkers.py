"""Split raw docs into smaller chunks for ingestion into the database.

Strategy: split on markdown ## headers since the source docs are short and
already organized into semantically complete sections ("Cancellations", "Getting here", ...)
within the 500-character boundary.
"""
import re
from dataclasses import dataclass

from .loaders import RawDocument


@dataclass
class Chunk:
    """A chunk of a raw document."""

    text: str
    heading: str
    source: str


def chunk_raw_doc(raw_doc: RawDocument) -> list[Chunk]:
    """Split a raw document into smaller chunks based on markdown ## headers."""
    chunks: list[Chunk] = []
    # Split on markdown ## headers, keeping the header in the split result
    sections = re.split(r"(?<=\n)(## .+?)(?=\n)", raw_doc.text)
    current_heading = ""
    current_text = ""
    for section in sections:
        if section.startswith("## "):
            # If we have accumulated text, create a chunk before moving to the new heading
            if current_text:
                chunks.append(Chunk(text=current_text.strip(), heading=current_heading, source=raw_doc.source))
                current_text = ""
            current_heading = section.strip()
        else:
            current_text += section
    # Add the last chunk if there's any remaining text
    if current_text:
        chunks.append(Chunk(text=current_text.strip(), heading=current_heading, source=raw_doc.source))
    return chunks