"""Локальные голосовые заметки в Markdown."""

__version__ = "0.1.0"

from .core import (
    NoteDraft,
    Segment,
    create_local_client,
    diarize_segments,
    save_note,
    save_subtitles,
    structure,
    subtitles_text,
    transcribe,
    transcript_text,
)

__all__ = [
    "NoteDraft", "Segment", "create_local_client", "diarize_segments", "save_note", "save_subtitles",
    "structure", "subtitles_text", "transcribe", "transcript_text",
]
