"""Локальные голосовые заметки в Markdown."""

__version__ = "0.1.0"

from .core import NoteDraft, Segment, create_local_client, save_note, structure, transcribe, transcript_text

__all__ = ["NoteDraft", "Segment", "create_local_client", "save_note", "structure", "transcribe", "transcript_text"]
