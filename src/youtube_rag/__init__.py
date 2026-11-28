"""YouTube RAG Assistant: ask questions about YouTube videos using their transcripts."""

from .core import answer_question, extract_video_id

__version__ = "0.1.0"

__all__ = ["answer_question", "extract_video_id"]
