"""Core RAG pipeline: transcript -> chunks -> embeddings -> FAISS -> FLAN-T5 answer."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL_NAME = "google/flan-t5-base"

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

# Cache: video_id -> (chunks, faiss_index). Lets users ask many questions
# about the same video without re-downloading / re-embedding.
_VIDEO_CACHE: Dict[str, Tuple[List[str], object]] = {}


def extract_video_id(url: str) -> str:
    """Return the 11-character video ID from a YouTube URL (or a bare ID)."""
    url = url.strip()
    if _VIDEO_ID_RE.match(url):
        return url

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    video_id = None

    if host in ("www.youtube.com", "youtube.com", "m.youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            m = re.match(r"^/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})", parsed.path)
            if m:
                video_id = m.group(1)
    elif host == "youtu.be":
        video_id = parsed.path.lstrip("/").split("/")[0]

    if not video_id or not _VIDEO_ID_RE.match(video_id):
        raise ValueError(f"Could not extract a valid YouTube video ID from: {url!r}")
    return video_id


def fetch_transcript(video_id: str) -> str:
    """Download the transcript text for a video."""
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    try:
        transcript = api.fetch(video_id)
    except Exception:
        # Fall back to whatever transcript language is available.
        try:
            transcript = next(iter(api.list(video_id))).fetch()
        except Exception as exc:
            raise RuntimeError(
                "Could not get a transcript for this video. "
                "It may have no captions, be private, or be region-restricted."
            ) from exc

    text = " ".join(snippet.text for snippet in transcript)
    if not text.strip():
        raise RuntimeError("The transcript for this video is empty.")
    return text


def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> List[str]:
    """Split text into word-based chunks with overlap."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    step = chunk_size - overlap
    return [
        " ".join(words[i : i + chunk_size])
        for i in range(0, len(words), step)
        if words[i : i + chunk_size]
    ]


@lru_cache(maxsize=1)
def _get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@lru_cache(maxsize=1)
def _get_llm():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL_NAME)
    return tokenizer, model


def build_index(video_id: str) -> Tuple[List[str], object]:
    """Build (or fetch from cache) the chunks + FAISS index for a video."""
    if video_id in _VIDEO_CACHE:
        return _VIDEO_CACHE[video_id]

    import faiss
    import numpy as np

    chunks = chunk_text(fetch_transcript(video_id))
    embeddings = _get_embedding_model().encode(
        chunks, normalize_embeddings=True, show_progress_bar=False
    )
    embeddings = np.array(embeddings, dtype="float32")

    # Inner product on L2-normalised vectors == cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    _VIDEO_CACHE[video_id] = (chunks, index)
    return chunks, index


def retrieve_context(video_id: str, question: str, top_k: int = 3) -> List[str]:
    """Return the top_k transcript chunks most relevant to the question."""
    import numpy as np

    chunks, index = build_index(video_id)
    query_emb = _get_embedding_model().encode(
        [question], normalize_embeddings=True, show_progress_bar=False
    )
    query_emb = np.array(query_emb, dtype="float32")
    _, indices = index.search(query_emb, min(top_k, len(chunks)))
    return [chunks[i] for i in indices[0] if i != -1]


def generate_answer(question: str, context_chunks: List[str]) -> str:
    """Generate an answer with FLAN-T5 from the retrieved context."""
    tokenizer, model = _get_llm()
    context = "\n\n".join(context_chunks)
    prompt = (
        "Answer the question using only the provided context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = model.generate(**inputs, max_new_tokens=150)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def answer_question(youtube_url: str, question: str) -> str:
    """Answer a question about a YouTube video using its transcript."""
    video_id = extract_video_id(youtube_url)
    context = retrieve_context(video_id, question)
    return generate_answer(question, context)
