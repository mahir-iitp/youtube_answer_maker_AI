# YouTube Answer Maker AI

A lightweight Retrieval-Augmented Generation (RAG) tool that lets you ask questions about any YouTube video using its transcript, right from your terminal.

## Features

- Automatic YouTube transcript extraction
- Automatic video ID extraction (watch, youtu.be, shorts, embed links)
- Text chunking with overlap
- Semantic embeddings using Sentence Transformers
- Vector similarity search using FAISS
- Answer generation using Hugging Face FLAN-T5
- Per-video cache, so follow-up questions are fast

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/mahir-iitp/youtube_answer_maker_AI.git
cd youtube_answer_maker_AI
pip install .
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/mahir-iitp/youtube_answer_maker_AI.git
```

> Tip: use a virtual environment (`python -m venv .venv`) to keep dependencies clean.

## Usage

### Terminal (interactive)

```bash
python -m youtube_rag
```

You will be asked for a YouTube URL, then you can ask as many questions as you like.

### Terminal (one-liner)

```bash
python -m youtube_rag "https://www.youtube.com/watch?v=VIDEO_ID" -q "What is the main topic of this video?"
```

If `pip` put the `youtube-rag` command on your PATH, you can also just type `youtube-rag`.

### Python

```python
from youtube_rag import answer_question

url = "https://www.youtube.com/watch?v=VIDEO_ID"
print(answer_question(url, "What is the main topic of this video?"))
```

See [`examples/example.py`](examples/example.py) for a full interactive example.

## How it works

1. Fetch the video transcript.
2. Split it into overlapping 100-word chunks.
3. Embed chunks with `all-MiniLM-L6-v2` and store them in a FAISS index.
4. Retrieve the top 3 chunks most similar to your question.
5. Feed them to `google/flan-t5-base` to generate the answer.

## Models Used

- Embedding: `sentence-transformers/all-MiniLM-L6-v2`
- LLM: `google/flan-t5-base`
- Vector database: FAISS

## Limitations

- The video must have accessible captions/transcript.
- First run downloads the Hugging Face models (a few hundred MB).
- CPU inference can take a few seconds per answer.
- FLAN-T5 base is small, so answers are short and may miss nuance.

## Project structure

```
youtube_answer_maker_AI/
├── src/youtube_rag/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   └── core.py
├── examples/example.py
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT License. See [LICENSE](LICENSE).
