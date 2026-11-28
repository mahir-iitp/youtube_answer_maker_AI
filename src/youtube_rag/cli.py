"""Command-line interface: `youtube-rag <url>` or `python -m youtube_rag <url>`."""

import argparse
import sys

from .core import answer_question, build_index, extract_video_id


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="youtube-rag",
        description="Ask questions about a YouTube video using its transcript.",
    )
    parser.add_argument("url", nargs="?", help="YouTube video URL")
    parser.add_argument("-q", "--question", help="Ask a single question and exit")
    args = parser.parse_args(argv)

    url = args.url or input("Enter YouTube URL: ").strip()

    try:
        video_id = extract_video_id(url)
        print("Processing transcript (first run downloads models, please wait)...")
        build_index(video_id)

        if args.question:
            print("\nAI Answer:", answer_question(url, args.question))
            return

        while True:
            question = input("\nAsk your question: ").strip()
            if question:
                print("\nAI Answer:", answer_question(url, question))
            choice = input("\nAsk another question? (yes/no): ").strip().lower()
            if choice not in ("yes", "y"):
                print("Thank you for using YouTube RAG Assistant!")
                break
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
