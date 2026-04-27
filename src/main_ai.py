"""
VibeFinder AI — Interactive CLI entry point.

Run from project root:
    python -m src.main_ai

Requires GEMINI_API_KEY in environment or a .env file at the project root.
"""

import os
import sys

# Load .env before importing agent (which reads the env var at call time)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv optional; user can export the var directly

from src.agent import run

_BANNER = """
================================================================
         VibeFinder AI — Powered by Gemini + RAG
================================================================
Tell me what kind of music you want and I'll find your vibe.

Examples:
  "Chill lofi beats for late-night studying"
  "High energy workout songs, something pumped and intense"
  "Acoustic jazz for a cozy rainy evening"
  "Nostalgic synthwave, something from the 2010s"

Type 'quit' or press Ctrl-C to exit.
================================================================
"""


def main() -> None:
    print(_BANNER)

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            sys.exit(0)

        if not query:
            continue

        if query.lower() in {"quit", "exit", "q", "bye"}:
            print("Goodbye!")
            sys.exit(0)

        try:
            run(query, verbose=True)
        except EnvironmentError as exc:
            print(f"\nConfiguration error: {exc}")
            sys.exit(1)
        except Exception as exc:
            print(f"\nUnexpected error: {exc}")
            print("Please try a different query or check your API key.")


if __name__ == "__main__":
    main()
