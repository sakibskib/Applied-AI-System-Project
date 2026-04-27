"""
RAG (Retrieval-Augmented Generation) component for VibeFinder AI.

Multi-source retrieval:
  Source 1 — Song catalog (data/songs.csv):
    Scores every song against the parsed user preferences and returns the
    top-k most relevant tracks as a labeled context block.

  Source 2 — Genre knowledge base (data/genre_knowledge.txt):
    Looks up the genre entry matching the user's preferred genre and returns
    its description (typical energy, mood, BPM, use cases) so the LLM can
    write more accurate, specific explanations.

Both context blocks are combined before being passed to the LLM.
"""

from typing import List, Dict, Tuple, Optional
from src.recommender import load_songs, score_song


# ---------------------------------------------------------------------------
# Source 1: Song catalog
# ---------------------------------------------------------------------------

def build_song_context(song: Dict) -> str:
    """Format a single song as a human-readable context string."""
    return (
        f"'{song['title']}' by {song['artist']} | Genre: {song['genre']} | "
        f"Mood: {song['mood']} | Energy: {song['energy']:.2f} | "
        f"Acousticness: {song['acousticness']:.2f} | Popularity: {song['popularity']} | "
        f"Decade: {song['release_decade']} | Mood Tag: {song['mood_tag']}"
    )


def retrieve_songs(query_prefs: Dict, songs: List[Dict], k: int = 8) -> List[Tuple[Dict, float]]:
    """
    Retrieve top-k most relevant songs from the catalog for a given user
    preference dict using the existing rule-based scorer as the retrieval function.
    Returns list of (song, score) tuples sorted by relevance descending.
    """
    scored = []
    for song in songs:
        score, _ = score_song(query_prefs, song)
        scored.append((song, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def format_song_context_block(retrieved: List[Tuple[Dict, float]]) -> str:
    """Format retrieved songs into a labeled context block for the LLM."""
    lines = ["RETRIEVED SONG CATALOG CONTEXT:"]
    for rank, (song, score) in enumerate(retrieved, 1):
        lines.append(f"  {rank}. {build_song_context(song)}  [relevance: {score:.2f}]")
    return "\n".join(lines)


def load_catalog(csv_path: str) -> List[Dict]:
    """Load the full song catalog from CSV."""
    return load_songs(csv_path)


# ---------------------------------------------------------------------------
# Source 2: Genre knowledge base
# ---------------------------------------------------------------------------

def load_genre_knowledge(txt_path: str) -> Dict[str, str]:
    """
    Parse the genre knowledge text file into a dict mapping genre name → description.
    Each entry starts with a line of the form 'GENRE: <name>'.
    """
    knowledge: Dict[str, str] = {}
    with open(txt_path, encoding="utf-8") as f:
        content = f.read()

    # Split on '---' separators
    sections = content.split("---")
    for section in sections:
        section = section.strip()
        if not section.startswith("GENRE:"):
            continue
        lines = section.splitlines()
        # First line: "GENRE: lofi"
        genre_name = lines[0].replace("GENRE:", "").strip().lower()
        body = "\n".join(lines[1:]).strip()
        knowledge[genre_name] = body

    return knowledge


def retrieve_genre_context(genre: str, knowledge: Dict[str, str]) -> Optional[str]:
    """
    Return the knowledge-base entry for the given genre, or None if not found.
    Tries exact match first, then partial match (e.g. 'indie pop' → 'indie pop').
    """
    genre_lower = genre.lower().strip()
    if genre_lower in knowledge:
        return f"GENRE KNOWLEDGE — {genre.upper()}:\n{knowledge[genre_lower]}"

    # Partial match fallback
    for key, value in knowledge.items():
        if key in genre_lower or genre_lower in key:
            return f"GENRE KNOWLEDGE — {key.upper()} (matched from '{genre}'):\n{value}"

    return None


# ---------------------------------------------------------------------------
# Combined multi-source context builder
# ---------------------------------------------------------------------------

def build_combined_context(
    query_prefs: Dict,
    catalog: List[Dict],
    knowledge: Dict[str, str],
    k: int = 8,
) -> Tuple[List[Tuple[Dict, float]], str]:
    """
    Perform multi-source retrieval and return (retrieved_songs, combined_context_string).

    Source 1: top-k songs from the catalog scored against query_prefs.
    Source 2: genre knowledge entry for the user's preferred genre.

    The combined context string is what gets passed to the LLM.
    """
    # Source 1
    retrieved = retrieve_songs(query_prefs, catalog, k=k)
    song_block = format_song_context_block(retrieved)

    # Source 2
    genre = query_prefs.get("genre", "")
    genre_block = retrieve_genre_context(genre, knowledge)

    parts = [song_block]
    if genre_block:
        parts.append(genre_block)

    combined = "\n\n".join(parts)
    return retrieved, combined
