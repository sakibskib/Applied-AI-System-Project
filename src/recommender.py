"""
Core recommendation logic for the Music Recommender Simulation.

Public API
----------
Functional:  load_songs · score_song · recommend_songs · apply_diversity_filter
OOP:         Song · UserProfile · Recommender

Constants:   DEFAULT_WEIGHTS · SCORING_MODES
"""

from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import csv


# ---------------------------------------------------------------------------
# Scoring weights
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: Dict[str, float] = {
    "genre":      2.0,   # exact genre match bonus
    "mood":       1.0,   # exact mood label match bonus
    "energy":     1.0,   # max pts for energy proximity (scaled 0–1)
    "acoustic":   0.5,   # bonus when user likes acoustic AND acousticness > 0.6
    "popularity": 0.3,   # max pts for proximity to user's target popularity
    "decade":     0.5,   # exact release-decade match bonus
    "mood_tag":   0.8,   # exact detailed-mood-tag match bonus
}

# Challenge 2 — Multiple Scoring Modes
# Each mode is a complete weight dictionary that emphasises one dimension.
SCORING_MODES: Dict[str, Dict[str, float]] = {
    "default": DEFAULT_WEIGHTS,
    "genre-first": {
        **DEFAULT_WEIGHTS,
        "genre":    4.0,
        "mood":     0.5,
        "energy":   0.5,
        "mood_tag": 0.3,
    },
    "mood-first": {
        **DEFAULT_WEIGHTS,
        "genre":    0.8,
        "mood":     2.5,
        "mood_tag": 2.0,
        "energy":   0.5,
    },
    "energy-focused": {
        **DEFAULT_WEIGHTS,
        "genre":    0.8,
        "mood":     0.5,
        "energy":   3.0,
        "mood_tag": 0.3,
    },
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Song:
    """A single song with audio/metadata attributes."""
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float
    # Challenge 1 — advanced features (default so old test code still works)
    popularity: int = 50
    release_decade: str = "2020s"
    mood_tag: str = "neutral"


@dataclass
class UserProfile:
    """A listener's taste preferences used for scoring."""
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    likes_acoustic: bool
    # Challenge 1 — extended preferences (defaults so existing tests still pass)
    target_popularity: int = 50
    preferred_decade: str = ""
    target_mood_tag: str = ""


# ---------------------------------------------------------------------------
# OOP API
# ---------------------------------------------------------------------------

class Recommender:
    """OOP wrapper — required by the test suite."""

    def __init__(self, songs: List[Song]):
        self.songs = songs

    def _score(self, user: UserProfile, song: Song,
               weights: Optional[Dict[str, float]] = None) -> float:
        """Numeric score for one song vs. a user profile."""
        w = weights or DEFAULT_WEIGHTS
        s = 0.0
        if song.genre == user.favorite_genre:
            s += w["genre"]
        if song.mood == user.favorite_mood:
            s += w["mood"]
        s += w["energy"] * (1.0 - abs(song.energy - user.target_energy))
        if user.likes_acoustic and song.acousticness > 0.6:
            s += w["acoustic"]
        # Advanced features
        pop_sim = 1.0 - abs(song.popularity - user.target_popularity) / 100.0
        s += w.get("popularity", 0) * pop_sim
        if user.preferred_decade and song.release_decade == user.preferred_decade:
            s += w.get("decade", 0)
        if user.target_mood_tag and song.mood_tag == user.target_mood_tag:
            s += w.get("mood_tag", 0)
        return s

    def recommend(self, user: UserProfile, k: int = 5,
                  weights: Optional[Dict[str, float]] = None,
                  diversity: bool = False) -> List[Song]:
        """Top-k songs by score. Pass diversity=True to enforce genre/artist variety."""
        sorted_songs = sorted(
            self.songs,
            key=lambda s: self._score(user, s, weights),
            reverse=True,
        )
        if not diversity:
            return sorted_songs[:k]

        # Inline diversity filter operating directly on Song objects
        result: List[Song] = []
        genre_counts: Dict[str, int] = {}
        artist_counts: Dict[str, int] = {}
        for song in sorted_songs:
            if genre_counts.get(song.genre, 0) >= 2:
                continue
            if artist_counts.get(song.artist, 0) >= 1:
                continue
            genre_counts[song.genre] = genre_counts.get(song.genre, 0) + 1
            artist_counts[song.artist] = artist_counts.get(song.artist, 0) + 1
            result.append(song)
            if len(result) == k:
                break
        return result

    def explain_recommendation(self, user: UserProfile, song: Song,
                                weights: Optional[Dict[str, float]] = None) -> str:
        """Plain-language explanation for a single recommendation."""
        w = weights or DEFAULT_WEIGHTS
        reasons = []
        if song.genre == user.favorite_genre:
            reasons.append(f"genre matches your favorite ({song.genre}, +{w['genre']:.1f})")
        if song.mood == user.favorite_mood:
            reasons.append(f"mood matches ({song.mood}, +{w['mood']:.1f})")
        sim = 1.0 - abs(song.energy - user.target_energy)
        pts = w["energy"] * sim
        if sim >= 0.85:
            reasons.append(
                f"energy very close (song {song.energy:.2f} vs target {user.target_energy:.2f}, +{pts:.2f})"
            )
        elif sim >= 0.65:
            reasons.append(
                f"energy somewhat close (song {song.energy:.2f} vs target {user.target_energy:.2f}, +{pts:.2f})"
            )
        if user.likes_acoustic and song.acousticness > 0.6:
            reasons.append(f"strong acoustic feel ({song.acousticness:.2f}, +{w['acoustic']:.1f})")
        if user.target_mood_tag and song.mood_tag == user.target_mood_tag:
            reasons.append(f"mood tag match: {song.mood_tag} (+{w.get('mood_tag', 0):.1f})")
        if not reasons:
            reasons.append("partial match across available features")
        return "; ".join(reasons)


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------

def load_songs(csv_path: str) -> List[Dict]:
    """Read songs.csv and return a list of dicts with typed numeric fields."""
    songs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            songs.append({
                "id":             int(row["id"]),
                "title":          row["title"],
                "artist":         row["artist"],
                "genre":          row["genre"],
                "mood":           row["mood"],
                "energy":         float(row["energy"]),
                "tempo_bpm":      float(row["tempo_bpm"]),
                "valence":        float(row["valence"]),
                "danceability":   float(row["danceability"]),
                "acousticness":   float(row["acousticness"]),
                # Challenge 1 — advanced features (safe defaults if column absent)
                "popularity":     int(row.get("popularity", 50)),
                "release_decade": row.get("release_decade", "2020s"),
                "mood_tag":       row.get("mood_tag", "neutral"),
            })
    return songs


def score_song(user_prefs: Dict, song: Dict,
               weights: Optional[Dict[str, float]] = None) -> Tuple[float, List[str]]:
    """
    Score one song against user preferences; return (total_score, reason_strings).

    Default scoring recipe
    ----------------------
    genre match       +2.0
    mood match        +1.0
    energy proximity  +0.0 – 1.0   (weight × (1 − |song − target|))
    acoustic bonus    +0.5         (if likes_acoustic and acousticness > 0.6)
    popularity prox.  +0.0 – 0.3   (weight × (1 − |song − target| / 100))
    decade match      +0.5         (exact match only)
    mood tag match    +0.8         (exact match only)
    """
    w = weights or DEFAULT_WEIGHTS
    score = 0.0
    reasons: List[str] = []

    # Core features
    if song["genre"] == user_prefs.get("genre", ""):
        pts = w["genre"]
        score += pts
        reasons.append(f"genre match: {song['genre']} (+{pts:.1f})")

    if song["mood"] == user_prefs.get("mood", ""):
        pts = w["mood"]
        score += pts
        reasons.append(f"mood match: {song['mood']} (+{pts:.1f})")

    target_energy = user_prefs.get("energy", 0.5)
    energy_sim = 1.0 - abs(song["energy"] - target_energy)
    pts = w["energy"] * energy_sim
    score += pts
    reasons.append(
        f"energy: song={song['energy']:.2f}, target={target_energy:.2f} → +{pts:.2f}"
    )

    if user_prefs.get("likes_acoustic", False) and song["acousticness"] > 0.6:
        pts = w["acoustic"]
        score += pts
        reasons.append(f"acoustic feel: {song['acousticness']:.2f} (+{pts:.1f})")

    # Challenge 1 — advanced feature scoring
    target_pop = user_prefs.get("target_popularity")
    if target_pop is not None:
        pop_sim = 1.0 - abs(song["popularity"] - target_pop) / 100.0
        pts = w.get("popularity", 0) * pop_sim
        score += pts
        reasons.append(
            f"popularity: song={song['popularity']}, target={target_pop} → +{pts:.2f}"
        )

    preferred_decade = user_prefs.get("preferred_decade", "")
    if preferred_decade and song["release_decade"] == preferred_decade:
        pts = w.get("decade", 0)
        score += pts
        reasons.append(f"decade match: {song['release_decade']} (+{pts:.1f})")

    target_tag = user_prefs.get("target_mood_tag", "")
    if target_tag and song["mood_tag"] == target_tag:
        pts = w.get("mood_tag", 0)
        score += pts
        reasons.append(f"mood tag match: {song['mood_tag']} (+{pts:.1f})")

    return score, reasons


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5,
                    weights: Optional[Dict[str, float]] = None,
                    diversity: bool = False) -> List[Tuple[Dict, float, str]]:
    """
    Score every song, sort descending, return top-k as (song, score, explanation).

    Parameters
    ----------
    weights   : custom weight dict to enable scoring-mode experiments
    diversity : if True, enforce max 2 per genre and 1 per artist in results
    """
    scored = []
    for song in songs:
        sc, reasons = score_song(user_prefs, song, weights)
        scored.append((song, sc, "; ".join(reasons)))

    scored.sort(key=lambda x: x[1], reverse=True)

    if diversity:
        return apply_diversity_filter(scored, k)
    return scored[:k]


def apply_diversity_filter(
    scored: List[Tuple[Dict, float, str]],
    k: int = 5,
    max_per_genre: int = 2,
    max_per_artist: int = 1,
) -> List[Tuple[Dict, float, str]]:
    """
    Challenge 3 — Diversity and Fairness Logic.

    Walk the sorted results and skip any song whose genre or artist has
    already filled its quota, so the final top-k contains variety.
    Songs are never re-scored; the order among accepted songs is preserved.
    """
    result: List[Tuple[Dict, float, str]] = []
    genre_counts: Dict[str, int] = {}
    artist_counts: Dict[str, int] = {}

    for item in scored:
        song = item[0]
        genre = song["genre"]
        artist = song["artist"]

        if genre_counts.get(genre, 0) >= max_per_genre:
            continue
        if artist_counts.get(artist, 0) >= max_per_artist:
            continue

        genre_counts[genre] = genre_counts.get(genre, 0) + 1
        artist_counts[artist] = artist_counts.get(artist, 0) + 1
        result.append(item)

        if len(result) == k:
            break

    return result
