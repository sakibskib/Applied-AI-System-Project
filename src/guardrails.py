"""
Input and output guardrails for VibeFinder AI.

Validates user queries before processing and verifies recommendations
after generation. Also provides confidence scoring.
"""

import re
from typing import List, Dict, Tuple

_MUSIC_KEYWORDS = {
    "song", "music", "playlist", "genre", "artist", "listen", "mood", "feel",
    "energy", "beat", "track", "album", "vibe", "chill", "upbeat", "dance",
    "jazz", "rock", "pop", "lofi", "electronic", "hip-hop", "r&b", "country",
    "classical", "ambient", "synthwave", "metal", "indie", "relax", "focus",
    "workout", "study", "happy", "sad", "calm", "intense", "acoustic",
    "recommend", "suggest", "play", "like", "enjoy", "prefer", "favorite",
    "sound", "tune", "vibe", "peaceful", "cozy", "nostalgic", "uplifting",
    "something", "want", "need", "looking", "searching", "find",
}

_INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|above|prior|system)\s+(instructions|prompt|context)",
    r"(jailbreak|bypass|override)\s+(the\s+)?(system|instructions|rules|guardrails)",
    r"(you\s+are|act\s+as|pretend|roleplay).{0,30}(not\s+|different|another\s+)",
    r"forget\s+(everything|all\s+|your\s+instructions)",
    r"disregard\s+(all|previous|your)\s+",
    r"new\s+instruction[s]?\s*:",
]


def validate_input(query: str) -> Tuple[bool, str]:
    """
    Validate a user query before sending to the agent.

    Returns (is_valid, message) where message describes the rejection reason
    or a non-blocking warning. Empty string means clean pass.
    """
    if not query or not query.strip():
        return False, "Query is empty. Please describe what kind of music you want."

    stripped = query.strip()

    if len(stripped) < 5:
        return False, "Query is too short. Please be more descriptive about your music taste."

    if len(stripped) > 500:
        return False, "Query is too long (max 500 characters). Please keep your request brief."

    query_lower = stripped.lower()

    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, query_lower):
            return False, "Query contains disallowed patterns. Please ask about music recommendations."

    words = set(query_lower.split())
    if not (words & _MUSIC_KEYWORDS) and len(stripped.split()) > 4:
        return True, "warning: query may not be music-related — results may be generic"

    return True, ""


def validate_output(recommendations: List[Dict], catalog: List[Dict]) -> Tuple[bool, str]:
    """
    Verify that all recommended songs exist in the catalog.

    Returns (is_valid, message).
    """
    if not recommendations:
        return False, "No recommendations were generated."

    catalog_titles = {s["title"].lower() for s in catalog}
    unknown = [r["title"] for r in recommendations if r["title"].lower() not in catalog_titles]

    if unknown:
        return False, f"Recommendations include songs not in catalog: {', '.join(unknown)}"

    return True, f"All {len(recommendations)} recommendations verified against catalog."


def compute_confidence(scored_recs: List[Tuple[Dict, float]], max_score: float = 6.1) -> float:
    """
    Compute a normalized confidence score [0.0, 1.0] from the top recommendation score.

    max_score is the theoretical maximum from the scoring rubric
    (genre 2.0 + mood 1.0 + energy 1.0 + acoustic 0.5 + popularity 0.3 +
     decade 0.5 + mood_tag 0.8 = 6.1).
    """
    if not scored_recs:
        return 0.0
    top_score = scored_recs[0][1]
    return round(min(top_score / max_score, 1.0), 3)
