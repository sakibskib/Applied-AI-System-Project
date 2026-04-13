"""
Command-line runner for the Music Recommender Simulation.

Sections
--------
1. Load catalog
2. Four diverse profiles — default weights, tabulate output
3. Scoring modes demo — one profile × 3 modes (Challenge 2)
4. Diversity filter demo — before vs. after (Challenge 3)
5. Weight-shift experiment
"""

from tabulate import tabulate
from src.recommender import (
    load_songs,
    recommend_songs,
    apply_diversity_filter,
    DEFAULT_WEIGHTS,
    SCORING_MODES,
)

# ---------------------------------------------------------------------------
# Challenge 4 — Visual Summary Table (tabulate)
# ---------------------------------------------------------------------------

def print_results_table(results: list, title: str = "") -> None:
    """Render top-K results as a formatted ASCII table via tabulate."""
    if title:
        print(f"\n  {title}")
    rows = []
    for rank, (song, score, explanation) in enumerate(results, start=1):
        # Condense reasons to two lines max for table readability
        bullets = explanation.split("; ")
        reason_text = "\n".join(f"• {b}" for b in bullets[:3])
        rows.append([
            f"#{rank}",
            song["title"],
            song["artist"],
            f"{song['genre']} / {song['mood']}",
            f"{score:.2f}",
            reason_text,
        ])
    headers = ["Rank", "Title", "Artist", "Genre / Mood", "Score", "Key Reasons"]
    print(tabulate(rows, headers=headers, tablefmt="rounded_outline"))


def _section(title: str, char: str = "=", width: int = 70) -> None:
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


# ---------------------------------------------------------------------------
# User profiles
# ---------------------------------------------------------------------------

PROFILES = [
    (
        "High-Energy Pop Fan",
        {
            "genre": "pop", "mood": "happy", "energy": 0.8,
            "likes_acoustic": False,
            "target_popularity": 80, "preferred_decade": "2020s",
            "target_mood_tag": "euphoric",
        },
    ),
    (
        "Chill Acoustic Lofi Listener",
        {
            "genre": "lofi", "mood": "chill", "energy": 0.35,
            "likes_acoustic": True,
            "target_popularity": 40, "preferred_decade": "2020s",
            "target_mood_tag": "peaceful",
        },
    ),
    (
        "Intense Rock Listener",
        {
            "genre": "rock", "mood": "intense", "energy": 0.92,
            "likes_acoustic": False,
            "target_popularity": 60, "preferred_decade": "2010s",
            "target_mood_tag": "aggressive",
        },
    ),
    (
        "Mellow Jazz & Acoustic Fan",
        {
            "genre": "jazz", "mood": "relaxed", "energy": 0.37,
            "likes_acoustic": True,
            "target_popularity": 40, "preferred_decade": "2010s",
            "target_mood_tag": "cozy",
        },
    ),
]


def main() -> None:
    songs = load_songs("data/songs.csv")
    print(f"\nLoaded {len(songs)} songs from data/songs.csv")

    # ------------------------------------------------------------------
    # Section 1 — All profiles with default weights (tabulate output)
    # ------------------------------------------------------------------
    _section("SECTION 1 — Four Diverse Profiles (default weights)")

    for name, prefs in PROFILES:
        _section(f"Profile: {name}", char="-", width=70)
        print(f"  Prefs: {prefs}")
        results = recommend_songs(prefs, songs, k=5)
        print_results_table(results)

    # ------------------------------------------------------------------
    # Section 2 — Scoring modes demo (Challenge 2)
    # ------------------------------------------------------------------
    _section("SECTION 2 — Scoring Modes Demo  [Challenge 2]")
    demo_name, demo_prefs = PROFILES[0]          # High-Energy Pop Fan
    print(f"  Profile: {demo_name}\n")

    for mode_name, mode_weights in SCORING_MODES.items():
        results = recommend_songs(demo_prefs, songs, k=5, weights=mode_weights)
        print_results_table(results, title=f"Mode: {mode_name.upper()}")

    # ------------------------------------------------------------------
    # Section 3 — Diversity filter demo (Challenge 3)
    # ------------------------------------------------------------------
    _section("SECTION 3 — Diversity Filter Demo  [Challenge 3]")

    # The Chill Acoustic profile strongly favours lofi — a good stress test
    div_name, div_prefs = PROFILES[1]
    print(f"  Profile: {div_name}")
    print("  Rule: max 2 songs per genre, max 1 song per artist\n")

    # Full sorted list (unfiltered top-5 for reference)
    raw = recommend_songs(div_prefs, songs, k=10)
    top5_raw = raw[:5]

    # Diversity-filtered top-5
    top5_div = apply_diversity_filter(raw, k=5, max_per_genre=2, max_per_artist=1)

    print_results_table(top5_raw, title="Before diversity filter (top-5)")
    print_results_table(top5_div, title="After diversity filter (top-5)")

    # Explain what changed
    raw_titles = [s["title"] for s, _, _ in top5_raw]
    div_titles = [s["title"] for s, _, _ in top5_div]
    new_in = [t for t in div_titles if t not in raw_titles]
    removed = [t for t in raw_titles if t not in div_titles]
    if new_in or removed:
        print("\n  Changes:")
        for t in removed:
            print(f"    - '{t}' removed (genre/artist quota exceeded)")
        for t in new_in:
            print(f"    + '{t}' promoted (diversity slot)")

    # ------------------------------------------------------------------
    # Section 4 — Weight-shift experiment
    # ------------------------------------------------------------------
    _section("SECTION 4 — Weight-Shift Experiment")
    exp_name, exp_prefs = PROFILES[0]
    print(f"  Profile: {exp_name}")
    print("  Change : genre weight 2.0 → 1.0  |  energy weight 1.0 → 2.0\n")

    experiment_weights = {**DEFAULT_WEIGHTS, "genre": 1.0, "energy": 2.0}

    default_results = recommend_songs(exp_prefs, songs, k=5, weights=DEFAULT_WEIGHTS)
    exp_results     = recommend_songs(exp_prefs, songs, k=5, weights=experiment_weights)

    print_results_table(default_results, title="[Default weights]")
    print_results_table(exp_results,     title="[Experimental: energy × 2, genre ÷ 2]")

    # Rank-change summary
    default_titles = [s["title"] for s, _, _ in default_results]
    exp_titles     = [s["title"] for s, _, _ in exp_results]
    all_titles     = list(dict.fromkeys(default_titles + exp_titles))
    print("\n  Rank changes:")
    moved = False
    for title in all_titles:
        old_r = default_titles.index(title) + 1 if title in default_titles else None
        new_r = exp_titles.index(title) + 1     if title in exp_titles     else None
        if old_r is None:
            print(f"    +  '{title}' entered top-5"); moved = True
        elif new_r is None:
            print(f"    -  '{title}' dropped out");   moved = True
        elif old_r != new_r:
            arrow = "↑" if new_r < old_r else "↓"
            print(f"    {arrow}  '{title}': #{old_r} → #{new_r}"); moved = True
    if not moved:
        print("    (no rank changes)")
    print()


if __name__ == "__main__":
    main()
