# Music Recommender Simulation

## Project Summary

This project builds a small content-based music recommender system.
It represents songs and a user taste profile as structured data, applies a weighted scoring rule to rank songs by fit, and returns the top-K recommendations with plain-language explanations.

The goal is to mirror—at a classroom scale—the kind of feature-matching logic that powers real recommendation engines on platforms like Spotify and YouTube.

---

## How The System Works

### How Real Recommenders Work

Real-world music platforms use two main approaches:

**Collaborative Filtering** asks *"What did similar users do?"*
It looks at listening history, skips, likes, saves, and playlist adds across millions of users. If users A and B both love the same 50 songs, and A just discovered song 51, the system recommends it to B. Key data: play counts, skip events, playlist membership, explicit likes/dislikes, listening session length.

**Content-Based Filtering** asks *"What does this song actually sound like?"*
It analyzes audio attributes of each track — tempo, energy, mood, key, danceability, acousticness — and matches them to a user's known taste profile. Key data: tempo_bpm, energy (0–1), valence (0–1), danceability, acousticness, genre tags, mood labels.

**This simulator uses content-based filtering** because we have song attributes but no multi-user behavior data.

### Features Used

Each `Song` object stores:

| Feature | Type | Description |
|---|---|---|
| `genre` | string | Musical genre (pop, lofi, rock, r&b, hip-hop, …) |
| `mood` | string | Emotional label (happy, chill, intense, melancholic, …) |
| `energy` | float 0–1 | Perceived intensity and activity level |
| `tempo_bpm` | float | Beats per minute |
| `valence` | float 0–1 | Musical positivity (high = bright, low = dark) |
| `danceability` | float 0–1 | How suitable for dancing |
| `acousticness` | float 0–1 | Confidence the track is acoustic |

Each `UserProfile` stores:

| Field | Type | Description |
|---|---|---|
| `favorite_genre` | string | Genre the user most wants to hear |
| `favorite_mood` | string | Desired emotional vibe |
| `target_energy` | float 0–1 | Preferred intensity level |
| `likes_acoustic` | bool | Whether the user prefers acoustic tracks |

### Algorithm Recipe (Scoring Rule — one song)

```
score = 0

if song.genre == user.favorite_genre              →  +2.0   (genre — strongest signal)
if song.mood  == user.favorite_mood               →  +1.0   (mood label)
energy_similarity = 1 - |song.energy - target|
score += energy_similarity                        →  +0.0–1.0
if user.likes_acoustic and acousticness > 0.6     →  +0.5   (acoustic bonus)
popularity_sim = 1 - |song.popularity - target| / 100
score += 0.3 × popularity_sim                     →  +0.0–0.3
if song.release_decade == user.preferred_decade   →  +0.5   (era match)
if song.mood_tag == user.target_mood_tag          →  +0.8   (detailed mood tag)
```

**Ranking Rule:** Score every song in the catalog using the recipe above, sort descending, return top K.

**Scoring modes (Challenge 2):** `default` · `genre-first` · `mood-first` · `energy-focused` — each mode is a preset weight dictionary that emphasizes one dimension.

### Data Flow

```mermaid
flowchart TD
    A["User Profile\nfavorite_genre, favorite_mood,\ntarget_energy, likes_acoustic"]
    B["Load songs.csv\n20 songs across 10+ genres"]
    C{"For each song in catalog"}
    D["Score Song\n+2.0 genre match\n+1.0 mood match\n+0–1.0 energy similarity\n+0.5 acoustic bonus"]
    E["Attach (song, score, explanation)"]
    F["Sort all songs by score ↓"]
    G["Return Top K Recommendations\nwith plain-language reasons"]

    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
```

### Potential Biases

- Genre is worth twice as much as mood — songs with a perfect mood match but wrong genre consistently rank lower.
- Energy similarity rewards closeness symmetrically; a listener wanting very high energy (0.9) cannot express "only go higher, not lower."
- The acoustic bonus fires above a hard 0.6 threshold, creating a cliff for songs at 0.59.
- No diversity forcing: the top-K results may all cluster around one genre when it dominates the catalog.

---

## Getting Started

### Setup

1. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Mac or Linux
   .venv\Scripts\activate         # Windows
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   python -m src.main
   ```

### Running Tests

```bash
pytest
```

---

## Optional Extensions

### Challenge 1 — Advanced Song Features
Three new columns added to `data/songs.csv`: `popularity` (0–100), `release_decade` (e.g., "2020s"), `mood_tag` (detailed label: euphoric, nostalgic, aggressive, cozy, …). Each has its own scoring rule and weight in `DEFAULT_WEIGHTS`.

### Challenge 2 — Multiple Scoring Modes
Four named modes in `SCORING_MODES` (see [src/recommender.py](src/recommender.py)). Pass any mode's weight dict to `recommend_songs(..., weights=SCORING_MODES["mood-first"])`. `main.py` Section 2 shows the same profile through all four modes side by side.

### Challenge 3 — Diversity and Fairness Logic
`apply_diversity_filter(scored, k, max_per_genre=2, max_per_artist=1)` walks the sorted list and skips songs when their genre or artist quota is full. `main.py` Section 3 shows the Chill Acoustic Lofi profile before/after — Focus Flow (LoRoom's third lofi entry) is removed and Coffee Shop Stories (jazz) is promoted.

### Challenge 4 — Visual Summary Table
All terminal output uses `tabulate` with `tablefmt="rounded_outline"`, showing Rank · Title · Artist · Genre/Mood · Score · Key Reasons in aligned columns.

---

## Terminal Output — All Profiles

### Profile 1: High-Energy Pop Fan

```
╭────────┬────────────────┬────────────────┬────────────────────────┬─────────┬──────────────────────────────────────────╮
│ Rank   │ Title          │ Artist         │ Genre / Mood           │   Score │ Key Reasons                              │
├────────┼────────────────┼────────────────┼────────────────────────┼─────────┼──────────────────────────────────────────┤
│ #1     │ Sunrise City   │ Neon Echo      │ pop / happy            │    5.57 │ • genre match: pop (+2.0)                │
│        │                │                │                        │         │ • mood match: happy (+1.0)               │
│        │                │                │                        │         │ • energy: song=0.82, target=0.80 → +0.98 │
│ #2     │ Gym Hero       │ Max Pulse      │ pop / intense          │    3.66 │ • genre match: pop (+2.0)                │
│        │                │                │                        │         │ • energy: song=0.93, target=0.80 → +0.87 │
│        │                │                │                        │         │ • popularity: song=85, target=80 → +0.28 │
│ #3     │ Rooftop Lights │ Indigo Parade  │ indie pop / happy      │    3.53 │ • mood match: happy (+1.0)               │
│        │                │                │                        │         │ • energy: song=0.76, target=0.80 → +0.96 │
│        │                │                │                        │         │ • popularity: song=71, target=80 → +0.27 │
│ #4     │ Bounce Theory  │ Ctrl+Z         │ electronic / energetic │    2.54 │ • energy: song=0.85, target=0.80 → +0.95 │
│        │                │                │                        │         │ • popularity: song=77, target=80 → +0.29 │
│        │                │                │                        │         │ • decade match: 2020s (+0.5)             │
│ #5     │ Broke Free     │ Crescent Sound │ hip-hop / uplifting    │    1.79 │ • energy: song=0.79, target=0.80 → +0.99 │
│        │                │                │                        │         │ • popularity: song=81, target=80 → +0.30 │
│        │                │                │                        │         │ • decade match: 2020s (+0.5)             │
╰────────┴────────────────┴────────────────┴────────────────────────┴─────────┴──────────────────────────────────────────╯
```

### Profile 2: Chill Acoustic Lofi Listener

```
╭────────┬────────────────────┬────────────────┬───────────────────────┬─────────┬──────────────────────────────────────────╮
│ Rank   │ Title              │ Artist         │ Genre / Mood          │   Score │ Key Reasons                              │
├────────┼────────────────────┼────────────────┼───────────────────────┼─────────┼──────────────────────────────────────────┤
│ #1     │ Library Rain       │ Paper Lanterns │ lofi / chill          │    6.09 │ • genre match: lofi (+2.0)               │
│        │                    │                │                       │         │ • mood match: chill (+1.0)               │
│        │                    │                │                       │         │ • energy: song=0.35, target=0.35 → +1.00 │
│ #2     │ Midnight Coding    │ LoRoom         │ lofi / chill          │    5.21 │ • genre match: lofi (+2.0)               │
│        │                    │                │                       │         │ • mood match: chill (+1.0)               │
│        │                    │                │                       │         │ • energy: song=0.42, target=0.35 → +0.93 │
│ #3     │ Focus Flow         │ LoRoom         │ lofi / focused        │    4.21 │ • genre match: lofi (+2.0)               │
│        │                    │                │                       │         │ • energy: song=0.40, target=0.35 → +0.95 │
│        │                    │                │                       │         │ • acoustic feel: 0.78 (+0.5)             │
│ #4     │ Spacewalk Thoughts │ Orbit Bloom    │ ambient / chill       │    2.70 │ • mood match: chill (+1.0)               │
│        │                    │                │                       │         │ • energy: song=0.28, target=0.35 → +0.93 │
│        │                    │                │                       │         │ • acoustic feel: 0.92 (+0.5)             │
│ #5     │ Still Water        │ Hana Blue      │ ambient / melancholic │    2.09 │ • energy: song=0.18, target=0.35 → +0.83 │
│        │                    │                │                       │         │ • acoustic feel: 0.95 (+0.5)             │
╰────────┴────────────────────┴────────────────┴───────────────────────┴─────────┴──────────────────────────────────────────╯
```

### Profile 3: Intense Rock Listener

```
╭────────┬──────────────────┬─────────────────┬────────────────────────┬─────────┬──────────────────────────────────────────╮
│ Rank   │ Title            │ Artist          │ Genre / Mood           │   Score │ Key Reasons                              │
├────────┼──────────────────┼─────────────────┼────────────────────────┼─────────┼──────────────────────────────────────────┤
│ #1     │ Storm Runner     │ Voltline        │ rock / intense         │    5.48 │ • genre match: rock (+2.0)               │
│        │                  │                 │                        │         │ • mood match: intense (+1.0)             │
│        │                  │                 │                        │         │ • energy: song=0.91, target=0.92 → +0.99 │
│ #2     │ Shatter Glass    │ Iron Shelf      │ metal / intense        │    3.43 │ • mood match: intense (+1.0)             │
│        │                  │                 │                        │         │ • energy: song=0.96, target=0.92 → +0.96 │
│        │                  │                 │                        │         │ • mood tag match: aggressive (+0.8)      │
│ #3     │ Gym Hero         │ Max Pulse       │ pop / intense          │    2.65 │ • mood match: intense (+1.0)             │
│        │                  │                 │                        │         │ • energy: song=0.93, target=0.92 → +0.99 │
│        │                  │                 │                        │         │ • popularity: song=85, target=60 → +0.22 │
│ #4     │ Bass District    │ Ctrl+Z          │ electronic / energetic │    1.21 │ • energy: song=0.88, target=0.92 → +0.96 │
│ #5     │ Bounce Theory    │ Ctrl+Z          │ electronic / energetic │    1.19 │ • energy: song=0.85, target=0.92 → +0.93 │
╰────────┴──────────────────┴─────────────────┴────────────────────────┴─────────┴──────────────────────────────────────────╯
```

### Profile 4: Mellow Jazz & Acoustic Fan

```
╭────────┬─────────────────────┬────────────────┬──────────────────────┬─────────┬──────────────────────────────────────────╮
│ Rank   │ Title               │ Artist         │ Genre / Mood         │   Score │ Key Reasons                              │
├────────┼─────────────────────┼────────────────┼──────────────────────┼─────────┼──────────────────────────────────────────┤
│ #1     │ Coffee Shop Stories │ Slow Stereo    │ jazz / relaxed       │    6.19 │ • genre match: jazz (+2.0)               │
│        │                     │                │                      │         │ • mood match: relaxed (+1.0)             │
│        │                     │                │                      │         │ • energy: song=0.37, target=0.37 → +1.00 │
│ #2     │ Open Road Hymn      │ Sunstone       │ country / relaxed    │    3.17 │ • mood match: relaxed (+1.0)             │
│        │                     │                │                      │         │ • energy: song=0.44, target=0.37 → +0.93 │
│        │                     │                │                      │         │ • acoustic feel: 0.88 (+0.5)             │
│ #3     │ Library Rain        │ Paper Lanterns │ lofi / chill         │    1.78 │ • energy: song=0.35, target=0.37 → +0.98 │
│        │                     │                │                      │         │ • acoustic feel: 0.86 (+0.5)             │
│ #4     │ Focus Flow          │ LoRoom         │ lofi / focused       │    1.77 │ • energy: song=0.40, target=0.37 → +0.97 │
│        │                     │                │                      │         │ • acoustic feel: 0.78 (+0.5)             │
│ #5     │ Midnight Coding     │ LoRoom         │ lofi / chill         │    1.75 │ • energy: song=0.42, target=0.37 → +0.95 │
│        │                     │                │                      │         │ • acoustic feel: 0.71 (+0.5)             │
╰────────┴─────────────────────┴────────────────┴──────────────────────┴─────────┴──────────────────────────────────────────╯
```

---

## Experiments You Tried

### Experiment: Weight Shift — Energy × 2, Genre ÷ 2

Profile tested: High-Energy Pop Fan (genre=pop, mood=happy, energy=0.8, target_popularity=80)

| Rank | Default weights | Experimental weights |
|------|----------------|---------------------|
| #1 | Sunrise City (5.57) | Sunrise City (5.55) |
| #2 | **Gym Hero** (3.66) | **Rooftop Lights** (4.49) |
| #3 | **Rooftop Lights** (3.53) | **Gym Hero** (4.44) |
| #4 | Bounce Theory (2.54) | Bounce Theory (3.19) |
| #5 | Broke Free (1.79) | Broke Free (2.49) |

Gym Hero (pop/intense) dropped from #2 to #3 and Rooftop Lights (indie pop/happy) rose to #2 — because Rooftop's energy (0.76) is closer to the target (0.80) than Gym Hero's (0.93), and under doubled energy weight that proximity gap matters more than the genre match bonus.

---

## Limitations and Risks

- Only works on a 20-song catalog — far too small for meaningful diversity
- No collaborative signal: two users with different histories but identical profiles get identical recommendations
- Mood and genre labels are subjective and hand-assigned
- Genre dominance (weight 2.0) can push genre-match songs above better mood/energy fits
- No diversity forcing: one genre can fill all 5 spots if it has enough songs in the catalog

---

## Reflection

See the full [Model Card](model_card.md) for limitations, evaluation, and personal reflection.

Building this showed that a recommendation system is really a set of encoded value judgments. Every weight choice — genre is 2× more important than mood — shapes every result the system ever produces, and most users never see those choices being made on their behalf.
