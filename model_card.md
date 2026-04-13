# Model Card: VibeFinder 1.0

---

## 1. Model Name

**VibeFinder 1.0** — a content-based music recommender that scores songs against a listener's taste profile using weighted feature matching.

---

## 2. Goal / Task

VibeFinder tries to predict which songs from a small personal catalog a listener will enjoy most, given their stated preferences. It does not learn from listening history — it compares song attributes directly to what the user says they like.

The system answers the question: *"If I know your favorite genre, mood, energy level, and a few other preferences, which of these 20 songs should I show you first?"*

This is a classroom simulation only. It is not designed for deployment with real users at scale.

---

## 3. Data Used

**Catalog size:** 20 songs across 10+ genres: pop, lofi, rock, r&b, hip-hop, electronic, classical, country, metal, synthwave, ambient, jazz, and indie pop.

**Features per song:**

| Feature | Type | Notes |
|---|---|---|
| genre | string | Broad category label |
| mood | string | Coarse emotional label (happy, chill, intense, …) |
| energy | float 0–1 | Perceived intensity |
| tempo_bpm | float | Beats per minute |
| valence | float 0–1 | Musical positivity |
| danceability | float 0–1 | Suitability for dancing |
| acousticness | float 0–1 | How acoustic the track sounds |
| popularity | int 0–100 | Estimated listener count (simulated) |
| release_decade | string | Era of release (2010s, 2020s) |
| mood_tag | string | Detailed mood (euphoric, nostalgic, aggressive, cozy, …) |

**Limits:**
- 20 songs is too small for meaningful diversity. Some genres have only one representative (rock, jazz, classical).
- All labels (genre, mood, mood_tag) were assigned manually — they reflect one person's interpretation.
- The catalog skews toward English-language Western pop/electronic music. No Latin, K-pop, Afrobeats, or classical non-Western genres are represented.
- `release_decade` only covers two decades (2010s and 2020s), so era diversity is minimal.

---

## 4. Algorithm Summary

The recommender is a **weighted feature scorer**. Think of it as a point system where every song earns or loses points based on how closely it matches what the user says they want.

**Scoring rules (default):**
- **+2.0** if the song's genre matches the user's favorite genre — the strongest signal
- **+1.0** if the song's mood label matches the user's preferred mood
- **+0.0 to +1.0** for energy proximity — a song gets full credit if its energy exactly matches the user's target, and loses points proportionally as the difference grows
- **+0.5** acoustic bonus — only given if the user likes acoustic music AND the song scores above 0.6 on acousticness
- **+0.0 to +0.3** for popularity proximity — rewards songs close to the user's target popularity range
- **+0.5** if the song's release decade matches the user's preferred era
- **+0.8** if the song's detailed mood tag matches exactly

Once every song has a total score, the system sorts them from highest to lowest and returns the top 5. Each recommendation comes with a plain-English explanation listing exactly which rules fired and how many points they contributed.

**Scoring modes (Challenge 2):**
The system supports four named modes by changing how much each feature is worth:
- `default` — balanced weights as above
- `genre-first` — genre weight raised to 4.0; energy and mood_tag reduced
- `mood-first` — mood and mood_tag heavily weighted; genre reduced
- `energy-focused` — energy weight raised to 3.0; genre and mood reduced

---

## 5. Observed Behavior / Biases

**Genre dominance creates a filter bubble.**
With genre worth 2.0 points (the highest single weight), any song matching the user's genre almost always outranks non-genre matches — even when the non-genre song is a better energy and mood fit. In testing, Gym Hero (pop/intense) consistently ranked #2 for a pop/happy profile despite having the wrong mood, simply because its genre matched.

**Small catalog causes representation gaps.**
Rock has only one song (Storm Runner). Any rock listener gets a correct #1, but #2–#5 are off-genre because there is nothing else to offer. This "monoculture at the bottom" problem would not exist in a real 30-million-song catalog.

**Popularity scoring can promote mainstream songs over niche ones.**
When `target_popularity` is set to 80, songs with popularity scores in the 70s–90s get a near-maximum bonus, nudging the list toward well-known tracks even when the listener might prefer deep cuts. This encodes a mild mainstream bias by default.

**Acoustic bonus uses a hard threshold.**
A song with `acousticness = 0.59` gets zero acoustic bonus; one at `0.60` gets the full +0.5. This cliff makes the system sensitive to a single decimal place in a manually assigned attribute.

**Mood-tag matching rewards exact strings.**
"Euphoric" and "pumped" are both high-energy positive feelings, but the system treats them as completely different. A user who wants "euphoric" gets zero credit for a "pumped" song, even though the two are closely related.

---

## 6. Evaluation Process

**Four user profiles were tested** (default weights):

| Profile | Top Song | Score | Observation |
|---|---|---|---|
| High-Energy Pop Fan | Sunrise City | 5.57 | Genre + mood + near-perfect energy + popularity match |
| Chill Acoustic Lofi | Library Rain | 6.09 | All 4 base features + acoustic bonus + decade + mood_tag |
| Intense Rock | Storm Runner | 5.48 | Only rock song; #2–#3 are off-genre (mood match compensates) |
| Mellow Jazz & Acoustic | Coffee Shop Stories | 6.19 | Perfect match on all features including mood_tag "cozy" |

**Diversity filter test (Chill Acoustic Lofi profile):**
Without filtering, Focus Flow (LoRoom) held the #3 spot but LoRoom already appeared at #2 (Midnight Coding). The diversity filter (max 1 per artist, max 2 per genre) ejected Focus Flow and promoted Coffee Shop Stories into #5 — a jazz song, which is stylistically related but genuinely different.

**Scoring modes experiment (High-Energy Pop Fan):**

| Mode | #1 | #2 | Key change |
|---|---|---|---|
| default | Sunrise City | Gym Hero | Genre advantage dominates |
| genre-first | Sunrise City | Gym Hero | Same order, higher margins |
| mood-first | Sunrise City | Rooftop Lights | Mood tag "euphoric" match lifts indie pop track |
| energy-focused | Sunrise City | Rooftop Lights | Closer energy beats genre mismatch |

**Weight-shift experiment:**
Doubling energy (1.0 → 2.0) and halving genre (2.0 → 1.0) caused Rooftop Lights to rise from #3 to #2 and Gym Hero to fall from #2 to #3. This shows the system is genuinely sensitive to weight choices, not just returning the same list regardless of input.

**What surprised me most:**
The Jazz and Lofi "perfect match" profiles both scored above 6.0 — higher than the pop profile — despite pop being the genre with the most songs in the catalog. The acoustic bonus (+0.5) and mood_tag match (+0.8) are small individually but together add more than a full genre-match point, which I did not anticipate when designing the weights.

---

## 7. Intended Use and Non-Intended Use

**Intended use:**
- Classroom exploration of content-based filtering concepts
- Demonstrating how feature weights translate directly into recommendation order
- A starting point for experimenting with diversity, fairness, and scoring logic

**Non-intended use:**
- Real music discovery for actual listeners — the catalog is far too small and the labels are subjective
- Evaluating or comparing real artists or songs — no real listening data was used
- Any deployment in a production product — the system has no privacy protections, no personalization over time, and no safety review

---

## 8. Ideas for Improvement

1. **Score valence as a feature.** Valence (musical positivity, 0–1) is already in the dataset but never scored. Adding a valence proximity term — similar to energy — would let the system distinguish "happy and calm" from "happy and intense," which the current mood label alone cannot do.

2. **Replace hard thresholds with soft curves.** The acoustic bonus uses a binary cutoff at 0.6. A sigmoid or smooth ramp function would eliminate the cliff effect and reward songs that are "mostly acoustic" rather than forcing a binary classification.

3. **Add collaborative signals from simulated users.** Assign each song a set of fictional "listener profiles" who liked it. Then weight songs higher if other listeners with similar preferences also liked them. This would layer a lightweight collaborative filter on top of the existing content-based scores.

4. **Support energy as a range, not a point.** Allow users to specify `min_energy` and `max_energy` instead of a single target. Songs outside the range would score zero on energy regardless of proximity. This better reflects how real listeners think ("I want something between medium and very high energy, not quiet").

5. **Expand and diversify the catalog.** Add songs from at least 5 more cultural genres (e.g., cumbia, K-pop, Afrobeats, bossa nova, bhangra) so the system can serve a broader range of user tastes without defaulting to Western pop for every profile.

---

## 9. Personal Reflection

**Biggest learning moment:** I expected the scoring math to feel mechanical, but the moment the system started producing results that "felt" musically right — the jazz profile returning Coffee Shop Stories, the rock profile finding Storm Runner immediately — it became clear that even simple arithmetic over well-chosen features can produce surprisingly sensible behavior. The magic is not in the algorithm; it is in which features you decide to measure and what you decide they are worth.

**Using AI tools in this project:** AI tools were useful for generating boilerplate (the initial song catalog, the dataclass structure) and for exploring edge cases I might not have tried on my own ("what if the user wants 2010s music?"). But I had to check every piece of generated code carefully. The most important bug — `score_song()` receiving `favorite_genre` instead of `genre` because the OOP and functional APIs used different key names — was not something an AI tool flagged. I found it only by reading the failing test output and tracing through the logic manually.

**What surprised me about simple algorithms:** The weight-shift experiment showed that changing one number (genre weight from 2.0 to 1.0) could swap two songs' positions. That swap represents a real human-audible difference in what gets recommended. Real platforms run thousands of these weight experiments continuously across millions of users — every A/B test is quietly deciding whose music gets heard. The arithmetic is simple; the power it has over what people discover is not.

**What I would try next:** I would add a feedback loop: after each recommendation session, the user rates songs as liked or skipped, and the weights update slightly based on that feedback. This would turn VibeFinder from a static preference-matcher into a simple learning system — and would immediately surface how fragile the initial weights are once real human taste gets involved.
