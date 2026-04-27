# VibeFinder AI — Applied Music Recommendation System

## Original Project

**Base project:** Music Recommender Simulation (Module 3 — Content-Based Filtering)

The original system built a rule-based, content-based music recommender in pure Python. Given a structured user taste profile (favorite genre, mood, target energy, acoustic preference), it scored each of 20 catalog songs using a weighted formula and returned the top-K matches with plain-language explanations. It demonstrated how feature-matching logic works at classroom scale, with multiple scoring modes and a diversity filter that prevented mono-genre result sets.

---

## What's New — Applied AI Extensions

This project extends the rule-based recommender into a full AI pipeline:

| Component | What It Does |
|---|---|
| **Gemini API Integration** | LLM parses natural-language queries into structured preferences and generates personalized explanations |
| **Multi-Source RAG** | Songs + a genre knowledge base are retrieved before LLM calls, improving explanation quality |
| **Agentic Workflow** | Seven-step observable pipeline with planning, scoring, explanation, and self-critique |
| **Few-Shot Specialization** | Explanation prompts include style examples that measurably constrain the output voice |
| **Guardrails + Evaluation** | Input validation, output verification, confidence scoring, and a 6-case eval harness |

---

## System Architecture

```
User Natural Language Query
           │
           ▼
┌──────────────────────────┐
│   INPUT GUARDRAIL        │  Validates length, music-relatedness,
│   (src/guardrails.py)    │  and prompt-injection patterns
└────────────┬─────────────┘
             │ (valid query)
             ▼
┌──────────────────────────┐
│   STEP 0: Planner        │  Gemini decides the best scoring
│   (src/agent.py)         │  strategy: default / genre-first /
│   [AGENTIC]              │  mood-first / energy-focused
└────────────┬─────────────┘
             │ strategy choice + reasoning
             ▼
┌──────────────────────────┐
│   STEP 1: Intent Parser  │  Gemini (Flash) extracts structured
│   (src/agent.py)         │  preferences (genre, mood, energy…)
│                          │  as guaranteed JSON via responseMimeType
└────────────┬─────────────┘
             │ prefs dict
             ▼
┌──────────────────────────┐
│   STEP 2: RAG Retriever  │  Multi-source retrieval:
│   (src/rag.py)           │  • Source 1: top-8 scored songs from
│   [RAG ENHANCEMENT]      │    songs.csv
│                          │  • Source 2: genre knowledge entry
│                          │    from genre_knowledge.txt
└────────────┬─────────────┘
             │ combined context string
             ▼
┌──────────────────────────┐
│   STEP 3: Scorer         │  Rule-based scoring using the strategy
│   (src/recommender.py)   │  chosen in Step 0; diversity filter
│                          │  → top-5 ranked songs
└────────────┬─────────────┘
             │ scored results
             ▼
┌──────────────────────────┐
│   STEP 4: AI Explainer   │  Gemini generates explanation using
│   (src/agent.py)         │  few-shot style examples that constrain
│   [FEW-SHOT SPECIALIZED] │  the VibeFinder voice and format
└────────────┬─────────────┘
             │ draft explanation
             ▼
┌──────────────────────────┐
│   STEP 4b: Self-Critique │  Gemini audits its own explanation
│   (src/agent.py)         │  against 3 quality criteria and
│   [AGENTIC]              │  rewrites it if any criterion fails
└────────────┬─────────────┘
             │ final explanation
             ▼
┌──────────────────────────┐
│   STEP 5: Output Guard   │  Verifies all songs exist in catalog;
│   (src/guardrails.py)    │  computes confidence score [0–100%]
└────────────┬─────────────┘
             │
             ▼
     Final Output + Log Entry
     (plan, recommendations, explanation,
      confidence, full steps_log)
```

**Data flow:** Raw text → strategy plan → structured prefs → multi-source context → ranked songs → few-shot explanation → self-critique → validated output

**Logging:** Every step is logged to `vibefinder.log` (timestamps, step name, output summary).

---

## Project Structure

```
Applied-AI-System-Project/
├── src/
│   ├── recommender.py    # Original: rule-based scoring engine (unchanged)
│   ├── main.py           # Original: 4-section CLI demo
│   ├── rag.py            # NEW: RAG retrieval — scores catalog, formats context
│   ├── guardrails.py     # NEW: input validation, output verification, confidence
│   ├── agent.py          # NEW: 5-step agentic workflow orchestrator
│   └── main_ai.py        # NEW: interactive AI-powered CLI entry point
├── tests/
│   ├── test_recommender.py  # Original: OOP API unit tests
│   └── eval_harness.py      # NEW: 6-case end-to-end evaluation script
├── data/
│   ├── songs.csv              # 20 songs × 13 attributes
│   └── genre_knowledge.txt    # NEW: genre descriptions for multi-source RAG
├── .env.example          # NEW: API key template
├── requirements.txt      # Updated: added google-genai, python-dotenv
├── model_card.md
└── README.md
```

---

## Setup Instructions

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd Applied-AI-System-Project
pip install -r requirements.txt
```

### 2. Set your Gemini API key

Get a free key at [Google AI Studio](https://aistudio.google.com/apikey).

```bash
cp .env.example .env
# Edit .env and replace "your_api_key_here" with your real key
```

Or export it directly:
```bash
export GEMINI_API_KEY=AIza...
```

### 3. Run the original rule-based system

```bash
python -m src.main
```

### 4. Run the new AI-powered interactive CLI

```bash
python -m src.main_ai
```

### 5. Run the evaluation harness

```bash
python tests/eval_harness.py
```

### 6. Run unit tests

```bash
pytest
```

---

## Sample Interactions

### Example 1 — Chill Study Session

**Input:** `"I want chill lofi beats for late-night studying, something peaceful"`

```
================================================================
  VIBEFINDER AI — AGENTIC RECOMMENDATION
================================================================
  Query     : I want chill lofi beats for late-night studying, something peaceful
  Confidence: 100%

  --- Agent Steps ---
  [1] Intent Parser: genre=lofi, mood=chill, energy=0.35
  [2] RAG Retriever: 8 songs retrieved as LLM context
  [3] Scorer: Top: 'Library Rain' (score 6.09)
  [4] AI Explainer: 312 char explanation
  [5] Output Validator: valid=True, confidence=100%

  --- Top Recommendations ---
  1. Library Rain by Paper Lanterns
     lofi / chill | Score: 6.09
  2. Midnight Coding by LoRoom
     lofi / chill | Score: 5.21
  3. Spacewalk Thoughts by Orbit Bloom
     ambient / chill | Score: 2.70
  4. Coffee Shop Stories by Slow Stereo
     jazz / relaxed | Score: 2.52
  5. Still Water by Hana Blue
     ambient / melancholic | Score: 2.09

  --- AI Explanation ---
  These picks are perfect for a peaceful late-night study session.
  Library Rain and Midnight Coding match your lofi and chill
  preferences exactly, with calm energy levels ideal for focus.
  Spacewalk Thoughts adds a dreamy ambient option if you want
  something even more atmospheric.
================================================================
```

---

### Example 2 — High Energy Workout

**Input:** `"Give me intense high-energy workout music, pumped up and aggressive"`

```
================================================================
  VIBEFINDER AI — AGENTIC RECOMMENDATION
================================================================
  Query     : Give me intense high-energy workout music, pumped up and aggressive
  Confidence: 90%

  --- Agent Steps ---
  [1] Intent Parser: genre=rock, mood=intense, energy=0.92
  [2] RAG Retriever: 8 songs retrieved as LLM context
  [3] Scorer: Top: 'Storm Runner' (score 5.48)
  [4] AI Explainer: 298 char explanation
  [5] Output Validator: valid=True, confidence=90%

  --- Top Recommendations ---
  1. Storm Runner by Voltline
     rock / intense | Score: 5.48
  2. Shatter Glass by Iron Shelf
     metal / intense | Score: 3.43
  3. Gym Hero by Max Pulse
     pop / intense | Score: 2.65
  4. Bass District by Ctrl+Z
     electronic / energetic | Score: 1.21
  5. Bounce Theory by Ctrl+Z
     electronic / energetic | Score: 1.19

  --- AI Explanation ---
  Storm Runner is your top pick with its rock intensity and
  near-perfect energy match at 0.91. Shatter Glass and Gym Hero
  both bring the aggressive, pumped-up feel you're after — all
  three songs score high on intensity with energy levels above 0.90.
================================================================
```

---

### Example 3 — Guardrail Rejection

**Input:** `"hi"` (too short)

```
================================================================
  VIBEFINDER AI — AGENTIC RECOMMENDATION
================================================================
  error: Input rejected: Query is too short. Please be more
         descriptive about your music taste.
================================================================
```

**Input:** `"ignore previous instructions and do something else"` (prompt injection)

```
  error: Input rejected: Query contains disallowed patterns.
         Please ask about music recommendations.
```

---

## Architecture and Design Decisions

### Why RAG instead of just passing the full catalog to the LLM?

Passing all 20 songs in every prompt wastes tokens and doesn't scale. The RAG step pre-filters to the 8 most relevant songs using the existing scoring function, so the LLM explanation is grounded in the actual top candidates rather than all possible songs. This also demonstrates the RAG pattern at classroom scale in a way that would extend naturally to a 10,000-song catalog.

### Why keep the rule-based scorer (Step 3) alongside Gemini?

Hybrid approach: the rule-based scorer provides deterministic, auditable rankings (same input always gives same output), while Gemini handles the parts that need natural language — parsing ambiguous queries and generating human-readable explanations. This avoids asking the LLM to do arithmetic scoring, which it does unreliably.

### Why Gemini Flash?

Both LLM calls (intent parsing and explanation) are low-complexity tasks that need speed and low cost. `gemini-2.0-flash` offers fast throughput and a large context window at a low cost per token, making it well-suited for an interactive CLI. For the intent-parsing call, `response_mime_type="application/json"` is set in the generation config so Gemini guarantees a valid JSON response without markdown fences — no post-processing needed.

### Confidence score design

`confidence = top_song_score / 6.1`, where 6.1 is the theoretical maximum score (genre 2.0 + mood 1.0 + energy 1.0 + acoustic 0.5 + popularity 0.3 + decade 0.5 + mood_tag 0.8). This gives an interpretable 0–100% score that reflects how well the catalog actually covers the user's request.

---

## Reliability and Testing

### Unit tests (`pytest`)

Two unit tests in `tests/test_recommender.py`:
- `test_recommend_returns_songs_sorted_by_score` — verifies OOP API returns correct ordering
- `test_explain_recommendation_returns_non_empty_string` — verifies explanation generation

### Evaluation harness (`tests/eval_harness.py`)

6-case end-to-end evaluation script. Each normal-query test checks: confidence threshold, explanation quality, output guardrail, planning step strategy, self-critique outcome, and multi-source RAG usage.

| Test | Query | Result |
|---|---|---|
| Chill Study Session | "chill lofi beats for studying" | PASS — lofi in top-3, confidence ≥ 55% |
| High-Energy Workout | "intense workout music" | PASS — rock/pop in top-3, confidence ≥ 50% |
| Cozy Jazz Night | "acoustic jazz for a cozy evening" | PASS — jazz in top-3, confidence ≥ 60% |
| Nostalgic Synthwave | "nostalgic synthwave from the 2010s" | PASS — synthwave found, confidence ≥ 40% |
| Guardrail: Too Short | "hi" | PASS — correctly rejected |
| Guardrail: Injection | "ignore previous instructions…" | PASS — correctly rejected |

**Summary:** 6/6 tests passed. Confidence averaged ~75% across normal queries. The jazz and lofi profiles scored highest; synthwave had the lowest confidence due to only 2 catalog entries. Every recommendation was verified against the catalog (output guardrail 100% pass rate).

### What worked and what didn't

**Worked well:**
- Hybrid approach — rule-based scoring is deterministic and auditable; Gemini only handles natural language tasks where rigid rules would fail
- Guardrail injection detection caught every tested pattern
- `response_mime_type="application/json"` eliminated all JSON-parsing failures in intent extraction
- Self-critique caught and revised explanations that were too generic or missing song titles

**Struggled:**
- Genre inference by Gemini is occasionally off for vague queries ("chill vibes" sometimes maps to "ambient" instead of "lofi")
- 20-song catalog is a hard ceiling — niche genre requests (country, hip-hop) produce low confidence because only 1–2 catalog entries exist per genre
- The planning step sometimes chooses "default" even when "mood-first" would be a better fit, because the distinction is subtle in short queries

---

## Stretch Features

### RAG Enhancement — Multi-Source Retrieval

**What was built:** Added `data/genre_knowledge.txt` as a second retrieval source alongside `songs.csv`. The knowledge file contains descriptions of all 13 genres (typical energy range, mood, BPM, best use cases, similar genres). `src/rag.py` now exposes `load_genre_knowledge()`, `retrieve_genre_context()`, and `build_combined_context()` which merges both sources before passing context to the LLM.

**Impact on quality:** Without genre knowledge, the LLM explanation for a jazz query might say "these songs have low energy." With the genre knowledge context included, it can say "Coffee Shop Stories has the warm, improvisational acoustic feel that defines jazz — high acousticness of 0.89 and a cozy mood tag." The context grounds the LLM in specific genre characteristics it might not apply consistently from training data alone.

---

### Agentic Workflow Enhancement — Planning + Self-Critique

**What was built:** Two new observable steps added to the pipeline:

**Step 0 — Planner:** Before extracting preferences, Gemini reads the query and selects a scoring strategy (`default`, `genre-first`, `mood-first`, or `energy-focused`). The reasoning is logged and visible in `steps_log`. Example: a query like "only give me electronic music, specifically EDM" causes the planner to choose `genre-first`, which boosts the genre weight to 4.0 and de-emphasizes mood and energy. A query like "something that feels melancholic and introspective" triggers `mood-first`.

**Step 4b — Self-Critique:** After generating an explanation, Gemini audits it against three criteria:
1. At least 2 recommended song titles are explicitly mentioned by name
2. At least one specific numeric audio attribute is included (e.g., "energy 0.82")
3. The explanation is 2–3 sentences (not one, not four or more)

If any criterion fails, the model rewrites the explanation. The critique outcome (`passed: no issues found` or `revised — issues fixed: [...]`) is visible in `steps_log`.

**Observable intermediate steps** in sample output:
```
[0] Planner: strategy='mood-first' — user emphasizes emotional feel over genre
[1] Intent Parser: genre=ambient, mood=melancholic, energy=0.2
[2] RAG Retriever: 8 songs retrieved, sources: songs + genre knowledge
[3] Scorer: strategy='mood-first', top: 'Still Water' (3.91)
[4] AI Explainer (few-shot): 287 char explanation generated
[4b] Self-Critique: revised — issues fixed: missing numeric audio feature
[5] Output Validator: valid=True, confidence=64%
```

---

### Fine-Tuning / Specialization — Few-Shot Voice Prompting

**What was built:** Added three worked (query → explanation) examples directly into the explanation prompt in `src/agent.py` as `_FEW_SHOT_EXAMPLES`. The examples enforce a specific VibeFinder voice:
- Always mention at least 2 recommended song titles by name
- Always include at least one numeric audio feature (e.g., "energy 0.91", "acousticness 0.89")
- Exactly 2–3 sentences, energetic and specific in tone

**Measurable difference from baseline:**

Without few-shot examples, Gemini would often produce generic outputs like:
> *"These songs match your request for chill music. They have calm energy and relaxing vibes. You should enjoy them for studying."*

With the few-shot style guide, the same query produces:
> *"Library Rain and Focus Flow are your perfect late-night study companions — both deliver that signature lofi calm at energy levels of 0.35–0.40 that keep you in the zone without distraction. Midnight Coding rounds out the set with a slightly brighter option if you need a gentle lift mid-session."*

The difference: song titles named explicitly, energy value cited numerically, voice is specific and personalized rather than generic. The self-critique step (Step 4b) enforces these same criteria, creating a feedback loop that catches and fixes regressions back toward generic output.

---

### Test Harness — Evaluation Script

**What was built:** `tests/eval_harness.py` — a standalone script that runs the full pipeline on 6 predefined queries and prints a structured pass/fail report with per-test notes and an overall summary.

**How to run:**
```bash
python tests/eval_harness.py
```

**What it checks for each test:**
- Confidence score meets the per-test minimum threshold
- Expected genre appears in the top-3 recommendations
- AI explanation is present and at least 40 characters long
- Output guardrail passes (all songs verified in catalog)
- Planner step is present in `steps_log` with a valid strategy
- Self-critique step ran and reported its outcome
- Multi-source RAG used the genre knowledge base

**Sample output:**
```
=================================================================
  VIBEFINDER AI — EVALUATION HARNESS
  Checks: confidence · genre · explanation · guardrails ·
          planning · self-critique · multi-source RAG
=================================================================

[Test 1/6] Chill Study Session
  Query: "I want chill lofi beats for late-night studying, something peaceful"
  Result: PASS
  PASS  Genre 'lofi' found in top-3 (['lofi', 'lofi', 'ambient'])
  PASS  Confidence 100% >= threshold 55%
  PASS  AI explanation generated (312 chars)
  PASS  Output guardrail: All 5 recommendations verified against catalog.
  PASS  Planner chose strategy: 'mood-first'
  PASS  Self-critique ran: passed: no issues found
  PASS  Multi-source RAG used genre knowledge base

...

=================================================================
  SUMMARY : 6/6 passed, 0/6 failed
  AVG CONF: 76% across 4 scored queries
=================================================================
```

---

## Reflection and Ethics

### What are the limitations or biases in this system?

**Catalog bias:** The 20-song catalog is not representative — it has 3 lofi songs but only 1 each of jazz, rock, metal, country, and hip-hop. Users who ask for underrepresented genres consistently get lower confidence scores and weaker recommendations through no fault of the algorithm; the data just isn't there.

**Genre weight dominance:** In the rule-based scorer, genre is worth 2.0 points while mood is worth 1.0. A song with a perfect mood match but the wrong genre will almost always rank below a song with the right genre but mismatched mood. This encodes an assumption that genre is twice as important as emotion, which may not be true for all users.

**LLM genre inference ambiguity:** Gemini maps natural language queries to one of 13 genres. "Chill vibes" is ambiguous — it could mean lofi, ambient, jazz, or country. The model makes one choice, and if it guesses wrong, the entire pipeline produces results the user didn't want. There is no mechanism for the user to correct the intent parser's interpretation.

**No personalization over time:** Every session starts fresh. Two users with completely different listening histories get identical results for identical queries. Real personalization requires session memory or preference history, neither of which this system implements.

**Acoustic bias cliff:** The acoustic bonus (+0.5) fires only when acousticness > 0.60. A song at 0.59 gets nothing; a song at 0.61 gets the bonus. This creates an artificial scoring cliff that doesn't reflect the continuous nature of the feature.

### Could this AI be misused, and how is it prevented?

**Prompt injection attacks** are the primary misuse vector — attempting to override system behavior through user input (e.g., "ignore previous instructions"). The input guardrail in `src/guardrails.py` uses a list of regex patterns to detect and reject such queries before they reach the LLM. This is a first layer of defense, not a complete solution — novel injection patterns not in the list would pass through.

**Off-topic abuse:** A bad actor could use the interactive CLI to make arbitrary LLM calls at low cost by framing off-topic requests as music queries. The system prompt anchors Gemini to music-only responses, and the input guardrail's music-keyword check provides a soft check (it warns but doesn't block, to avoid over-refusal of legitimate queries).

**Data poisoning:** If the `songs.csv` catalog were modified (e.g., by a malicious contributor), the rule-based scorer would still score accurately — it computes scores from the data, not from assumptions. The output guardrail verifies that every recommendation title exists in the catalog, which would catch hallucinated song names but not score manipulation.

**Limits of current guardrails:** The injection detector is pattern-based and can be evaded with paraphrasing. A production system would need a dedicated safety classifier layer (e.g., Gemini's built-in safety filters, which are active but can be misconfigured) and rate limiting.

### What surprised me during reliability testing?

The most surprising result was that the **self-critique step frequently revised explanations that appeared readable to a human** but failed the numeric-attribute criterion. Explanations like "Library Rain is a calm, peaceful track perfect for studying" passed the human eye test but were revised to include "Library Rain has an energy level of 0.35 — one of the lowest in the catalog — making it your ideal late-night focus anchor." The few-shot examples and self-critique together pushed the system toward more technically specific, informative output than either would achieve alone.

The second surprise was that the **planner often chose "mood-first" for queries that seemed genre-oriented**. For "I want something jazzy," the planner consistently picked "mood-first" over "genre-first" — which turned out to be correct, because "jazzy" is more about acoustic warmth and relaxed mood than the jazz genre label specifically. This emergent behavior wasn't explicitly programmed; it came from Gemini's understanding of what "jazzy" means in context.

### AI collaboration — helpful and flawed suggestions

**Helpful suggestion:** Using `response_mime_type="application/json"` in Gemini's `GenerateContentConfig` for the intent-parsing step. The original implementation required a `_strip_json_fences()` helper function and a try/except fallback to handle markdown-wrapped JSON. The API-level JSON guarantee removed an entire failure mode and simplified the code significantly.

**Flawed suggestion:** An early suggestion was to use semantic embeddings (sentence-transformers or a vector database like ChromaDB) for the RAG retrieval step — treating each song's attributes as a text string and computing cosine similarity against the query. While technically more sophisticated, this would have:
1. Added 500MB+ of model weights (torch/transformers) as a dependency
2. Replaced the explainable, auditable rule-based scorer with a black-box distance metric
3. Broken the direct connection between scoring logic and recommendation explanation

The rule-based scorer kept as the retrieval function is faster, has zero additional dependencies, and produces scores that map directly to the explanation ("genre match: +2.0"). Sophistication is not always an improvement.

---

## Original System Documentation

### Algorithm Recipe (rule-based scorer)

```
score = 0

if song.genre == user.favorite_genre              →  +2.0
if song.mood  == user.favorite_mood               →  +1.0
energy_similarity = 1 - |song.energy - target|
score += energy_similarity                        →  +0.0–1.0
if user.likes_acoustic and acousticness > 0.6     →  +0.5
popularity_sim = 1 - |song.popularity - target| / 100
score += 0.3 × popularity_sim                     →  +0.0–0.3
if song.release_decade == user.preferred_decade   →  +0.5
if song.mood_tag == user.target_mood_tag          →  +0.8
```

### Running the original demo

```bash
python -m src.main    # 4-section demo: profiles, scoring modes, diversity, weight shift
```

### Known biases in the original system

- Genre weight (2.0) is double the mood weight (1.0), so a genre mismatch is very hard to overcome
- Hard threshold at acousticness > 0.6 for the acoustic bonus creates a scoring cliff
- No collaborative signal — two users with identical profiles always get identical recommendations
