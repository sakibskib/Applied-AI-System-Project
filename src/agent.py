"""
Agentic workflow orchestrator for VibeFinder AI.

Seven-step pipeline:
  Step 0 — Planner         : Gemini decides the best scoring strategy for the query
  Step 1 — Intent Parser   : Gemini extracts structured preferences from natural language
  Step 2 — RAG Retriever   : Multi-source retrieval (song catalog + genre knowledge base)
  Step 3 — Scorer          : Rule-based scoring using the strategy chosen in Step 0
  Step 4 — AI Explainer    : Gemini generates explanation using few-shot examples
  Step 4b— Self-Critique   : Gemini audits its own explanation and refines if needed
  Step 5 — Output Validator: Guardrails verify results and compute confidence score

Stretch features implemented here:
  - Agentic: planning (Step 0) + self-critique loop (Step 4b)
  - RAG: multi-source context (songs + genre knowledge) in Step 2
  - Specialization: few-shot examples enforce VibeFinder voice in Step 4

Each step is logged to stdout and vibefinder.log.
"""

import os
import json
import logging
from typing import Dict, List, Tuple, Optional

from google import genai
from google.genai import types

from src.recommender import load_songs, recommend_songs, SCORING_MODES
from src.rag import load_catalog, load_genre_knowledge, build_combined_context
from src.guardrails import validate_input, validate_output, compute_confidence

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("vibefinder.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CATALOG_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "songs.csv")
_KNOWLEDGE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "genre_knowledge.txt")
_MODEL_NAME = "gemini-2.0-flash"

_SYSTEM_PROMPT = (
    "You are VibeFinder, an expert music recommendation assistant. "
    "You help users discover songs from a curated 20-track catalog. "
    "Always base your responses on the specific song catalog context provided — "
    "do not invent songs outside the catalog.\n\n"
    "Available genres: pop, lofi, rock, ambient, jazz, synthwave, indie pop, "
    "r&b, hip-hop, country, classical, electronic, metal\n"
    "Available moods: happy, chill, intense, relaxed, focused, moody, nostalgic, "
    "romantic, uplifting, melancholic, energetic\n"
    "Available mood_tags: euphoric, focused, aggressive, peaceful, pumped, dreamy, "
    "cozy, nostalgic, romantic, melancholic, uplifting, neutral"
)

# Few-shot examples that define VibeFinder's explanation voice:
# - Always name at least 2 songs explicitly
# - Include at least one numeric audio attribute (energy level)
# - Energetic, specific, 2-3 sentences maximum
_FEW_SHOT_EXAMPLES = """
VIBEFINDER EXPLANATION STYLE — examples to follow:

Query: "I need calm music for studying late at night"
Recommended: Library Rain, Focus Flow, Midnight Coding
Good explanation: "Library Rain and Focus Flow are your perfect late-night study pair — both deliver that signature lofi calm with energy levels around 0.35–0.40 that keep you in the zone without distraction. Midnight Coding adds a slightly brighter option if you need a gentle lift mid-session."

Query: "Something high energy for my morning run"
Recommended: Storm Runner, Gym Hero, Bass District
Good explanation: "Storm Runner hits hardest with rock-intensity energy at 0.91 — exactly what your legs need when the burn kicks in at mile 3. Gym Hero and Bass District bring the pop and electronic firepower to keep that adrenaline pumping all the way to the finish line."

Query: "Cozy acoustic jazz for a rainy evening"
Recommended: Coffee Shop Stories, Open Road Hymn, Wildflower Fade
Good explanation: "Coffee Shop Stories is the perfect rainy evening anchor — jazz warmth, relaxed mood, and a high acousticness of 0.89 that puts you right in the corner booth. Open Road Hymn and Wildflower Fade extend that cozy acoustic feeling with country-folk textures that pair beautifully with a warm drink."

Now write a similar explanation — 2-3 sentences, mention at least 2 song titles by name, include one specific numeric audio feature.
""".strip()


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Add it to a .env file and load it "
            "before running (see .env.example)."
        )
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Agent steps
# ---------------------------------------------------------------------------

def step0_plan(client: genai.Client, query: str) -> Dict:
    """
    Step 0 — Planner.
    Gemini analyzes the query and decides which scoring strategy to use,
    making the recommendation approach transparent and query-appropriate.
    """
    logger.info("[Step 0] Planning scoring strategy")

    plan_prompt = (
        f'A user wants music recommendations for: "{query}"\n\n'
        "Choose the best scoring strategy from these options:\n"
        '- "default": balanced mix of genre, mood, and energy\n'
        '- "genre-first": user strongly emphasizes a specific genre/style\n'
        '- "mood-first": user emphasizes emotional feel or atmosphere\n'
        '- "energy-focused": user emphasizes intensity level (very calm or very energetic)\n\n'
        "Return ONLY a JSON object:\n"
        '{"strategy": "<one of the four options>", '
        '"reasoning": "<one sentence explaining the choice>"}'
    )

    response = client.models.generate_content(
        model=_MODEL_NAME,
        contents=plan_prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            max_output_tokens=150,
            response_mime_type="application/json",
        ),
    )

    try:
        plan = json.loads(response.text.strip())
        strategy = plan.get("strategy", "default")
        if strategy not in SCORING_MODES:
            strategy = "default"
        reasoning = plan.get("reasoning", "")
        logger.info(f"[Step 0] Strategy: {strategy} — {reasoning}")
        return {"strategy": strategy, "reasoning": reasoning}
    except (json.JSONDecodeError, KeyError):
        logger.warning("[Step 0] Plan parse failed — defaulting to 'default' strategy")
        return {"strategy": "default", "reasoning": "fallback to balanced scoring"}


def step1_parse_intent(client: genai.Client, query: str) -> Dict:
    """
    Step 1 — Intent Parser.
    Gemini reads the natural-language query and returns a structured user-preference
    dict compatible with the existing recommender's functional API.
    Uses responseMimeType='application/json' to guarantee clean JSON output.
    """
    short_q = query[:60] + ("..." if len(query) > 60 else "")
    logger.info(f"[Step 1] Parsing intent for: '{short_q}'")

    parse_prompt = (
        f'Given this music request: "{query}"\n\n'
        "Extract the user's preferences as a JSON object with these exact keys:\n"
        "{\n"
        '  "genre": "<closest matching genre from the available list>",\n'
        '  "mood": "<closest matching mood>",\n'
        '  "energy": <float 0.0 to 1.0; 0=very calm, 1=very intense>,\n'
        '  "likes_acoustic": <true or false>,\n'
        '  "target_popularity": <integer 0 to 100; use 50 if unclear>,\n'
        '  "preferred_decade": "<2010s or 2020s or empty string>",\n'
        '  "target_mood_tag": "<closest mood_tag or empty string>"\n'
        "}\n\n"
        "Return only the JSON object."
    )

    response = client.models.generate_content(
        model=_MODEL_NAME,
        contents=parse_prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            max_output_tokens=300,
            response_mime_type="application/json",
        ),
    )

    try:
        prefs = json.loads(response.text.strip())
        logger.info(
            f"[Step 1] Parsed: genre={prefs.get('genre')}, mood={prefs.get('mood')}, "
            f"energy={prefs.get('energy')}"
        )
        return prefs
    except json.JSONDecodeError:
        logger.warning(f"[Step 1] JSON parse failed — using defaults")
        return {
            "genre": "pop", "mood": "happy", "energy": 0.7,
            "likes_acoustic": False, "target_popularity": 60,
            "preferred_decade": "2020s", "target_mood_tag": "",
        }


def step2_retrieve(
    prefs: Dict,
    catalog: List[Dict],
    knowledge: Dict[str, str],
    k: int = 8,
) -> Tuple[List[Tuple[Dict, float]], str]:
    """
    Step 2 — Multi-source RAG Retriever.
    Combines two retrieval sources:
      - Song catalog: top-k songs scored against preferences
      - Genre knowledge base: description of the user's preferred genre
    Returns (retrieved_songs, combined_context_string).
    """
    logger.info(f"[Step 2] Multi-source retrieval: songs + genre knowledge")
    retrieved, combined = build_combined_context(prefs, catalog, knowledge, k=k)
    sources = ["song catalog"]
    if "GENRE KNOWLEDGE" in combined:
        sources.append("genre knowledge base")
    logger.info(f"[Step 2] Context built from: {', '.join(sources)} ({len(combined)} chars)")
    return retrieved, combined


def step3_score(
    prefs: Dict,
    catalog: List[Dict],
    strategy: str,
    k: int = 5,
) -> List[Tuple[Dict, float, str]]:
    """
    Step 3 — Scorer.
    Applies rule-based scoring with the strategy chosen by the planner (Step 0).
    Returns the top-k (song, score, reasons) tuples with diversity filtering.
    """
    weights = SCORING_MODES.get(strategy, SCORING_MODES["default"])
    logger.info(f"[Step 3] Scoring {len(catalog)} songs with '{strategy}' weights + diversity filter")
    results = recommend_songs(prefs, catalog, k=k, weights=weights, diversity=True)
    top = results[0]
    logger.info(
        f"[Step 3] Top match: '{top[0]['title']}' by {top[0]['artist']} "
        f"(score: {top[1]:.2f})"
    )
    return results


def step4_explain(
    client: genai.Client,
    query: str,
    recommendations: List[Tuple[Dict, float, str]],
    context: str,
) -> str:
    """
    Step 4 — AI Explainer (few-shot specialized).
    Gemini generates a personalized explanation using:
      - The multi-source RAG context (songs + genre knowledge)
      - Few-shot style examples that constrain the VibeFinder voice
    """
    logger.info("[Step 4] Generating few-shot specialized explanation")

    songs_list = "\n".join(
        f"  {i + 1}. '{s['title']}' by {s['artist']} "
        f"({s['genre']} / {s['mood']}, energy: {s['energy']:.2f})"
        for i, (s, _, _) in enumerate(recommendations)
    )

    explain_prompt = (
        f"{_FEW_SHOT_EXAMPLES}\n\n"
        "---\n\n"
        f'User query: "{query}"\n\n'
        f"{context}\n\n"
        f"Recommended songs:\n{songs_list}\n\n"
        "Write the VibeFinder explanation now."
    )

    response = client.models.generate_content(
        model=_MODEL_NAME,
        contents=explain_prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            max_output_tokens=300,
        ),
    )

    explanation = response.text.strip()
    logger.info(f"[Step 4] Explanation generated ({len(explanation)} chars)")
    return explanation


def step4b_self_critique(
    client: genai.Client,
    explanation: str,
    recommendations: List[Tuple[Dict, float, str]],
) -> Tuple[str, str]:
    """
    Step 4b — Self-Critique.
    Gemini audits its own explanation against three quality criteria:
      1. At least two recommended song titles are explicitly mentioned
      2. At least one specific numeric audio feature is included
      3. The explanation is 2-3 sentences (no more, no less)

    Returns (final_explanation, critique_summary).
    If the explanation passes all criteria, it is returned unchanged.
    If it fails, a revised version is generated.
    """
    logger.info("[Step 4b] Running self-critique on explanation")

    song_titles = [s["title"] for s, _, _ in recommendations]
    titles_str = ", ".join(f"'{t}'" for t in song_titles)

    critique_prompt = (
        f"Review this music recommendation explanation:\n\n"
        f'"{explanation}"\n\n'
        f"The recommended songs were: {titles_str}\n\n"
        "Check against these three criteria:\n"
        "1. Does it explicitly name at least 2 of the recommended songs by title?\n"
        "2. Does it include at least one specific numeric audio feature "
        "(e.g., 'energy 0.82', 'acousticness 0.89', 'BPM 90')?\n"
        "3. Is it 2-3 sentences long (not one sentence, not four or more)?\n\n"
        "Return ONLY a JSON object:\n"
        '{"passes": true or false, '
        '"issues": ["list any failed criteria, empty if passing"], '
        '"revised_explanation": "improved version if passes=false, '
        'or the original text verbatim if passes=true"}'
    )

    response = client.models.generate_content(
        model=_MODEL_NAME,
        contents=critique_prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            max_output_tokens=400,
            response_mime_type="application/json",
        ),
    )

    try:
        critique = json.loads(response.text.strip())
        passes = critique.get("passes", True)
        issues = critique.get("issues", [])
        revised = critique.get("revised_explanation", explanation).strip()

        if passes:
            logger.info("[Step 4b] Explanation passed all criteria — no revision needed")
            return explanation, "passed: no issues found"
        else:
            logger.info(f"[Step 4b] Explanation revised — issues: {issues}")
            return revised, f"revised — issues fixed: {'; '.join(issues)}"

    except (json.JSONDecodeError, KeyError):
        logger.warning("[Step 4b] Critique parse failed — keeping original explanation")
        return explanation, "critique skipped (parse error)"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(query: str, k: int = 5, verbose: bool = True) -> Dict:
    """
    Execute the full seven-step agentic recommendation workflow.

    Returns a result dict with keys:
      query, preferences, plan, recommendations, explanation,
      confidence, steps_log, guardrail_status, error (on rejection)
    """
    steps_log = []

    # --- Input Guardrail ---
    is_valid, reason = validate_input(query)
    if not is_valid:
        logger.warning(f"[Guardrail:Input] Rejected — {reason}")
        return {
            "query": query,
            "error": f"Input rejected: {reason}",
            "recommendations": [],
            "explanation": "",
            "confidence": 0.0,
            "steps_log": [],
            "guardrail_status": {"output_valid": False, "message": reason},
        }
    if reason:
        logger.warning(f"[Guardrail:Input] Warning — {reason}")

    catalog = load_catalog(_CATALOG_PATH)
    knowledge = load_genre_knowledge(_KNOWLEDGE_PATH)
    client = _get_client()

    # Step 0 — Plan
    plan = step0_plan(client, query)
    steps_log.append({
        "step": 0, "name": "Planner",
        "output": f"strategy='{plan['strategy']}' — {plan['reasoning']}",
    })

    # Step 1 — Parse intent
    prefs = step1_parse_intent(client, query)
    steps_log.append({
        "step": 1, "name": "Intent Parser",
        "output": f"genre={prefs.get('genre')}, mood={prefs.get('mood')}, "
                  f"energy={prefs.get('energy')}",
    })

    # Step 2 — Multi-source RAG
    _, context = step2_retrieve(prefs, catalog, knowledge, k=k + 3)
    sources = "songs + genre knowledge" if "GENRE KNOWLEDGE" in context else "songs only"
    steps_log.append({
        "step": 2, "name": "RAG Retriever",
        "output": f"{k + 3} songs retrieved, sources: {sources}",
    })

    # Step 3 — Score with chosen strategy
    scored = step3_score(prefs, catalog, plan["strategy"], k=k)
    steps_log.append({
        "step": 3, "name": "Scorer",
        "output": f"strategy='{plan['strategy']}', top: '{scored[0][0]['title']}' ({scored[0][1]:.2f})",
    })

    # Step 4 — Few-shot explanation
    explanation = step4_explain(client, query, scored, context)
    steps_log.append({
        "step": 4, "name": "AI Explainer (few-shot)",
        "output": f"{len(explanation)} char explanation generated",
    })

    # Step 4b — Self-critique
    explanation, critique_summary = step4b_self_critique(client, explanation, scored)
    steps_log.append({
        "step": "4b", "name": "Self-Critique",
        "output": critique_summary,
    })

    # Step 5 — Output Guardrail
    rec_songs = [s for s, _, _ in scored]
    out_valid, out_msg = validate_output(rec_songs, catalog)
    confidence = compute_confidence([(s, sc) for s, sc, _ in scored])
    logger.info(f"[Step 5] Guardrail: {out_msg} | Confidence: {confidence:.0%}")
    steps_log.append({
        "step": 5, "name": "Output Validator",
        "output": f"valid={out_valid}, confidence={confidence:.0%}",
    })

    result = {
        "query": query,
        "plan": plan,
        "preferences": prefs,
        "recommendations": [
            {
                "rank": i + 1,
                "title": s["title"],
                "artist": s["artist"],
                "genre": s["genre"],
                "mood": s["mood"],
                "score": round(score, 2),
                "reasons": reasons,
            }
            for i, (s, score, reasons) in enumerate(scored)
        ],
        "explanation": explanation,
        "confidence": confidence,
        "steps_log": steps_log,
        "guardrail_status": {"output_valid": out_valid, "message": out_msg},
    }

    if verbose:
        _print_result(result)

    return result


def _print_result(result: Dict) -> None:
    """Pretty-print the full agentic workflow result to stdout."""
    W = 64
    print("\n" + "=" * W)
    print("  VIBEFINDER AI — AGENTIC RECOMMENDATION")
    print("=" * W)
    print(f"  Query     : {result['query']}")
    print(f"  Confidence: {result['confidence']:.0%}")

    print("\n  --- Agent Steps ---")
    for step in result.get("steps_log", []):
        print(f"  [{step['step']}] {step['name']}: {step['output']}")

    print("\n  --- Top Recommendations ---")
    for rec in result.get("recommendations", []):
        print(f"  {rec['rank']}. {rec['title']} by {rec['artist']}")
        print(f"     {rec['genre']} / {rec['mood']} | Score: {rec['score']}")

    print("\n  --- AI Explanation ---")
    explanation = result.get("explanation", "")
    for line in (explanation[i:i + 60] for i in range(0, len(explanation), 60)):
        print(f"  {line}")

    gs = result.get("guardrail_status", {})
    print(f"\n  --- Guardrail --- valid={gs.get('output_valid')} | {gs.get('message')}")
    print("=" * W)
