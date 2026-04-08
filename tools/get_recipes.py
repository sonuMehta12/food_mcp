"""
get_recipes tool implementation — simplified retrieval pipeline.

AnyMall is responsible for building the query string with all pet context.
This server receives the query, embeds it, and retrieves matching recipes.
No query construction or input normalization happens here.
"""

import time

import numpy as np

from config import TOP_K, MIN_SIMILARITY
import retrieval.embeddings as _emb   # module-level access so post-load rebinding is visible
from retrieval.embeddings import embed
from retrieval.filters import allergen_overlap, species_match, life_stage_match
from retrieval.similarity import cosine_scores, diversity_select
from log import get_logger

logger = get_logger("get_recipes")

# Minimal inline normalization for the 2 filter params
# AnyMall should pass canonical values, but we tolerate common aliases
_LIFE_STAGE = {
    "puppy": "puppy", "pup": "puppy", "子犬": "puppy",
    "adult": "adult", "成犬": "adult",
    "senior": "senior", "シニア": "senior", "老犬": "senior",
}
_SPECIES = {
    "dog": "dog", "犬": "dog",
    "cat": "cat", "猫": "cat",
}


async def run_get_recipes(
    query: str,
    species: str,
    life_stage: str,
    allergens: list[str],
) -> dict:
    """
    Retrieval pipeline. Returns up to 3 recipe dicts or an empty fallback.

    Steps:
      1. Embed query (one OpenAI API call, ~100ms)
      2. Cosine similarity against all recipes in memory (~1ms)
      3. Take top-K candidates
      4. Hard filters: is_active, species, allergens, life_stage
      5. Minimum similarity threshold gate
      6. Sort by cosine score (query already encodes all health context)
      7. Diversity selection (max 1 per protein slot)
      8. Build and return output dict
    """
    t0 = time.perf_counter()

    if _emb.RECIPE_MATRIX is None:
        logger.error("matrix_not_loaded")
        return {"recipes": [], "match_count": 0, "fallback": True}

    # Normalize the 2 filter params — tolerate common aliases
    species_norm    = _SPECIES.get(species.strip().lower(), "dog")
    life_stage_norm = _LIFE_STAGE.get(life_stage.strip().lower(), "adult")

    logger.info("request", extra={
        "query":      query[:120],
        "species":    species_norm,
        "life_stage": life_stage_norm,
        "allergens":  allergens,
    })

    # Step 1 — Embed query (only network call per request)
    query_vector = await embed(query)

    # Step 2 — Cosine similarity against full matrix (~1ms)
    scores_array = cosine_scores(query_vector, _emb.RECIPE_MATRIX)

    # Step 3 — Top-K candidates
    top_k_indices = np.argsort(scores_array)[::-1][:TOP_K]
    candidate_scores: dict[int, float] = {
        _emb.RECIPE_IDS[i]: float(scores_array[i]) for i in top_k_indices
    }

    # Step 4 — Hard filters (deterministic Python — never LLM-controlled)
    filtered: list[dict] = []
    for i in top_k_indices:
        rid = _emb.RECIPE_IDS[i]
        recipe = _emb.RECIPE_METADATA.get(rid)
        if recipe is None:
            continue
        if recipe.get("is_active", "").strip().lower() != "true":
            continue
        if not species_match(recipe, species_norm):
            continue
        if allergen_overlap(recipe, allergens):      # SAFETY — always excluded
            continue
        if not life_stage_match(recipe, life_stage_norm):
            continue
        filtered.append(recipe)

    # Step 5 — Minimum similarity threshold (precision gate)
    strong = [
        r for r in filtered
        if candidate_scores.get(int(r["id"]), 0.0) >= MIN_SIMILARITY
    ]

    if not strong:
        logger.warning("fallback", extra={
            "reason":     "no_strong_matches",
            "candidates": len(filtered),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
        })
        return {"recipes": [], "match_count": 0, "fallback": True}

    # Step 6 — Sort by cosine score descending
    # (query already encodes health context — no secondary re-ranking needed)
    strong.sort(key=lambda r: candidate_scores.get(int(r["id"]), 0.0), reverse=True)

    # Step 7 — Diversity: max 1 recipe per primary_protein slot
    diverse = diversity_select(strong)

    # Step 8 — Build output (all CSV columns included)
    recipes_out: list[dict] = []
    for recipe in diverse:
        rid     = int(recipe["id"])
        kcal    = recipe.get("kcal_per_100g", "")
        recipes_out.append({
            "id":              rid,
            "title_ja":        recipe.get("title_ja", ""),
            "image_url":       recipe.get("image_url", ""),
            "primary_protein": recipe.get("primary_protein", "") or None,
            "ingredients_text": recipe.get("ingredients_text", ""),
            "meal_type":       recipe.get("meal_type", ""),
            "cooking_method":  recipe.get("cooking_method", ""),
            "kcal_per_100g":   float(kcal) if kcal else None,
            "health_tags":     recipe.get("health_tags", ""),
            "allergen_tags":   recipe.get("allergen_tags", ""),
            "species":         recipe.get("species", ""),
            "life_stage":      recipe.get("life_stage", ""),
            "description":     recipe.get("description", ""),
            "similarity_score": candidate_scores.get(rid, 0.0),
        })

    top_score = candidate_scores.get(int(diverse[0]["id"]), 0.0) if diverse else 0.0
    logger.info("response", extra={
        "match_count": len(recipes_out),
        "top_score":   round(top_score, 4),
        "ids":         [r["id"] for r in recipes_out],
        "elapsed_ms":  round((time.perf_counter() - t0) * 1000),
    })
    return {"recipes": recipes_out, "match_count": len(recipes_out), "fallback": False}
