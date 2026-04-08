"""
Cosine similarity and diversity selection.

Re-ranking is now handled by sort order of cosine scores only.
The query string passed to get_recipes already encodes all health context
(built by AnyMall), so cosine similarity is the only ranking signal needed.
"""

import numpy as np

# Sentinel used to track the "no primary protein" diversity slot
_CARB_ONLY_SLOT = "__carb_only__"


def cosine_scores(query_vector: np.ndarray, recipe_matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between the query and every recipe vector.

    Both query_vector and recipe_matrix must already be L2-normalized.
    Dot product of unit vectors = cosine similarity.
    Returns shape (N,) float32 array.
    """
    return recipe_matrix @ query_vector


def diversity_select(
    ranked_recipes: list[dict],
    max_results: int = 3,
) -> list[dict]:
    """
    Select up to max_results recipes with protein diversity.

    Rules:
    - Max 1 recipe per named primary_protein (e.g. "鶏肉", "鮭").
    - Empty/None primary_protein counts as one shared carb-only slot.
    - Input recipes must already be sorted by cosine score descending.

    Returns at most max_results recipes.
    """
    seen_slots: set[str] = set()
    diverse: list[dict] = []

    for recipe in ranked_recipes:
        protein = (recipe.get("primary_protein") or "").strip()
        slot = protein if protein else _CARB_ONLY_SLOT

        if slot in seen_slots:
            continue

        seen_slots.add(slot)
        diverse.append(recipe)

        if len(diverse) == max_results:
            break

    return diverse
