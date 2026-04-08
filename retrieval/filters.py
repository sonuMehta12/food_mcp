"""
Hard filters for recipe retrieval.

SAFETY RULE: All filters here are pure Python — deterministic and never LLM-controlled.
The LLM never decides which recipes are safe to show. Allergen exclusion in particular
must always be enforced in code.
"""


def allergen_overlap(recipe: dict, pet_allergens: list[str]) -> bool:
    """
    Returns True if the recipe contains any ingredient the pet must avoid.
    True = this recipe must be excluded from results.

    allergen_tags in the CSV is a comma-separated string, e.g. "豚肉,大豆".
    pet_allergens is the union of known_allergies + food_sensitivities + foods_avoided
    from the pet's active_profile (assembled by the FastAPI backend before calling this server).

    Comparison is case-insensitive.
    """
    if not pet_allergens:
        return False

    recipe_tags = {
        tag.strip().lower()
        for tag in recipe.get("allergen_tags", "").split(",")
        if tag.strip()
    }
    pet_set = {a.strip().lower() for a in pet_allergens if a.strip()}

    return bool(recipe_tags & pet_set)


def species_match(recipe: dict, species: str) -> bool:
    """
    Returns True if the recipe is intended for the given species.
    Simple string equality — v1 is dogs only.
    """
    return recipe.get("species", "").strip().lower() == species.strip().lower()


def life_stage_match(recipe: dict, life_stage: str) -> bool:
    """
    Returns True if the recipe supports the pet's life stage.

    life_stage in the CSV is a comma-separated string, e.g. "adult,all".
    "all" means the recipe is suitable for every life stage.
    """
    stages = [s.strip().lower() for s in recipe.get("life_stage", "").split(",")]
    return "all" in stages or life_stage.strip().lower() in stages
