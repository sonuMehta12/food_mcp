"""
Embedding matrix loader and per-request embed() call.

Globals are populated once at startup via load_recipe_matrix().
All subsequent requests read from these globals — no file I/O per request.
"""

import asyncio
import csv
import json

import numpy as np
from openai import AsyncOpenAI

from config import OPENAI_API_KEY, EMBEDDING_MODEL, CSV_PATH, NPY_PATH, IDS_PATH
from log import get_logger

logger = get_logger("embeddings")

# Globals populated by load_recipe_matrix() at startup
RECIPE_MATRIX: np.ndarray | None = None  # shape: (N, 1536), pre-normalized float32
RECIPE_IDS: list[int] = []               # maps matrix row index → recipe id
RECIPE_METADATA: dict[int, dict] = {}    # recipe id → full CSV row dict

_openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)


def load_recipe_matrix() -> None:
    """
    Load recipe metadata from CSV and embedding matrix from .npy file into memory.
    Called once at MCP server startup. Pure synchronous file I/O — no async needed.
    Raises FileNotFoundError if .npy or .json have not been generated yet (run ingest first).
    """
    global RECIPE_MATRIX, RECIPE_IDS, RECIPE_METADATA

    # Load metadata
    with open(CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = int(row["id"])
            RECIPE_METADATA[rid] = row

    # Load embedding IDs and matrix
    with open(IDS_PATH, encoding="utf-8") as f:
        RECIPE_IDS = json.load(f)

    matrix = np.load(NPY_PATH).astype(np.float32)  # shape: (N, 1536)

    # Pre-normalize once so every cosine similarity is just a dot product at request time
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)   # guard against zero-norm rows
    RECIPE_MATRIX = matrix / norms

    logger.info("matrix_loaded", extra={"recipe_count": len(RECIPE_IDS)})


async def embed(text: str) -> np.ndarray:
    """
    Embed a single text string via OpenAI.
    Returns a pre-normalized float32 ndarray of shape (1536,).
    One API call per request (~100ms). Retries up to 3 times on transient errors.
    """
    last_exc: Exception = RuntimeError("embed() never attempted")
    for attempt in range(3):
        try:
            response = await _openai_client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=text,
            )
            vector = np.array(response.data[0].embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)
            return vector / norm if norm != 0 else vector
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "embed_retry",
                extra={"attempt": attempt + 1, "error": str(exc)},
            )
            if attempt < 2:
                await asyncio.sleep(2 ** attempt)   # 1 s, then 2 s

    logger.error("embed_failed", extra={"attempts": 3, "error": str(last_exc)})
    raise last_exc


def build_embed_text(recipe: dict) -> str:
    """
    Build the text to embed per recipe at ingest time.

    Japanese-primary since all recipe data is in Japanese.
    Uses ingredients_text (real ingredient names) and cooking_method from the CSV.
    Health tags have # and commas stripped so they read as natural space-separated words.
    text-embedding-3-small handles cross-lingual queries natively, so English
    queries like "salmon recipe" will still match Japanese text.

    Called only by scripts/ingest_recipes.py.
    """
    health = recipe.get("health_tags", "").replace("#", "").replace(",", " ")

    return (
        f"{recipe.get('title_ja', '')}. "
        f"食材: {recipe.get('ingredients_text', '')}. "
        f"調理方法: {recipe.get('cooking_method', '')}. "
        f"健康効果: {health}. "
        f"ライフステージ: {recipe.get('life_stage', '')}. "
        f"食事タイプ: {recipe.get('meal_type', '')}. "
        f"{recipe.get('description', '')}"
    )
