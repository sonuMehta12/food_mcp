"""
One-time ingest script: reads recipes_embedding.csv → embeds each active recipe
via OpenAI → writes data/recipe_vectors.npy and data/recipe_ids.json.

Run from the repo root:
    python scripts/ingest_recipes.py

Safe to re-run — output files are overwritten each time.
Cost: ~20-30 recipes × ~150 tokens ≈ 4,000 tokens total → effectively free.
After running, restart the MCP server to load the new matrix.
"""

import asyncio
import csv
import json
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows (Japanese recipe names in print statements)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from openai import AsyncOpenAI

# Add repo root to sys.path so imports work when running from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import OPENAI_API_KEY, EMBEDDING_MODEL, CSV_PATH, NPY_PATH, IDS_PATH
from retrieval.embeddings import build_embed_text


async def ingest_all_recipes() -> None:
    client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    with open(CSV_PATH, encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    active = [r for r in all_rows if r.get("is_active", "").strip().lower() == "true"]
    print(f"Found {len(all_rows)} total recipes, {len(active)} active.")
    print(f"Embedding {len(active)} recipes with {EMBEDDING_MODEL}...\n")

    vectors: list[list[float]] = []
    ids: list[int] = []

    for recipe in active:
        text = build_embed_text(recipe)
        response = await client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text,
        )
        vector = response.data[0].embedding   # list[float], length 1536
        vectors.append(vector)
        ids.append(int(recipe["id"]))
        print(f"  ✓ [{recipe['id']:>3}] {recipe['title_ja']}")

    # Ensure output directory exists
    Path(NPY_PATH).parent.mkdir(parents=True, exist_ok=True)

    matrix = np.array(vectors, dtype=np.float32)  # shape: (N, 1536)
    np.save(NPY_PATH, matrix)

    with open(IDS_PATH, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"\nDone. Saved {len(ids)} embeddings.")
    print(f"  Matrix : {NPY_PATH}  {matrix.shape}")
    print(f"  IDs    : {IDS_PATH}")
    print("\nRestart the MCP server to load the new matrix.")


if __name__ == "__main__":
    asyncio.run(ingest_all_recipes())
