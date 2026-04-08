from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# --- Credentials ---
OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]
EMBEDDING_MODEL: str = "text-embedding-3-small"

# --- File paths ---
CSV_PATH: str = str(BASE_DIR / "recipes_embedding.csv")
NPY_PATH: str = str(BASE_DIR / "data" / "recipe_vectors.npy")
IDS_PATH: str = str(BASE_DIR / "data" / "recipe_ids.json")

# --- Server ---
PORT: int = int(os.getenv("PORT", "8001"))

# --- Retrieval constants ---
TOP_K: int = 15           # Candidate pool size before hard filters
MIN_SIMILARITY: float = 0.45  # Lowered from 0.55 after evaluation: text-embedding-3-small
                              # scores 0.42-0.52 on 19-recipe dataset. Raise to 0.50 once
                              # >30 recipes are ingested and T3/T4 are evaluated.
