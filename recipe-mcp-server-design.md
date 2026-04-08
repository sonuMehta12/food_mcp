# Recipe MCP Server — Architecture Design Document (v1 Draft)

**Status:** Draft v0.3 — storage architecture finalized, re-ranking added, ready for implementation  
**Scope:** v1 — dogs only, up to 3 recipe cards, non-streaming  
**Authors:** Sonu Kumar

---

## 1. What We Are Building

A dedicated **Recipe MCP Server** — a standalone Python service that exposes a single tool (`get_recipes`) via the Model Context Protocol (MCP). When AnyMall-chan detects a food/recipe intent, the FastAPI backend calls this server, retrieves up to 3 matching recipes, and injects them into the ConversationAgent's context to generate a personalized, warm response with recipe cards.

**What changes in the existing system:**
- `IntentClassifier` — prompt update to reliably catch recipe requests within `food` intent
- `ConversationAgent` — receives recipe card context when food intent is detected
- `ChatResponse` — new `recipe_cards` field added
- New standalone service — `mcp-server/`

**What does NOT change:**
- The 3-agent pipeline (Compressor → Aggregator)
- Session management, threading, Valkey cache
- Suggested questions, confidence scoring
- Dual-pet support wiring (recipe cards are per-pet, returned separately)

---

## 2. Architecture Overview

```
Flutter App
    │
    │  POST /api/v1/chat
    ▼
┌─────────────────────────────────────────┐
│           FastAPI Backend               │
│                                         │
│  1. IntentClassifier (LLM)              │
│     → intent = "food"                   │
│                                         │
│  2. MCP Client (if food intent)         │──→ MCP Server (get_recipes)
│     ← recipe_results                   │         │
│                                         │    CSV + numpy (in-memory at startup)
│  3. Build context:                      │    No DB — 20-30 recipes fit in RAM
│     system_prompt + recipe_results      │
│                                         │
│  4. ConversationAgent (LLM)             │
│     ← reply + recipe_cards shape        │
│                                         │
│  5. Return ChatResponse                 │
└─────────────────────────────────────────┘
    │
    │  ChatResponse (reply + recipe_cards)
    ▼
Flutter App
```

### Key Design Decision: Pre-call Retrieval (Not LLM-driven Tool Calling)

When food intent is detected, **our code calls the MCP server directly** — the LLM does not decide whether to call the tool. This is intentional:

- **Deterministic**: recipes are always fetched for food intent, no risk of LLM skipping the tool
- **Single LLM call**: ConversationAgent gets recipes as context → generates reply in one shot
- **Safety**: allergen hard filters are applied in Python, never by the LLM
- **Simpler to debug and test**

The MCP server is still a proper dedicated service. In a future version, we can upgrade to LLM-driven tool selection if we add more tools.

---

## 3. Tech Stack

| Component | Technology | Reason |
|-----------|-----------|--------|
| MCP Server | Python + `mcp` SDK (Anthropic) | Official MCP protocol |
| MCP Transport | **Streamable HTTP** | Separate service, deployable on AWS, works locally and in production |
| Embedding Model | OpenAI `text-embedding-3-small` | Multilingual (JA/EN), cheap, fast, good quality for semantic food search |
| Embedding dimensions | 1536 | Default for text-embedding-3-small |
| Embedding store | `recipe_vectors.npy` + `recipe_ids.json` (numpy file, in-memory) | 20-30 recipes → no DB needed. ~180KB total. Upgrade to pgvector when count exceeds ~100. |
| In-memory matrix | numpy ndarray (N × 1536) loaded at startup | ~1ms cosine similarity over 30 recipes |
| Similarity | cosine similarity (numpy) | Standard, ~1ms for 30 recipes |
| Hard filters | Pure Python | **Never LLM-controlled** — safety rule |

### Why HTTP transport (not stdio)?

**stdio** means the FastAPI backend spawns the MCP server as a child subprocess and communicates through its stdin/stdout pipes. This only works when both processes are on the same machine — impossible on AWS where they are separate services.

**HTTP** means the MCP server runs as a standalone web server on its own port. FastAPI sends HTTP requests to it. Works identically locally (port 8001) and in production (different URL, same code).

Since the MCP server is a separate repo and will be a separate deployed service: **HTTP is the only viable choice**.

### Why `text-embedding-3-small`?

- Handles Japanese recipe names and descriptions natively
- 1536 dimensions — small matrix (30 × 1536 = ~180KB RAM)
- ~8× cheaper than `text-embedding-ada-002` at similar or better quality
- Supports custom dimension reduction if needed later

> **Open question for evaluation**: Run Test T8 (Japanese query "サーモンが入ったレシピ") after first ingest. If semantic retrieval quality is poor on Japanese-heavy texts, upgrade to `text-embedding-3-large`.

---

## 4. Recipe Data — CSV Analysis & DB Schema

> **Ground truth CSV**: `レシピデータ - レシピデータ first tab.csv` (first tab). The second tab (共有用) has broken formula errors for recipes 11-20 and must NOT be used as a data source.
>
> **Dedicated embedding CSV**: `backend/data/recipes_embedding.csv` — the clean purpose-built file used by the ingest script. Contains only the 12 columns needed for retrieval + display + filtering. See Section 4.3.

### 4.1 CSV Analysis (20 Recipes)

**Ground truth: Japanese CSV** (`レシピデータ - レシピデータ.csv`). The English CSV was created for quick human reading only and is not used in code. All DB seeding and descriptions are based on the Japanese CSV.

**Columns in the Japanese CSV and their DB mapping:**
| Japanese Column | Maps to DB field | Notes |
|----------------|-----------------|-------|
| ID | `id` | Integer, 1-20 |
| 興味・関心 (Interest/Concern) | `health_tags` | #高たんぱく, #低脂質, #水分補給, #ダイエット, #毛並みケア, #関節ケア, #食べムラ対策 |
| 食事タイプ (Meal Type) | `meal_type` | おかず, おやつ, スープ (can be multiple) |
| 調理方法 (Cooking Method) | `cooking_method` | 電子レンジ, 蒸す, 焼く, 煮る, トースター, 冷やす |
| レシピ名 (Recipe Name) | `title_ja` | **Primary display title** |
| 材料 (Ingredients) | `ingredients_text` | Raw multi-line text |
| 食材タグ（アレルゲン除外用）| `allergen_tags` | 鶏肉, 豚肉, 牛肉, まぐろ, さば, 鮭, 大豆, 卵, 米 — **safety filter source** |
| カロリー (Calories kcal/100g) | `kcal_per_100g` | Float — shown as tag on recipe card |
| タンパク質 (Protein %) | `protein_pct` | Float |
| 脂質 (Fat %) | `fat_pct` | Float |
| EPA&DHA (mg) | `epa_dha_mg` | Omega-3, key for 毛並みケア/関節ケア tags |
| 目安量 3/5/10/15/20kg | `serving_Xkg` | Serving sizes — stored in DB, not on card |
| 備考・注意点 (Notes) | `notes` | Allergy warnings, fat warnings |
| 保存方法 (Storage) | `storage_method` | |
| 作り方 ステップ1-7 (Steps) | `step_1` ... `step_7` | Full cooking instructions |

> Note on `食材タグ（アレルゲン除外用）`: The Japanese name means "ingredient tags for allergen exclusion." These are the allergen safety tags. Despite the confusing English translation in the shared CSV, these tags ARE used for allergen filtering.

> **Dedicated embedding CSV**: `backend/data/recipes_embedding.csv` is complete with 14 columns: `id, title_ja, allergen_tags, health_tags, primary_protein, meal_type, cooking_method, ingredients_text, life_stage, species, kcal_per_100g, is_active, image_url, description`. All 20 recipes have curated Japanese descriptions (3 sentences each). This file is the sole input for the ingest script — no separate "fields to add" work remains.

> No `deeplink` field needed — Flutter builds `anymall://recipe/{id}` from the `id` directly.

> 10 more recipes will be added manually by us to enrich the test data. Total target: ~30 recipes. See `backend/design-docs/recipe-data-enrichment-task.md` for the coverage plan (slots 21-30, specific proteins + health tags).

**Primary protein breakdown (20 recipes):**

| Protein | Count | Recipes |
|---------|-------|---------|
| Chicken | 7 | 5, 9, 10, 11, 12, 15 (+ #12 sesame chicken) |
| Pork | 3 | 1, 2, 17 |
| Tuna | 2 | 8, 14 |
| Beef | 1 | 3 |
| Mackerel | 1 | 13 |
| Salmon | 1 | 16 |
| None (carb/snack) | 5 | 4, 6, 7, 18, 19, 20 |

> Note: 5 recipes have no primary protein (desserts, snacks). The diversity rule applies to the protein-having recipes.

### 4.2 Storage — No DB Table for v1

**Decision**: No PostgreSQL table for recipes in v1.

With 20-30 recipes, a database is unnecessary overhead. The MCP server loads everything into memory at startup from two files:

| File | Location | Content |
|------|----------|---------|
| `recipes_embedding.csv` | `backend/data/` | All recipe metadata (12 columns) — ground truth |
| `recipe_vectors.npy` | `mcp-server/data/` | numpy float32 matrix, shape (N, 1536) — one row per recipe |
| `recipe_ids.json` | `mcp-server/data/` | `[id_1, id_2, ...]` — maps matrix row index → recipe id |

**Why no DB?**
- 20-30 recipes × 1536 dims = ~180KB total. Trivially fits in RAM.
- No network round-trip on every request — cosine similarity runs in ~1ms in memory.
- Simpler deployment — no PostgreSQL required for the MCP server.
- No migration, no schema management, no connection pooling needed.

**When to upgrade to DB**: Once recipe count exceeds ~100-150, or if recipes need to be updated frequently without redeployment (admin panel), switch to pgvector. The `recipe_vectors.npy` approach is a drop-in replacement — only `retrieval/embeddings.py` changes.

> The full `CREATE TABLE recipes (...)` SQL schema is archived in `design-docs/recipe-db-schema-future.md` for when pgvector migration is needed.

### 4.3 Recipe Descriptions — Status: Done

All 20 recipes have curated Japanese descriptions written in `backend/data/recipes_embedding.csv`. The descriptions are 3 sentences each:
1. **What the recipe is** — title + core ingredients + cooking method
2. **Nutritional highlight** — key health_tag justification (e.g. EPA/DHA for #関節ケア, protein % for #高たんぱく)
3. **Suitability/caution** — who it suits and any fat/allergen caveats

These descriptions serve two purposes:
1. **Embedding text** — included in the text we embed for similarity search
2. **RAG context** — passed to ConversationAgent so it can explain *why* a recipe suits this pet

**Example (Recipe 16 — Salmon Soy Milk Stew):**
> "生鮭と野菜・豆乳で作る低カロリーの栄養豊富なスープレシピです。100kcalあたりEPA・DHAが291mgと豊富で、関節の炎症緩和と皮膚・被毛の健康サポートに優れています。低カロリー・低脂質で消化しやすく、関節ケアやダイエットが必要な成犬からシニア犬まで幅広く活用できます。"

---

## 5. MCP Server — Dedicated Service

### 5.1 Folder Structure

```
mcp-server/
├── server.py               # MCP server entry point (tool registration + startup loader)
├── tools/
│   └── get_recipes.py      # get_recipes tool implementation
├── retrieval/
│   ├── embeddings.py       # embed() + load_recipe_matrix() from .npy file
│   ├── similarity.py       # cosine_similarity(), re_rank(), diversity_select()
│   ├── filters.py          # Hard filters: allergen, species, life_stage
│   └── query_builder.py    # build_query_text() from pet signals
├── data/
│   ├── recipe_vectors.npy  # numpy float32 matrix (N × 1536) — generated by ingest
│   └── recipe_ids.json     # [id_1, id_2, ...] — maps matrix row → recipe id
├── scripts/
│   └── ingest_recipes.py   # One-time: read CSV → embed → save .npy + .json
├── config.py               # Settings (OPENAI_API_KEY, PORT, CSV_PATH)
├── requirements.txt
└── README.md
```

> **No `db/` folder** — no PostgreSQL connection in MCP server for v1. Recipe data comes from `backend/data/recipes_embedding.csv` (metadata) and `mcp-server/data/recipe_vectors.npy` (embeddings).

### 5.2 MCP Tool Definition

```python
@mcp.tool()
async def get_recipes(
    query: str,                      # User's message
    species: str,                    # "dog" (v1 only)
    life_stage: str,                 # "puppy" | "adult" | "senior"
    allergens: list[str],            # union of: known_allergies + suspected_sensitivities + foods_avoided
    known_conditions: list[str],     # ["arthritis", "obesity", "kidney_disease"]
    body_condition_score: int | None,# 1-9 BCS scale from AALDA
    weight_trend: str | None,        # "gaining" | "losing" | "stable"
    water_intake: str | None,        # "low" | "normal" | "high"
    appetite: str | None,            # "poor" | "normal" | "increased"
    activity_level: int | None,      # 1-5 from AALDA
    stool_condition: str | None,     # "loose" | "normal" | "firm"
    symptoms: list[str],             # ["coat_shedding", "joint_stiffness"]
    age_related_concerns: list[str], # ["joint", "kidney", "cognitive"]
) -> dict:
    """
    Retrieve up to 3 curated recipes for a pet based on their full health profile
    and the user's query. Returns empty list if no strong match found (score < MIN_SIMILARITY).
    """
    ...
```

### 5.3 Tool Output Schema

```python
# Return value from get_recipes
{
    "recipes": [
        {
            "id": 16,
            "title_ja": "鮭の豆乳シチュー",
            "image_url": "https://placeholder.anymall.com/recipe-default.jpg",
            "primary_protein": "Salmon",          # tag shown on card
            "kcal_per_100g": 64.7,                # tag shown on card
            "description": "...",                  # RAG context for ConversationAgent only
            "similarity_score": 0.89              # internal only, not sent to Flutter
        },
        ...
    ],
    "match_count": 3,
    "fallback": false   # true if no recipes passed the similarity threshold
}
```

**What Flutter receives** (only these fields, description and score stripped server-side):
```json
{ "id": 16, "title_ja": "鮭の豆乳シチュー", "image_url": "...", "primary_protein": "Salmon", "kcal_per_100g": 64.7 }
```

**What ConversationAgent receives** (description included for context generation):
```
1. 鮭の豆乳シチュー — 64.7 kcal/100g | Salmon
   "Salmon soy milk stew. High in EPA/DHA omega-3. Low fat, good for joint health and sensitive stomachs."
```

---

## 6. Retrieval Strategy — Vector Similarity

### 6.1 Startup — Load Embedding Matrix

When the MCP server starts, it loads recipe metadata from the CSV and embeddings from the `.npy` file into memory. With 20-30 recipes and 1536 dimensions, this is ~180KB — trivially small. No database query needed.

```python
# retrieval/embeddings.py
import csv, json
import numpy as np

RECIPE_MATRIX: np.ndarray | None = None  # shape: (N_recipes, 1536), pre-normalized
RECIPE_IDS: list[int] = []
RECIPE_METADATA: dict[int, dict] = {}    # id → full recipe row from CSV

def load_recipe_matrix(csv_path: str, npy_path: str, ids_path: str) -> None:
    """Called once at MCP server startup. No async needed — pure file I/O."""
    global RECIPE_MATRIX, RECIPE_IDS, RECIPE_METADATA

    # Load metadata from CSV
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = int(row["id"])
            RECIPE_METADATA[rid] = row

    # Load pre-computed embedding matrix
    RECIPE_IDS = json.loads(open(ids_path).read())
    matrix = np.load(npy_path)           # shape: (N, 1536), float32

    # Normalize once at startup for fast cosine similarity via dot product
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    RECIPE_MATRIX = matrix / norms
```

### 6.2 Per-Request Retrieval Flow

```
Constants:
  TOP_K = 15              # High recall: consider top 15 candidates before filtering
  MIN_SIMILARITY = 0.55   # Starting threshold. Tune after evaluation tests.
                          # Below this → result is too weak to show as a card.

──────────────────────────────────────────────────────────────────────────

1. Build query string (pure Python, no LLM):
   ─────────────────────────────────────────
   "{life_stage} dog, {health_concerns joined}, {user query}"
   Example: "adult dog, joint pain coat care, user wants salmon"

2. Embed query string (~100ms, one OpenAI API call):
   ─────────────────────────────────────────────────
   query_vector = await embed(query_text)   # POST to OpenAI embeddings API
   query_vector = query_vector / norm       # normalize

3. Cosine similarity against ALL recipes in memory (~1ms):
   ─────────────────────────────────────────────────────
   scores = RECIPE_MATRIX @ query_vector    # dot product of normalized = cosine sim
   ranked_indices = argsort(scores)[::-1]  # highest score first

4. Take top K candidates (high recall):
   ─────────────────────────────────────
   top_k = ranked_indices[:TOP_K]          # TOP_K=15, keeps high-recall candidates
   candidate_ids = [RECIPE_IDS[i] for i in top_k]
   candidate_scores = {RECIPE_IDS[i]: float(scores[i]) for i in top_k}
   # Look up metadata from in-memory dict — no DB query
   recipes = [RECIPE_METADATA[rid] for rid in candidate_ids if rid in RECIPE_METADATA]

5. Hard filters (Python, deterministic, cannot be bypassed by LLM):
   ─────────────────────────────────────────────────────────────────
   filtered = []
   for recipe in recipes:          # already ordered by cosine score (step 3)
       if recipe["is_active"] != "true":            continue  # inactive recipe
       if not species_match(recipe, species):       continue  # must be dog in v1
       if allergen_overlap(recipe, allergens):      continue  # SAFETY — always excluded
       if not life_stage_match(recipe, life_stage): continue
       filtered.append(recipe)

6. Minimum similarity threshold (precision gate):
   ────────────────────────────────────────────────
   strong = [r for r in filtered if candidate_scores[r["id"]] >= MIN_SIMILARITY]
   # If no result passes → return empty → fallback text. Never show weak results.

6.5 Re-rank by health signal coverage:
   ────────────────────────────────────
   def compute_health_tag_coverage(recipe: dict, tool_params: dict) -> float:
       """Fraction of pet's active health signals that appear in recipe's health_tags."""
       recipe_tags = set(recipe["health_tags"].split(","))  # ["#高たんぱく", "#低脂質"]
       pet_signals = derive_health_signals(tool_params)     # ["#関節ケア", "#水分補給"]
       if not pet_signals:
           return 0.0
       return len(recipe_tags & pet_signals) / len(pet_signals)

   def compute_final_score(cosine_sim: float, tag_coverage: float) -> float:
       return 0.7 * cosine_sim + 0.3 * tag_coverage

   # Re-sort strong candidates by final_score
   strong.sort(
       key=lambda r: compute_final_score(
           candidate_scores[r["id"]],
           compute_health_tag_coverage(r, tool_params)
       ),
       reverse=True
   )

   # Rationale: cosine similarity ranks by semantic proximity to the query.
   # Health tag coverage ensures a recipe with a slightly lower cosine score
   # but exactly matching health signals (e.g. #関節ケア for a dog with arthritis)
   # ranks above a semantically close but less relevant match.
   # 70/30 weighting keeps semantic match primary; health signals break ties.

7. Diversity — max 1 recipe per primary_protein:
   ──────────────────────────────────────────────
   seen_proteins = set()
   diverse = []
   for recipe in strong:           # now sorted by final_score
       protein = recipe["primary_protein"]  # None/empty for carb-only recipes
       if protein and protein in seen_proteins:
           continue
       if protein:
           seen_proteins.add(protein)
       diverse.append(recipe)
       if len(diverse) == 3:
           break

8. Return top ≤ 3 recipes (or empty → fallback)
```

### Threshold Tuning

`MIN_SIMILARITY = 0.55` is a starting point. After running evaluation tests T1–T8:
- If T3/T4 return weak irrelevant recipes → raise threshold (0.60–0.65)
- If T1/T7 return empty when they should match → lower threshold (0.45–0.50)

With only 30 recipes the fallback will be common and that is expected and correct behavior.

### 6.3 Allergen Hard Filter — Safety Critical

```python
# retrieval/filters.py

def allergen_overlap(recipe: dict, pet_allergens: list[str]) -> bool:
    """
    Returns True if the recipe contains any ingredient the pet is allergic to.
    True = recipe must be excluded.
    
    SAFETY RULE: This filter is always Python-only. The LLM never decides this.
    """
    recipe_tags = {tag.lower() for tag in recipe["allergen_tags"]}
    pet_allergens_lower = {a.lower() for a in pet_allergens}
    return bool(recipe_tags & pet_allergens_lower)
```

### 6.4 Embedding Text per Recipe

The text we embed for each recipe is constructed at ingest time:

```python
# scripts/ingest_recipes.py

def build_embed_text(recipe: dict) -> str:
    """
    Build the text we embed per recipe. Japanese-primary since recipes are JA-only.
    We include a short English label of the primary protein + health tags so that
    English queries ("salmon recipe", "low fat food") also match correctly.
    """
    health = recipe["health_tags"].replace("#", "").replace(",", " ")
    return (
        f"{recipe['title_ja']}. "
        f"食材: {recipe['ingredients_text']}. "
        f"調理方法: {recipe['cooking_method']}. "
        f"健康効果: {health}. "
        f"ライフステージ: {recipe['life_stage']}. "
        f"食事タイプ: {recipe['meal_type']}. "
        f"{recipe['description']}"
    )
```

> Using Japanese-primary text since the recipe data is Japanese. `text-embedding-3-small` handles Japanese natively — no need for English translation in the embedding text. English queries like "salmon" will still match because the model maps cross-lingual semantics.

### 6.5 Query Text per Request

Built entirely in Python from the pet's active_profile data. No LLM involved. The richer this text is, the better the semantic match.

**Pet data fields used** (from active_profile + AALDA):

| Field | Source | Maps to |
|-------|--------|---------|
| `life_stage` | AALDA (computed from DOB) | "成犬", "子犬", "シニア" |
| `known_conditions` | active_profile | arthritis→関節ケア, obesity→ダイエット, skin→毛並みケア, kidney→シニアケア, pancreatitis/IBD→低脂質 |
| `body_condition_score` | AALDA | BCS ≥ 6 → "ダイエット, 太り気味" |
| `weight_trend` | active_profile | "gaining" → "体重が増加傾向" |
| `water_intake` | active_profile | "low" → "水分補給が必要" |
| `appetite_changes` | active_profile | "poor" → "食欲が落ちている, 食べムラ" |
| `activity_level` | AALDA | 4-5 → "高たんぱく", 1 → "ダイエット" |
| `stool_condition` | active_profile | "loose" → "消化しやすい, 低脂質" |
| `symptoms` | active_profile | coat_shedding→毛並みケア, joint_stiffness→関節ケア |
| `age_related_concerns` | active_profile | senior→シニアケア |
| allergens | 3 fields (see 9.2) | Hard filter only — NOT in query text |
| species | AALDA | Hard filter only — NOT in query text |

```python
# retrieval/query_builder.py

CONDITION_MAP = {
    "arthritis": "関節ケア, 関節の炎症サポート",
    "joint": "関節ケア",
    "obesity": "ダイエット, 体重管理, 低カロリー",
    "overweight": "ダイエット, 体重管理",
    "skin": "毛並みケア, 皮膚ケア",
    "coat": "毛並みケア, 被毛サポート",
    "kidney": "腎臓ケア, 低リン, シニアケア",
    "pancreatitis": "低脂質, 膵炎対応, お腹が弱い",
    "ibd": "消化しやすい, 胃腸が弱い, 低脂質",
    "diabetes": "低カロリー, 血糖管理",
    "digestive": "消化しやすい, 低脂質",
}

SYMPTOM_MAP = {
    "coat_shedding": "被毛が抜ける, 毛並みケア",
    "joint_stiffness": "関節が固い, 関節ケア",
    "low_energy": "元気がない, 栄養補給",
    "itching": "皮膚のかゆみ, 毛並みケア",
}

def build_query_text(
    user_message: str,
    life_stage: str,
    known_conditions: list[str],
    body_condition_score: int | None,
    weight_trend: str | None,
    water_intake: str | None,
    appetite: str | None,
    activity_level: int | None,
    stool_condition: str | None,
    symptoms: list[str],
    age_related_concerns: list[str],
) -> str:
    parts = [f"{life_stage}の犬"]
    health_signals = []

    for condition in known_conditions:
        key = condition.lower()
        for keyword, signal in CONDITION_MAP.items():
            if keyword in key:
                health_signals.append(signal)

    if body_condition_score and body_condition_score >= 6:
        health_signals.append("太り気味, ダイエット, 体重管理が必要")
    if weight_trend == "gaining":
        health_signals.append("体重が増加傾向, カロリー制限")
    if water_intake == "low":
        health_signals.append("水分補給が必要, 水をあまり飲まない")
    if appetite == "poor":
        health_signals.append("食欲が落ちている, 食べムラ, 食いつきが悪い")
    if activity_level:
        if activity_level >= 4:
            health_signals.append("活動量が多い, 筋肉維持, 高たんぱく")
        elif activity_level == 1:
            health_signals.append("運動量が少ない, 低カロリー")
    if stool_condition == "loose":
        health_signals.append("消化器が弱い, お腹が弱い, 低脂質")
    for s in symptoms:
        if s in SYMPTOM_MAP:
            health_signals.append(SYMPTOM_MAP[s])
    if "senior" in age_related_concerns or life_stage == "シニア":
        health_signals.append("シニア犬のサポート, シニアケア")

    if health_signals:
        parts.append(f"健康上の懸念: {', '.join(set(health_signals))}")

    parts.append(f"ユーザーのメッセージ: {user_message}")
    return "。".join(parts)
```

**Example output:**
```
シニアの犬。
健康上の懸念: 関節ケア, 関節の炎症サポート, シニアケア, 水分補給が必要, 食欲が落ちている, 食べムラ。
ユーザーのメッセージ: 何かおすすめのレシピを教えてください。
```
This scores highest against recipes with `#関節ケア`, `#水分補給`, `#食べムラ対策` — a multi-signal semantic match.

---

## 7. Ingest Script (One-Time, Manual)

Run manually after:
1. All recipes have descriptions in `backend/data/recipes_embedding.csv`
2. 10 new recipes (slots 21-30) are added to the CSV

The script reads the CSV, calls OpenAI embeddings API once per recipe, and writes two output files into `mcp-server/data/`.

```python
# scripts/ingest_recipes.py

import csv
import json
import asyncio
import numpy as np
from openai import AsyncOpenAI
from retrieval.embeddings import build_embed_text

CSV_PATH = "../../backend/data/recipes_embedding.csv"
OUT_NPY  = "data/recipe_vectors.npy"
OUT_IDS  = "data/recipe_ids.json"

async def ingest_all_recipes():
    """
    Read recipes_embedding.csv → embed each → save recipe_vectors.npy + recipe_ids.json.
    Safe to re-run: overwrites output files each time.
    """
    client = AsyncOpenAI()

    with open(CSV_PATH, encoding="utf-8") as f:
        recipes = [r for r in csv.DictReader(f) if r["is_active"] == "true"]

    print(f"Embedding {len(recipes)} recipes...")

    vectors = []
    ids = []
    for recipe in recipes:
        text = build_embed_text(recipe)
        response = await client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        vector = response.data[0].embedding   # list[float], length 1536
        vectors.append(vector)
        ids.append(int(recipe["id"]))
        print(f"  ✓ Recipe {recipe['id']}: {recipe['title_ja']}")

    matrix = np.array(vectors, dtype=np.float32)  # shape: (N, 1536)
    np.save(OUT_NPY, matrix)
    with open(OUT_IDS, "w") as f:
        json.dump(ids, f)

    print(f"Saved {len(ids)} embeddings → {OUT_NPY}, {OUT_IDS}")
    print("Restart MCP server to load the new matrix.")

if __name__ == "__main__":
    asyncio.run(ingest_all_recipes())
```

> **Cost estimate**: 20-30 recipes × ~150 tokens each = ~4,000 tokens total. At $0.02/M tokens for `text-embedding-3-small`: effectively free.

---

## 8. Intent Classification — Changes Required

### Current State

`IntentClassifier` returns: `food | health | general | untrusted`

Current `food` intent is broad — it fires for both:
- "Is chicken okay for my dog?" (general nutrition question → text answer only)
- "Show me chicken recipes for my dog" (recipe request → tool call)

The PRD (Section 10.2, 12.1) requires these two be handled differently. Calling `get_recipes` on a pure nutrition question would be wasteful and potentially show recipe cards when the user wanted an explanation.

### Decision: Narrow `food` to Recipe-Seeking Intent Only

**`food` intent** = user is asking for concrete recipe options, meal ideas, or wants to cook something specific. Triggers `get_recipes` tool call.

**General nutrition questions** = fall to `general` intent. ConversationAgent answers with text. No tool call.

```
food (triggers get_recipes):
  ✓ "レシピを教えて" — show me recipes
  ✓ "ルナに何を作ればいい?" — what can I make for Luna?
  ✓ "サーモンのレシピある?" — any salmon recipes?
  ✓ "食事のアイデアを教えて" — give me meal ideas
  ✓ "チキンが入ってるご飯は?" — food with chicken?

general (text only, no tool):
  ✗ "チキンは犬にいいの?" — is chicken okay for my dog?
  ✗ "タンパク質はなぜ必要?" — why does my dog need protein?
  ✗ "ダイエット食ってどんなもの?" — what is diet food?
```

### Prompt Update (Sketch)

Update the existing IntentClassifier system prompt:

```
"food" — the user is asking for CONCRETE recipe options, meal ideas, or something
to cook for their pet. They want recipe cards or specific meal suggestions.
Examples: "show me recipes", "what can I cook", "any recipe ideas", "meal suggestions for Luna".

Do NOT classify as "food" if the user is asking a general nutrition question
(e.g., "is chicken safe?", "what nutrients does my dog need?", "explain protein").
Those should be classified as "general".
```

### Open Business Question — Food Information Tool

Currently, general nutrition questions ("is chicken okay for my dog?") are answered by ConversationAgent from its training knowledge + pet context. This is reasonable but not grounded in verified sources.

**Future option**: A second tool (`get_food_info`) that queries a reliable nutrition database and returns grounded facts for the ConversationAgent to cite. This would improve answer accuracy and trust.

**v1 decision**: Do nothing for now. ConversationAgent answers nutrition questions from context. Flag for product/business to decide whether a food-info tool is worth building in v2.

---

## 9. FastAPI Backend — Integration Points

### 9.1 MCP Client (new)

A thin client in the FastAPI backend that calls the MCP server when food intent is detected:

```python
# app/services/recipe_client.py

class RecipeClient:
    def __init__(self, mcp_server_url: str):
        self.url = mcp_server_url

    async def get_recipes(
        self,
        query: str,
        pet_profile: PetProfile,
    ) -> list[RecipeCard]:
        """
        Call the MCP server's get_recipes tool.
        Returns empty list on any failure (safe fallback).
        """
        payload = {
            "query": query,
            "species": pet_profile.species,
            "life_stage": pet_profile.life_stage,
            "allergens": pet_profile.allergens,
            "health_concerns": pet_profile.health_concerns,
            "weight_kg": pet_profile.weight_kg,
        }
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.post(f"{self.url}/tools/get_recipes", json=payload)
                data = response.json()
                return data.get("recipes", [])
        except Exception:
            return []   # Silent fallback — never crash chat endpoint
```

### 9.2 `PetProfile` — Allergen Data Source (Three Fields)

**Important finding**: The AALDA API does NOT return allergen data. Allergens come from `active_profile` only.

There are **three distinct fields** in `active_profile` that all feed into the allergen exclusion list:

| field_key | Meaning | How to handle |
|-----------|---------|---------------|
| `allergies` | Confirmed medical food allergy | Hard exclude — always |
| `food_sensitivities` | Suspected sensitivity (unconfirmed) | Hard exclude — for safety |
| `foods_avoided` | Owner preference (not medical) | Hard exclude — respect owner decision |

All three are unioned into one `allergens[]` list passed to the MCP server. The Python hard filter excludes any recipe whose `allergen_tags` overlaps with this list.

```python
def build_allergen_list(active_profile: dict) -> list[str]:
    """Union all three allergen-related fields from active_profile."""
    result = set()
    for field_key in ["allergies", "food_sensitivities", "foods_avoided"]:
        value = active_profile.get(field_key, {}).get("value", "")
        if value:
            # values stored as comma-separated strings e.g. "chicken, beef"
            result.update(v.strip().lower() for v in value.split(","))
    return list(result)
```

**Action item**: Confirm with AALDA team whether an allergy field exists in their API that we are not currently mapping. If yes, add it to `_extract_aalda_facts()` and merge here.

### 9.3 Chat Endpoint Changes (`routes/chat.py`)

```python
# After IntentClassifier returns "food":
recipe_cards = []
if intent == "food":
    pet_profile = build_pet_profile_for_recipes(pet_data, active_profile)
    recipe_cards = await recipe_client.get_recipes(
        query=request.message,
        pet_profile=pet_profile,
    )

# Pass recipe_cards as context to ConversationAgent
state = AgentState(
    ...
    recipe_cards=recipe_cards,   # NEW field
)
```

### 9.4 ConversationAgent — Recipe Context Injection

When `recipe_cards` is non-empty, inject into the system prompt:

```
RECIPE RESULTS:
The following curated recipes were retrieved for {pet_name}:

1. {title_ja} | {kcal_per_100g} kcal/100g | Protein: {primary_protein}
   {description}

2. ...

3. ...

Generate a short, warm intro (1-2 sentences) in the user's language explaining
why these recipes suit {pet_name}'s profile.
Do NOT invent additional recipes.
Do NOT change the order returned above.
Do NOT mention any recipe not in this list.
```

When `recipe_cards` is empty (fallback):

```
No curated recipes were found that match {pet_name}'s profile and the user's request.
Respond with helpful general food/nutrition advice. You may suggest the user explore
the AnyMall recipe section directly.
```

---

## 10. Response Format Changes

### 10.1 Updated `ChatResponse`

```python
class RecipeCard(BaseModel):
    id: int
    title_ja: str           # Japanese title (only language in recipe data)
    image_url: str          # Shared placeholder URL in v1
    primary_protein: str | None   # "Salmon", "Chicken", None for carb-only
    kcal_per_100g: float | None   # Displayed as a tag on the card
    # Flutter builds deeplink: anymall://recipe/{id} — we do NOT send it

class ChatResponse(BaseModel):
    status: str
    reply: str
    intent: str
    urgency: str
    recipe_cards: list[RecipeCard]   # NEW — always present, empty list when no food intent or fallback
    questions_asked: int
    confidence_score: int
    confidence_color: str
    suggested_questions: list[dict]
    deeplink: str | None
    # ... all existing fields unchanged
```

### 10.2 Response Examples

**With recipe cards:**
```json
{
  "status": "success",
  "reply": "ルナちゃんの関節ケアにぴったりのレシピをご紹介します。特に鮭の豆乳シチューはオメガ3が豊富でおすすめです！",
  "intent": "food",
  "recipe_cards": [
    {
      "id": 16,
      "title_ja": "鮭の豆乳シチュー",
      "image_url": "https://placeholder.anymall.com/recipe-default.jpg",
      "primary_protein": "Salmon",
      "kcal_per_100g": 64.7
    },
    {
      "id": 8,
      "title_ja": "白菜とツナのうま煮",
      "image_url": "https://placeholder.anymall.com/recipe-default.jpg",
      "primary_protein": "Tuna",
      "kcal_per_100g": 48.6
    }
  ]
}
```

**Fallback — no match above threshold:**
```json
{
  "status": "success",
  "reply": "ルナちゃんにぴったりのキュレーションレシピが見つかりませんでした。レシピセクションから直接探してみてください。",
  "intent": "food",
  "recipe_cards": []
}
```

**General nutrition question — text only:**
```json
{
  "status": "success",
  "reply": "チキンは一般的に犬にとって良質なタンパク質源です。ただしルナちゃんに鶏アレルギーがある場合はご注意ください。",
  "intent": "general",
  "recipe_cards": []
}
```

---

## 11. Pet Scope Handling (v1)

| Pet selection | Behavior |
|--------------|----------|
| Pet A only | Filter and rank for Pet A's profile |
| Pet B only | Filter and rank for Pet B's profile |
| Both | Apply **union of both pets' allergen lists** as the exclusion set. Return up to 3 recipes safe for both pets. If 0 pass → fallback text. |
| No pet selected | Cannot occur in v1 (guarded by existing chat endpoint logic) |

**"Both" example**: Pet A allergic to chicken, Pet B allergic to soy → exclude any recipe with Chicken OR Soy in `allergen_tags`. Return whatever passes. Return both pets' names in the ConversationAgent context so the reply addresses both.

> Since all 20-30 recipes are dog-only in v1, "both pets" only makes sense for two dogs. If one pet is a cat, the cat will naturally have 0 matching recipes (species filter) and we fallback to dog-only results with a note.

---

## 12. Evaluation Tests

Run these after the first ingest to validate retrieval quality. These are pass/fail checks, not metrics.

| Test | Input | Pass condition |
|------|-------|---------------|
| T1 — Ingredient match | "something with salmon", adult dog, no allergens | All results have `primary_protein = "Salmon"` or `"Salmon"` in ingredient_tags |
| T2 — Allergen filter (SAFETY) | any query, dog allergic to chicken | Zero results have `"Chicken"` in allergen_tags |
| T3 — Semantic query | "light and easy on the stomach", adult dog | ≥2 of 3 results have `#LowFat` or `fat_pct < 5` |
| T4 — Health tag match | "good for joints", adult dog | ≥2 of 3 have `#JointCare` in health_tags |
| T5 — Diet intent | "diet food", adult dog | ≥2 of 3 have `#Diet` or `#LowFat` |
| T6 — Diversity | any query, dog with no restrictions | Top 3 have different `primary_protein` values |
| T7 — Picky eater | "my dog is a picky eater", adult dog | ≥2 of 3 have `#PickyEatingSupport` |
| T8 — Japanese query | "サーモンが入ったレシピ" | Same pass as T1 (tests multilingual embedding) |

If T3 or T4 consistently fail, consider upgrading to `text-embedding-3-large`.

---

## 13. Implementation Phases

### Phase 1 — Data Preparation (no code) — Status: Done
- [x] Write `description` for all 20 recipes (content work) — in `backend/data/recipes_embedding.csv`
- [x] Assign `primary_protein` for all 20 recipes — in CSV
- [x] Add `image_url` for all recipes — shared placeholder in CSV
- [x] Finalize `life_stage` (default: `"adult,all"`) — in CSV
- [ ] Add 10 more recipes (slots 21-30) to CSV — see `recipe-data-enrichment-task.md`

### Phase 2 — MCP Server
- [ ] Set up `mcp-server/` folder structure
- [ ] `config.py` — settings (OPENAI_API_KEY, PORT, CSV_PATH)
- [ ] `retrieval/query_builder.py` — `build_query_text()` from pet signals
- [ ] `retrieval/embeddings.py` — `embed()` + `load_recipe_matrix()` from `.npy` file
- [ ] `retrieval/filters.py` — allergen, species, life_stage hard filters
- [ ] `retrieval/similarity.py` — cosine similarity, `compute_final_score()`, diversity selection
- [ ] `tools/get_recipes.py` — main retrieval logic (steps 1-8)
- [ ] `server.py` — MCP tool registration, startup file loader
- [ ] `scripts/ingest_recipes.py` — read CSV → embed → save `.npy` + `.json`
- [ ] Run ingest: `python scripts/ingest_recipes.py`

### Phase 3 — FastAPI Integration
- [ ] `app/services/recipe_client.py` — MCP server HTTP client
- [ ] `app/agents/state.py` — add `recipe_cards` to `AgentState`
- [ ] `app/agents/conversation.py` — recipe context injection in system prompt
- [ ] `app/agents/intent_classifier.py` — prompt update for recipe detection
- [ ] `app/routes/chat.py` — wire up recipe client call
- [ ] `app/types.py` — `RecipeCard` type, update `ChatResponse`

### Phase 4 — Testing & Evaluation
- [ ] Run evaluation tests T1–T8
- [ ] Manual QA: test with real pet profiles (allergic to chicken, joint issues, etc.)
- [ ] Load test: verify MCP server response time ≤ 500ms total

---

## 14. Open Questions (To Resolve Before Coding)

| # | Question | Decision |
|---|----------|---------|
| Q1 | MCP transport | **HTTP** — only viable for production AWS deployment |
| Q2 | Repo location | **Separate repo** — own codebase, own deployment |
| Q3 | AALDA allergen fields | **Not returned by AALDA** — use `active_profile` only. Confirm with AALDA team if allergy field exists and we're missing it. |
| Q4 | Both pets — one set or two? | **One merged set** — union allergen exclusion, return up to 3 safe for both |
| Q5 | Image URL | **Single shared placeholder** — same URL for all recipes in v1 |
| Q6 | Serving amount | **Not included** — recipe card only has id, title_ja, image_url |
| Q7 | Deeplink | **Flutter builds it from id** — we don't send a deeplink field |
| Q8 | 20 recipes, not 30 | **We add 10 more ourselves** to enrich test data. Total target ~30. |
| Q9 | Display language | **Japanese (title_ja)** — recipes only available in Japanese |
| Q10 | docker-compose | **N/A** — separate repo has its own docker-compose |

**One remaining open question**: Q3 — does AALDA have an allergy field we are not mapping? Check with AALDA team.

---

## 15. Constraints & Non-Goals (v1)

**v1 scope:**
- Dogs only (data constraint — all 30 recipes are dog recipes)
- Up to 3 recipe cards
- Non-streaming response
- No follow-up refinement ("show more", "no rice")
- Manual recipe ingest (no admin panel)
- Dummy images — single shared placeholder URL
- Both-pet: one merged set, union allergen exclusion

**Out of scope for v1:**
- Cat/other species recipes
- Follow-up recipe filtering ("none with chicken", "show more")
- Streaming response
- Recipe rating or feedback
- Automatic re-embed when recipe is edited
- pgvector (not needed for 20 recipes)
- Caching recipe results in Valkey

---

*Document version: 0.3 — storage architecture finalized (CSV + numpy, no DB for v1), re-ranking added, stale sections removed*
