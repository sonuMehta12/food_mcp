# Recipe MCP Server — API Contract (v2)

> **Breaking change from v1**: The tool now accepts 4 parameters instead of 14.
> AnyMall is responsible for building the enriched `query` string.
> See the [Migration Guide](#migration-guide) at the bottom of this document.

---

## Transport

| Property | Value |
|----------|-------|
| Protocol | MCP Streamable HTTP |
| Default URL | `http://localhost:8001/mcp` |
| Tool name | `get_recipes` |
| Method | MCP tool call (not a plain HTTP POST) |

---

## Request Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `query` | `string` | Yes | Enriched natural-language string. AnyMall builds this from the pet profile + user message. See [How to Build the Query](#how-to-build-the-query). |
| `species` | `string` | Yes | Pet species. Hard filter only. Accepts `"dog"`, `"cat"`, `"犬"`, `"猫"`. Default: `"dog"`. |
| `life_stage` | `string` | Yes | Pet life stage. Hard filter only. Accepts `"puppy"`, `"adult"`, `"senior"`, `"子犬"`, `"成犬"`, `"シニア"`. Default: `"adult"`. |
| `allergens` | `string[]` | Yes | Japanese ingredient names to hard-exclude. Safety-critical — always enforced in Python. Pass `[]` if no known allergens. |

**All other pet health data (conditions, breed, BCS, water intake, appetite, etc.)
must be included in the `query` string — not as separate parameters.**

---

## How to Build the Query

The `query` string is the only channel for conveying the pet's health context to the
retrieval engine. Build it in AnyMall before calling the tool.

**Approach**: Use **GPT-5.4 nano** to build the query. Pass the pet profile as structured
English fields — nano translates and formats them into a natural Japanese string that matches
the recipe database vocabulary. No lookup tables, no manual mapping maintenance.

**Why not a translation API (Google Translate / DeepL)?**
Translation APIs receive bare strings with no context. `"poor"` → `"まずい"` (wrong) instead
of `"食欲不振"` (correct). GPT-5.4 nano understands field names as context and produces
domain-correct Japanese at ~$0.14/1k calls with ~80–200ms added latency.

---

### Query Context Design

The query must encode three layers of context, weighted by priority:

```
Priority 1 — User's explicit intent    "show me salmon recipes", "something light"
Priority 2 — Active health signals     known_conditions, symptoms, physiological flags
Priority 3 — Background profile        breed traits, life stage defaults
```

**What to pass and why:**

| Context | Source in AnyMall | Why it matters |
|---|---|---|
| User's current message | `user_message` | Primary intent — what they actually asked for |
| Last 1–2 conversation turns | `conversation_history[-2:]` | User may have stated intent earlier ("my dog limps") without repeating it now |
| Life stage | `active_profile.life_stage` | Changes vocabulary entirely — 子犬 vs シニア |
| Breed | `pet_profile.breed` | Implies typical health concerns (Golden Retriever → joint risk) |
| Known conditions | `active_profile.known_conditions` | Explicit health state — always include |
| Active symptoms | `active_profile.symptoms` | Current issues — highest retrieval signal |
| Appetite / water / stool | `active_profile.*` | Physiological flags that map to recipe categories |
| BCS / weight trend / activity | `active_profile.*` | Secondary diet signals |
| **Allergens** | — | **Never include** — handled as a separate Python hard filter |

**Why allergens must NOT appear in the query:**
The embedding model scores by vocabulary overlap. Including `"鶏肉なし"` in the query
increases cosine similarity to chicken recipes (the word `鶏肉` appears in those recipes).
Always pass allergens as the separate `allergens` parameter, never in the query string.

---

### Reference Implementation (add to AnyMall backend)

Add `build_recipe_query()` to `backend/app/services/recipe_fetcher.py`.
The function is `async` — it makes one GPT-5.4 nano call per food intent request.

```python
async def build_recipe_query(
    user_message: str,
    pet_profile,
    active_profile,
    conversation_history: list[dict] | None = None,
) -> str:
    """
    Build an enriched Japanese query string for the Recipe MCP server.

    Context-aware: weighs user intent > active symptoms > breed/life stage.
    Uses GPT-5.4 nano (~80-200ms, ~$0.14/1k calls).

    Args:
        user_message:          The user's current chat message.
        pet_profile:           Static pet identity (species, breed, allergens).
        active_profile:        Dynamic facts (conditions, symptoms, BCS, appetite, etc.)
                               as written by the Aggregator.
        conversation_history:  Last 1-2 turns from the chat session (optional).
                               Format: [{"role": "user"|"assistant", "content": "..."}]
    """

    # ── Recent conversation context (last 2 turns, truncated to avoid token bloat) ──
    recent_context = ""
    if conversation_history:
        last_two = conversation_history[-2:]
        turns = "\n".join(
            f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content'][:120]}"
            for t in last_two
        )
        recent_context = f"\n\nRecent conversation (for context only):\n{turns}"

    # ── Pet profile fields — only pass non-empty values ──
    profile_lines = [
        f"Species: {pet_profile.species or 'dog'}",
        f"Life stage: {getattr(active_profile, 'life_stage', None) or pet_profile.life_stage or 'adult'}",
    ]
    if getattr(pet_profile, "breed", None):
        profile_lines.append(f"Breed: {pet_profile.breed}")
    if getattr(active_profile, "known_conditions", None):
        profile_lines.append(f"Known conditions: {', '.join(active_profile.known_conditions)}")
    if getattr(active_profile, "symptoms", None):
        profile_lines.append(f"Active symptoms: {', '.join(active_profile.symptoms)}")
    if getattr(active_profile, "appetite", None):
        profile_lines.append(f"Appetite: {active_profile.appetite}")
    if getattr(active_profile, "water_intake", None):
        profile_lines.append(f"Water intake: {active_profile.water_intake}")
    if getattr(active_profile, "stool_condition", None):
        profile_lines.append(f"Stool condition: {active_profile.stool_condition}")
    bcs = getattr(active_profile, "body_condition_score", None)
    if bcs is not None:
        profile_lines.append(f"Body condition score: {bcs}/9  (5=ideal, >6=overweight)")
    if getattr(active_profile, "weight_trend", None):
        profile_lines.append(f"Weight trend: {active_profile.weight_trend}")
    activity = getattr(active_profile, "activity_level", None)
    if activity is not None:
        profile_lines.append(f"Activity level: {activity}/5")

    # ── System prompt: role + output rules + vocabulary hint ──
    system_prompt = """\
You build Japanese semantic search queries for a pet food recipe database.

Output rules:
- Return a single natural Japanese string, 40-100 characters
- No explanation, no quotes, no English words
- Prioritise in this order: user's explicit food request → active health symptoms → breed/life stage
- If the user mentioned a specific ingredient or meal type, always include it

Use this recipe database vocabulary (these terms appear in recipe health tags — prefer them):
関節ケア, 皮膚ケア, 毛並みケア, 低脂質, 高たんぱく, ダイエット, 水分補給,
シニアケア, 消化しやすい, 体重管理, 低カロリー, 食欲不振, 筋肉維持, 腎臓ケア

Do NOT include allergen ingredient names in the query — those are filtered separately."""

    # ── User prompt: profile + recent context + current message ──
    user_prompt = (
        f"Pet profile:\n{chr(10).join(profile_lines)}"
        f"{recent_context}"
        f"\n\nUser's current message: {user_message}"
    )

    response = await openai_client.chat.completions.create(
        model="gpt-5.4-nano",
        temperature=0.0,
        max_tokens=150,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    )
    return response.choices[0].message.content.strip()
```

---

### Example Queries (GPT-5.4 nano output)

**Senior Golden Retriever, arthritis, BCS=7 — same pet, different user messages:**

| User message | Query produced |
|---|---|
| "おすすめは？" | `"シニアのゴールデンレトリバー。関節ケア、ダイエット、体重管理。シニア犬向けおすすめレシピ"` |
| "鮭が好きなんですが" | `"鮭を使ったシニア犬向けレシピ。関節ケア、低カロリー"` |
| "食欲がない" | `"シニア犬の食欲不振。関節ケア、消化しやすく食べやすいレシピ"` |
| "軽いものが食べたい" | `"シニアのゴールデンレトリバー向け低カロリー軽食。関節ケア"` |

The user intent shifts the query focus. Health context stays anchored.

**Adult Shiba Inu, skin condition, low water intake:**
```
"成犬の柴犬。皮膚ケア、毛並みケア。水分補給が必要。毛並みに良いレシピを教えてください"
```

**Adult dog, no conditions:**
```
"成犬のおすすめレシピを教えてください"
```

---

### Why GPT-5.4 Nano

| | GPT-5.4 nano | Hardcoded mapping | Google Translate |
|---|---|---|---|
| Added latency | ~80–200ms | 0ms | ~50–150ms |
| Cost / 1k calls | ~$0.14 | $0 | ~$2.00 |
| Handles new conditions | Yes (zero maintenance) | No (update tables) | Partial (no context) |
| Domain-correct Japanese | Yes | Yes (if in table) | No (`"poor"` → `"まずい"`) |
| Conversation-aware | Yes | No | No |

**Total pipeline latency with nano:**
GPT-5.4 nano (~150ms) + embed call (~100ms) + cosine retrieval (~1ms) = **~250ms**

---

## Allergen Safety

- `allergens` is a hard filter — recipes whose `allergen_tags` column contains
  any of the listed strings are unconditionally excluded.
- Matching is case-insensitive against the comma-separated `allergen_tags` field.
- The allergen filter runs in Python and is **never delegated to the LLM**.
- Always assemble `allergens` from structured pet profile data, never from
  free-form LLM text.

**Accepted allergen strings** (use exact Japanese ingredient names from the CSV):

```
"鶏肉"  "豚肉"  "牛肉"  "まぐろ"  "さば"  "鮭"  "卵"  "大豆"  "米"
```

---

## Response

```json
{
  "recipes": [
    {
      "id": 16,
      "title_ja": "鮭の豆乳シチュー",
      "image_url": "https://placeholder.anymall.com/recipe-default.jpg",
      "primary_protein": "鮭",
      "ingredients_text": "鮭,豆乳,野菜",
      "meal_type": "スープ",
      "cooking_method": "煮る",
      "kcal_per_100g": 64.7,
      "health_tags": "#高たんぱく,#低脂質,#水分補給,#毛並みケア,#関節ケア,#ダイエット",
      "allergen_tags": "鮭,大豆",
      "species": "dog",
      "life_stage": "adult,all",
      "description": "生鮭と野菜・豆乳で作る低カロリーの栄養豊富なスープレシピです。...",
      "similarity_score": 0.4890
    }
  ],
  "match_count": 3,
  "fallback": false
}
```

### Top-level fields

| Field | Type | Notes |
|-------|------|-------|
| `recipes` | `Recipe[]` | Up to 3 recipes, ordered by cosine similarity (descending) |
| `match_count` | `int` | Length of `recipes` array (0–3) |
| `fallback` | `bool` | `true` if no recipe passed the similarity threshold |

### Recipe fields

| Field | Type | Notes |
|-------|------|-------|
| `id` | `int` | Recipe ID |
| `title_ja` | `string` | Japanese recipe name |
| `image_url` | `string` | Static image URL |
| `primary_protein` | `string \| null` | Main protein; `null` for carb-only recipes |
| `ingredients_text` | `string` | Comma-separated ingredient list |
| `meal_type` | `string` | E.g. `"スープ"`, `"おかず"` |
| `cooking_method` | `string` | E.g. `"煮る"`, `"電子レンジ"` |
| `kcal_per_100g` | `float \| null` | Calorie density |
| `health_tags` | `string` | Comma-separated `#`-prefixed tags — use to display health benefit badges |
| `allergen_tags` | `string` | Comma-separated allergen list — for display/safety warning only |
| `species` | `string` | Always `"dog"` in v1 |
| `life_stage` | `string` | E.g. `"adult,all"` |
| `description` | `string` | Full Japanese description — keep for ConversationAgent context |
| `similarity_score` | `float` | Cosine similarity (0.0–1.0). Strip before sending to Flutter. |

**Strip `similarity_score` before sending to Flutter.**
Keep `description` and `health_tags` in ConversationAgent context but omit from the Flutter `ChatResponse`.

---

## Fallback Behaviour

When `fallback: true`:
- `recipes` is an empty array
- `match_count` is 0
- Happens when: no recipe scores ≥ 0.45 cosine similarity after filtering,
  OR the embedding matrix is not loaded

Treat `fallback: true` as "no match found", not as an error.
Show a generic recommendation UI or ask the user a follow-up question.

---

## Full Call Example (Python MCP client)

```python
import asyncio, json
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession

async def test():
    async with streamablehttp_client("http://localhost:8001/mcp") as (r, w, _):
        async with ClientSession(r, w) as session:
            await session.initialize()

            # Step 1 — AnyMall builds the Japanese query via GPT-5.4 nano
            query = await build_recipe_query(
                user_message="関節に良いレシピを教えて",
                pet_profile=pet_profile,           # species, breed, allergens
                active_profile=active_profile,     # conditions, symptoms, BCS, etc.
                conversation_history=session_history[-2:],
            )
            # query → "シニアのゴールデンレトリバー。関節ケア、ダイエット。関節に良いレシピを教えて"

            # Step 2 — Call MCP with 4 params
            result = await session.call_tool("get_recipes", {
                "query":      query,
                "species":    pet_profile.species or "dog",
                "life_stage": active_profile.life_stage or "adult",
                "allergens":  pet_profile.allergens or [],  # ["鶏肉"] if allergic to chicken
            })
            print(json.loads(result.content[0].text))

asyncio.run(test())
```

---

## What AnyMall Must NOT Do

- Do not call this tool from within an LLM prompt — recipe retrieval is pre-call, not agent tooling
- Do not pass allergens derived from LLM free-text — always use structured pet profile data
- Do not cache responses across different queries or pet profiles — each is a unique embed call
- Do not interpret `fallback: true` as an error
- Do not pass health conditions as separate parameters — they must be in the `query` string

---

## Migration Guide (v1 → v2)

**What changed:**

| v1 (old) | v2 (new) |
|----------|----------|
| 14 parameters | 4 parameters |
| MCP server builds the query | AnyMall builds the query |
| `known_conditions`, `breed`, `appetite`, `water_intake`, `body_condition_score`, `weight_trend`, `stool_condition`, `symptoms`, `age_related_concerns` as separate params | All encoded into `query` string |

**Steps to migrate AnyMall:**

1. Add `build_recipe_query()` to `backend/app/services/recipe_fetcher.py`
   (see [reference implementation above](#reference-implementation-add-to-anymall-backend)).
   It is `async` — uses GPT-5.4 nano to produce a Japanese query string from the pet profile.
   No lookup tables or mapping files needed.

2. Replace the old MCP call:
   ```python
   # OLD — remove this
   result = await session.call_tool("get_recipes", {
       "query": user_message,
       "species": pet_profile.species,
       "life_stage": pet_profile.life_stage,
       "allergens": pet_profile.allergens,
       "known_conditions": pet_profile.known_conditions,
       "body_condition_score": pet_profile.bcs,
       "appetite": pet_profile.appetite,
       # ... 8 more params
   })
   ```

   ```python
   # NEW — use this
   result = await session.call_tool("get_recipes", {
       "query":      build_recipe_query(user_message, pet_profile),
       "species":    pet_profile.species or "dog",
       "life_stage": pet_profile.life_stage or "adult",
       "allergens":  pet_profile.allergens or [],
   })
   ```

3. Parse the response — shape is unchanged, all fields still present.
