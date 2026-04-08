"""
Smoke tests for the Recipe MCP Server — v2 interface (4 params).

Tool accepts: query (str), species (str), life_stage (str), allergens (list[str])
All health context (conditions, breed, symptoms, etc.) is encoded inside the query string.

Run with:
    python test_server.py

Server must already be running:
    python server.py
"""

import asyncio
import json
import sys

# Force UTF-8 output on Windows (console defaults to CP1252 which breaks Japanese)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession

SERVER_URL = "http://localhost:8001/mcp"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

async def call(session: ClientSession, label: str, params: dict) -> dict:
    print(f"\n{'='*62}")
    print(f"  {label}")
    print(f"  query     : {params['query'][:90]}")
    print(f"  species   : {params['species']}  |  life_stage: {params['life_stage']}")
    print(f"  allergens : {params['allergens']}")
    print(f"{'='*62}")

    try:
        result = await session.call_tool("get_recipes", params)
        data = json.loads(result.content[0].text)
    except Exception as e:
        print(f"  ERROR: {e}")
        return {"recipes": [], "match_count": 0, "fallback": True, "_error": str(e)}

    print(f"  fallback  : {data['fallback']}")
    print(f"  count     : {data['match_count']}")
    for r in data["recipes"]:
        print(
            f"  [{r['id']:>2}] score={r['similarity_score']:.4f}  "
            f"{r['title_ja']:<22}  protein={r['primary_protein'] or '-':>6}  "
            f"allergens={r['allergen_tags']}"
        )
    return data


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

async def run_tests():
    async with streamablehttp_client(SERVER_URL) as (r, w, _):
        async with ClientSession(r, w) as session:
            await session.initialize()

            # ------------------------------------------------------------------
            # T1 — Salmon ingredient request
            # Health context: adult dog, arthritis, joint stiffness
            # Query encodes conditions; user asked for salmon specifically
            # ------------------------------------------------------------------
            t1 = await call(session, "T1 — Salmon request (adult, arthritis, joint stiffness)", {
                "query":      "成犬。関節ケア、関節の炎症サポート。サーモンが入ったレシピを教えて",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # T2 — Allergen hard filter: chicken allergy
            # Must return ZERO recipes whose allergen_tags contain 鶏肉
            # ------------------------------------------------------------------
            t2 = await call(session, "T2 — Allergen filter: chicken allergy → no 鶏肉 in results", {
                "query":      "成犬のおすすめレシピを教えてください",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  ["鶏肉"],
            })

            # ------------------------------------------------------------------
            # T3 — Semantic: digestive / easy on stomach
            # Health context: loose stool, digestive condition
            # ------------------------------------------------------------------
            t3 = await call(session, "T3 — Digestive: easy on stomach, loose stool", {
                "query":      "成犬。消化しやすい、胃腸が弱い、低脂質。胃腸にやさしいレシピを教えて",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # T4 — Health tag: joint care
            # ------------------------------------------------------------------
            t4 = await call(session, "T4 — Joint care (arthritis, joint_stiffness)", {
                "query":      "成犬。関節ケア、関節の炎症サポート。関節に良いレシピを教えて",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # T5 — Senior dog, skin and coat care
            # ------------------------------------------------------------------
            t5 = await call(session, "T5 — Senior Shiba Inu, skin care, low water intake", {
                "query":      "シニアの柴犬。皮膚ケア、毛並みケア、水分補給が必要。シニア犬向けレシピを教えて",
                "species":    "dog",
                "life_stage": "senior",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # T6 — Diversity: top 3 must have different proteins
            # ------------------------------------------------------------------
            t6 = await call(session, "T6 — Protein diversity: top 3 must differ", {
                "query":      "成犬のバランスの良いおすすめレシピを教えてください",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # T7 — Picky eater / poor appetite
            # ------------------------------------------------------------------
            t7 = await call(session, "T7 — Picky eater (poor appetite, 食欲不振)", {
                "query":      "成犬。食欲不振、食べムラ、食いつきが悪い。食べやすいレシピを教えて",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # T8 — Fallback: all allergens → must return fallback=true
            # Excludes all common proteins → should trigger fallback
            # ------------------------------------------------------------------
            t8 = await call(session, "T8 — Fallback: all proteins excluded by allergens", {
                "query":      "成犬のおすすめレシピを教えてください",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  ["鶏肉", "豚肉", "牛肉", "まぐろ", "さば", "鮭", "卵", "大豆"],
            })

            # ------------------------------------------------------------------
            # T9 — Overweight dog, diet recipes
            # ------------------------------------------------------------------
            t9 = await call(session, "T9 — Overweight dog (BCS=7, weight gaining, diet)", {
                "query":      "成犬。太り気味、ダイエット、体重管理、低カロリー。ダイエットレシピを教えて",
                "species":    "dog",
                "life_stage": "adult",
                "allergens":  [],
            })

            # ------------------------------------------------------------------
            # Pass / Fail summary
            # ------------------------------------------------------------------
            print(f"\n{'='*62}")
            print("  PASS / FAIL SUMMARY")
            print(f"{'='*62}")

            checks = []

            # T1: salmon returns results
            checks.append(("T1 — Salmon query returns recipes", not t1["fallback"]))

            # T2: allergen filter — no recipe with 鶏肉 in allergen_tags
            chicken_in_results = any(
                "鶏肉" in (r.get("allergen_tags") or "")
                for r in t2["recipes"]
            )
            checks.append(("T2 — Chicken allergen excluded from results", not chicken_in_results))

            # T3: digestive returns results
            checks.append(("T3 — Digestive query returns recipes", not t3["fallback"]))

            # T4: joint care returns results
            checks.append(("T4 — Joint care query returns recipes", not t4["fallback"]))

            # T5: senior skin care returns results
            checks.append(("T5 — Senior skin care returns recipes", not t5["fallback"]))

            # T6: protein diversity — no duplicate primary_protein in top 3
            proteins = [r.get("primary_protein") or f"__none_{i}" for i, r in enumerate(t6["recipes"])]
            checks.append(("T6 — No duplicate proteins in top 3", len(proteins) == len(set(proteins))))

            # T7: picky eater returns results
            checks.append(("T7 — Picky eater query returns recipes", not t7["fallback"]))

            # T8: all-allergens fallback triggers correctly
            checks.append(("T8 — All proteins excluded → fallback=true", t8["fallback"]))

            # T9: diet query returns results
            checks.append(("T9 — Diet/overweight query returns recipes", not t9["fallback"]))

            passed = 0
            for label, ok in checks:
                status = "PASS" if ok else "FAIL"
                marker = "  " if ok else "!!"
                print(f"  [{status}] {marker} {label}")
                if ok:
                    passed += 1

            print(f"\n  {passed}/{len(checks)} tests passed")
            print()

            if passed < len(checks):
                print("  Failing tests indicate one of:")
                print("  1. Server not running — start with: python server.py")
                print("  2. Matrix not loaded — run: python scripts/ingest_recipes.py")
                print("  3. AnyMall is passing extra params → check MCP call site")
                print("     (v2 accepts ONLY: query, species, life_stage, allergens)")
                print()
                sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_tests())
