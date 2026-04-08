"""
Recipe MCP Server entry point.

Tool interface:
  query:      str        — enriched natural-language query built by AnyMall
  species:    str        — hard filter only ("dog" | "cat")
  life_stage: str        — hard filter only ("puppy" | "adult" | "senior")
  allergens:  list[str]  — SAFETY hard filter, always Python, never LLM

AnyMall is responsible for building the query string with all pet context
(life stage, health conditions, breed, symptoms, user message — all in one string).
This server's only job: embed the query, retrieve matching recipes.
"""

import sys

# Windows ProactorEventLoop fires ConnectionResetError [WinError 10054] on
# normal TCP teardown. SelectorEventLoop does not have this issue.
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import config
import retrieval.embeddings as _emb
from retrieval.embeddings import load_recipe_matrix
from tools.get_recipes import run_get_recipes
from log import get_logger
from mcp.server.fastmcp import FastMCP

logger = get_logger("server")

mcp = FastMCP("recipe-server", host="0.0.0.0", port=config.PORT)


@mcp.tool()
async def get_recipes(
    query: str,
    species: str,
    life_stage: str,
    allergens: list[str],
) -> dict:
    """
    Retrieve up to 3 curated recipes matching the query.

    query:      Natural-language string enriched by AnyMall with full pet context.
                Include life stage, breed, health conditions, symptoms, and the user's
                message — all as one Japanese or English string. The embedding model
                handles both languages natively.
                Example: "成犬の柴犬。毛並みケア、皮膚ケア。おすすめレシピを教えてください"

    species:    "dog" or "cat". Used for hard filtering only. Japanese aliases accepted.

    life_stage: "puppy", "adult", or "senior". Used for hard filtering only.
                Japanese aliases accepted (子犬, 成犬, シニア).

    allergens:  List of Japanese ingredient names to hard-exclude.
                E.g. ["鶏肉", "大豆"]. Safety-critical — always enforced in Python.
                See CONTRACT.md for the full list of accepted allergen strings.

    Returns up to 3 ranked recipes, or an empty list if no recipe passes the
    similarity threshold. Never returns weak matches to fill a slot.
    """
    return await run_get_recipes(
        query=query,
        species=species,
        life_stage=life_stage,
        allergens=allergens,
    )


if __name__ == "__main__":
    load_recipe_matrix()
    logger.info("server_starting", extra={"host": "0.0.0.0", "port": config.PORT})
    print(f"Recipe MCP Server starting on http://0.0.0.0:{config.PORT}/mcp")
    print(f"Matrix loaded: {len(_emb.RECIPE_IDS)} recipes")
    mcp.run(transport="streamable-http")
