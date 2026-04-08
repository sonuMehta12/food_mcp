FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (separate layer — cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY . .

# data/ directory (recipe_vectors.npy + recipe_ids.json) is copied in above.
# These files must exist before building the image — run the ingest script first:
#   python scripts/ingest_recipes.py
# Re-run ingest and rebuild the image whenever recipes_embedding.csv changes.

EXPOSE 8001

# OPENAI_API_KEY must be injected at runtime — never bake it into the image.
# Example:
#   docker run -e OPENAI_API_KEY=sk-... -p 8001:8001 recipe-mcp
# On AWS ECS: set it as a secret in the task definition environment.

CMD ["python", "server.py"]
