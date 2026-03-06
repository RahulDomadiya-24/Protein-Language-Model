from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import time
import httpx
import logging

# =========================================================
# Logging Setup
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("protein-api")

# =========================================================
# App Initialization
# =========================================================

app = FastAPI(title="Protein AI Service", version="1.0.0")

# =========================================================
# Configuration
# =========================================================

EMBEDDING_SERVICE_URL = "http://127.0.0.1:8001/embed"
SIMILARITY_SERVICE_URL = "http://127.0.0.1:8001/similarity-search"

# =========================================================
# Request Schemas
# =========================================================

class ProteinRequest(BaseModel):
    sequences: list[str] = Field(..., min_items=1, max_items=32)
    model: Literal["auto", "esm2", "prott5"] = "auto"


class SingleProteinRequest(BaseModel):
    sequence: str
    model: Literal["auto", "esm2", "prott5"] = "auto"

# =========================================================
# Utilities
# =========================================================

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def validate_sequence(sequence: str):

    if not sequence:
        raise HTTPException(status_code=400, detail="Sequence cannot be empty")

    if any(residue not in VALID_AMINO_ACIDS for residue in sequence):
        raise HTTPException(status_code=400, detail="Invalid amino acid detected")


def select_model(sequence: str):

    length = len(sequence)

    if length < 300:
        return "esm2"

    elif length < 1500:
        return "prott5"

    else:
        return "esm2"


async def call_embedding_service_batch(sequences: list[str], model: str):

    async with httpx.AsyncClient(timeout=120.0) as client:

        response = await client.post(
            EMBEDDING_SERVICE_URL,
            json={
                "sequences": sequences,
                "model": model
            }
        )

        response.raise_for_status()

        return response.json()

async def call_similarity_service(sequences: list[str], model: str):

    async with httpx.AsyncClient(timeout=120.0) as client:

        response = await client.post(
            SIMILARITY_SERVICE_URL,
            json={
                "sequences": sequences,
                "model": model
            }
        )

        response.raise_for_status()

        return response.json()

# =========================================================
# Endpoint 1 — Get Embedding
# =========================================================

@app.post("/get-embedding")
async def get_embedding(request: ProteinRequest):

    sequences = [seq.strip().upper() for seq in request.sequences]

    for seq in sequences:
        validate_sequence(seq)

    if request.model == "auto":
        chosen_model = select_model(sequences[0])
        logger.info(f"AUTO ROUTER CHOSE: {chosen_model}")
    else:
        chosen_model = request.model

    try:

        response = await call_embedding_service_batch(
            sequences,
            chosen_model
        )

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================
# Endpoint 2 — Analyze Single Sequence
# =========================================================

@app.post("/analyze-sequence")
async def analyze_sequence(request: SingleProteinRequest):

    start_time = time.time()

    sequence = request.sequence.strip().upper()

    validate_sequence(sequence)

    if request.model == "auto":
        chosen_model = select_model(sequence)
        logger.info(f"AUTO ROUTER CHOSE: {chosen_model}")
    else:
        chosen_model = request.model

    try:

        response = await call_embedding_service_batch(
            [sequence],
            chosen_model
        )

        embedding_dim = response["embedding_dim"]
        model_used = response["model_used"]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = round(time.time() - start_time, 4)

    logger.info(
        f"MODEL={model_used} | BATCH=1 | LATENCY={latency}s"
    )

    return {
        "model_used": model_used,
        "embedding_dimension": embedding_dim,
        "sequence_length": len(sequence),
        "latency_seconds": latency
    }


# =========================================================
# Endpoint 3 — Batch Analyze
# =========================================================

@app.post("/batch-analyze")
async def batch_analyze(request: ProteinRequest):

    start_time = time.time()

    sequences = [seq.strip().upper() for seq in request.sequences]

    for seq in sequences:
        validate_sequence(seq)

    if request.model == "auto":
        chosen_model = select_model(sequences[0])
        logger.info(f"AUTO ROUTER CHOSE: {chosen_model}")
    else:
        chosen_model = request.model

    try:

        response = await call_embedding_service_batch(
            sequences,
            chosen_model
        )

        embedding_dim = response["embedding_dim"]
        batch_size = response["batch_size"]
        model_used = response["model_used"]

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = round(time.time() - start_time, 4)

    logger.info(
        f"MODEL={model_used} | BATCH={batch_size} | LATENCY={latency}s"
    )

    return {
        "model_used": model_used,
        "embedding_dimension": embedding_dim,
        "batch_size": batch_size,
        "latency_seconds": latency
    }

@app.post("/protein-analysis")
async def protein_analysis(request: ProteinRequest):

    start_time = time.time()

    sequences = [seq.strip().upper() for seq in request.sequences]

    for seq in sequences:
        validate_sequence(seq)

    # model routing
    if request.model == "auto":
        chosen_model = select_model(sequences[0])
    else:
        chosen_model = request.model

    try:

        # Step 1 — Generate embeddings
        embedding_response = await call_embedding_service_batch(
            sequences,
            chosen_model
        )

        embedding_dim = embedding_response["embedding_dim"]
        model_used = embedding_response["model_used"]

        # Step 2 — Similarity search
        similarity_response = await call_similarity_service(
            sequences,
            chosen_model
        )

        matches = similarity_response.get("matches", [])

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = round(time.time() - start_time, 4)

    logger.info(
        f"PROTEIN_ANALYSIS | MODEL={model_used} | LATENCY={latency}s"
    )

    return {
        "sequence_length": len(sequences[0]),
        "embedding_model": model_used,
        "embedding_dimension": embedding_dim,
        "similar_proteins": matches,
        "latency_seconds": latency
    }
# =========================================================
# Health Check
# =========================================================

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "embedding_service_url": EMBEDDING_SERVICE_URL,
        "esm3_enabled": False
    }