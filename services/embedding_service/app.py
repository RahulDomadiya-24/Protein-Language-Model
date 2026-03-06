from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Literal
import time
from .config import PRIMARY_MODEL, FALLBACK_MODEL, EMERGENCY_MODEL
from .similarity.similarity_engine import SimilarityEngine

from .model_manager import ModelManager

app = FastAPI(title="Embedding Service", version="1.0")

manager = ModelManager()

# =========================================================
# Similarity Engine
# =========================================================

similarity_engine = SimilarityEngine(embedding_dim=1280)

class EmbeddingRequest(BaseModel):
    sequences: list[str] = Field(..., min_items=1, max_items=32)
    model: Literal["auto", "esm2", "prott5"] = "auto"
    return_embeddings: bool = True

def select_model(sequence: str):

    length = len(sequence)

    # Short proteins
    if length < 300:
        return "esm2"

    # Medium-long proteins
    elif length < 2000:
        return "prott5"

    # Extremely long proteins
    else:
        return "esm2"

@app.post("/embed")
async def embed(request: EmbeddingRequest):

    start_time = time.time()

    # Normalize sequences
    sequences = [seq.strip().upper() for seq in request.sequences]

    # -----------------------------
    # Sequence Length Protection
    # -----------------------------
    MAX_SEQUENCE_LENGTH = 4000

    for seq in sequences:
        if len(seq) > MAX_SEQUENCE_LENGTH:
            raise HTTPException(
                status_code=400,
                detail=f"Sequence too long. Max allowed length is {MAX_SEQUENCE_LENGTH}"
            )

    try:

        # -----------------------------
        # Auto Model Router
        # -----------------------------
        if request.model == "auto":
            chosen_model = max(
                [select_model(seq) for seq in sequences],
                key=lambda m: {"esm2": 1, "prott5": 2}[m]
            )
        else:
            chosen_model = request.model

        print("AUTO ROUTER CHOSE:", chosen_model)

        # -----------------------------
        # Run Model Inference
        # -----------------------------
        result = manager.safe_inference(
            sequences,
            model_choice=chosen_model
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    embeddings = result["sequence_embeddings"]
    
    # Store embeddings for similarity search
    ids = [f"protein_{i}" for i in range(len(sequences))]

    similarity_engine.add_embeddings(
        embeddings,
        ids
    )

    # -----------------------------
    # Optional Embedding Return
    # -----------------------------
    if request.return_embeddings:
        embeddings_output = embeddings.cpu().tolist()
    else:
        embeddings_output = None

    # -----------------------------
    # Latency Logging
    # -----------------------------
    latency = round(time.time() - start_time, 4)

    print(
        f"MODEL={result['model_used']} | "
        f"BATCH={len(sequences)} | "
        f"LATENCY={latency}s"
    )

    return {
        "model_used": result["model_used"],
        "embedding_dim": embeddings.shape[-1],
        "batch_size": len(sequences),
        "latency_seconds": latency,
        "embeddings": embeddings_output
    }

@app.post("/similarity-search")
async def similarity_search(request: EmbeddingRequest):

    sequences = [seq.strip().upper() for seq in request.sequences]

    try:

        result = manager.safe_inference(
            sequences,
            model_choice=request.model
        )

        embeddings = result["sequence_embeddings"]

        matches = similarity_engine.search(
            embeddings,
            top_k=5
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "query_sequence": sequences[0],
        "matches": matches
    }

@app.on_event("startup")
def warmup_models():
    print("Warming up models...")

    manager._load_model(PRIMARY_MODEL)
    manager._load_model(FALLBACK_MODEL)
    manager._load_model(EMERGENCY_MODEL)

    print("ESM models ready.")

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "device": manager.device,
        "models_loaded": list(manager.models.keys())
    }

@app.get("/models")
def list_models():
    return {
        "available_models": manager.registry.list_models()
    }
