from services.embedding_service.model_manager import ModelManager

def test_embedding_generation():
    manager = ModelManager()
    embedding, model_used = manager.safe_inference("MKTFFVLLLCTFTVVSS")

    assert embedding.shape[-1] > 0
    assert model_used in ["esm2_650m", "esm2_150m", "esm2_8m"]