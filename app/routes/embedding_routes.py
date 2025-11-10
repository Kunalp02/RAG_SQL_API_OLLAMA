from fastapi import APIRouter
from pydantic import BaseModel
from ..utils.model_utils import load_embeddings

router = APIRouter(prefix="/embeddings", tags=["Embeddings"])

class EmbeddingRequest(BaseModel):
    texts: list[str]
    model: str = "nomic-embed-text:latest"

@router.post("/create")
async def create_embeddings(req: EmbeddingRequest):
    emb = load_embeddings(req.model)
    vectors = emb.embed_documents(req.texts)
    return {"model": req.model, "vectors": vectors}
