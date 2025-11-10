from fastapi import APIRouter
from pydantic import BaseModel
from ..models.context import ModelContext
from ..utils.vector_utils import get_vectorstore
from app.core.config import PERSIST_DIR

router = APIRouter(prefix="/retrieve", tags=["Retriever"])

class RetrieveRequest(BaseModel):
    query: str
    context: ModelContext
    include_content: bool = True

@router.post("/")
async def retrieve(req: RetrieveRequest):
    """Retrieve top-k semantically relevant documents from the vectorstore."""
    vectorstore = get_vectorstore(
        req.context.collection,
        req.context.namespace,
        req.context.embedding_model,
        PERSIST_DIR,
    )

    results = vectorstore.similarity_search_with_score(req.query, k=req.context.k)
    formatted = [
        {
            "score": float(score),
            "metadata": doc.metadata,
            "content": doc.page_content if req.include_content else None,
        }
        for doc, score in results
    ]

    return {
        "query": req.query,
        "k": req.context.k,
        "collection": req.context.collection,
        "namespace": req.context.namespace,
        "embedding_model": req.context.embedding_model,
        "results": formatted,
    }
