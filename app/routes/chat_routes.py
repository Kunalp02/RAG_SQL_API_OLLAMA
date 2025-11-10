from fastapi import APIRouter
from pydantic import BaseModel
from ..models.context import ModelContext
from ..utils.vector_utils import get_vectorstore
from ..utils.model_utils import load_llm
from app.core.config import PERSIST_DIR

router = APIRouter(prefix="/chat", tags=["Chat"])

class ChatRequest(BaseModel):
    query: str
    context: ModelContext
    include_sources: bool = True

@router.post("/")
async def chat(req: ChatRequest):
    retriever_vs = get_vectorstore(
        req.context.collection, req.context.namespace, req.context.embedding_model, PERSIST_DIR
    )
    docs = retriever_vs.similarity_search(req.query, k=req.context.k)
    context_text = "\n".join([d.page_content for d in docs])

    llm = load_llm(req.context.llm_model, req.context.temperature)
    final_prompt = f"Context:\n{context_text}\n\nUser question: {req.query}"
    response = llm.invoke(final_prompt)

    return {
        "response": response,
        "sources": [d.metadata for d in docs] if req.include_sources else None
    }
