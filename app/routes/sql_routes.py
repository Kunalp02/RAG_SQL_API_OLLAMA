from fastapi import APIRouter
from pydantic import BaseModel
from ..utils.model_utils import load_llm
from app.core.config import llm

router = APIRouter(prefix="/sql", tags=["SQL"])

class SQLRequest(BaseModel):
    question: str
    llm_model: str = "qwen3:1.7b"
    dialect: str = "sqlite"

@router.post("/generate")
async def generate_sql(req: SQLRequest):
    prompt = f"You are an expert SQL assistant. Generate a syntactically correct {req.dialect} query for: {req.question}"
    model = load_llm(req.llm_model)
    response = model.invoke(prompt)
    return {"query": response}
