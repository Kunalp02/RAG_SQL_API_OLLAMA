from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class ModelContext(BaseModel):
    """Shared context for any API request that needs model or vectorization params."""
    llm_model: Optional[str] = Field(default="qwen3:1.7b", description="LLM model name")
    embedding_model: Optional[str] = Field(default="nomic-embed-text:latest", description="Embedding model name")
    chunk_size: Optional[int] = Field(default=1000)
    chunk_overlap: Optional[int] = Field(default=200)
    collection: Optional[str] = Field(default="default")
    namespace: Optional[str] = Field(default="global")
    temperature: Optional[float] = Field(default=0.3)
    k: Optional[int] = Field(default=5)
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
