from fastapi import APIRouter
from chromadb import PersistentClient
from app.core.config import PERSIST_DIR

router = APIRouter(prefix="/db", tags=["Database"])

@router.get("/info")
def chroma_info():
    client = PersistentClient(path=PERSIST_DIR)
    collections = client.list_collections()
    return {"collections": [c.name for c in collections]}
