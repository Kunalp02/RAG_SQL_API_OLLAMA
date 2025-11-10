from fastapi import APIRouter, UploadFile, File, Form
from ..models.context import ModelContext
from ..utils.vector_utils import get_vectorstore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, CSVLoader, UnstructuredExcelLoader
)
from app.core.config import PERSIST_DIR
import os, json

router = APIRouter(prefix="/rag", tags=["RAG"])

@router.post("/ingest-document")
async def ingest_document(
    file: UploadFile = File(...),
    context: ModelContext = Form(...),
):
    """Ingest document into Chroma."""
    file_path = f"temp_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # Choose loader based on file type
    ext = os.path.splitext(file.filename)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    elif ext == ".csv":
        loader = CSVLoader(file_path)
    elif ext in [".xls", ".xlsx"]:
        loader = UnstructuredExcelLoader(file_path)
    else:
        os.remove(file_path)
        return {"error": f"Unsupported file type: {ext}"}

    docs = loader.load()
    for doc in docs:
        doc.metadata.update(context.metadata)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=context.chunk_size, chunk_overlap=context.chunk_overlap
    )
    chunks = splitter.split_documents(docs)

    vectorstore = get_vectorstore(context.collection, context.namespace, context.embedding_model, PERSIST_DIR)
    vectorstore.add_documents(chunks)

    os.remove(file_path)
    return {"status": "success", "chunks": len(chunks), "collection": context.collection}
