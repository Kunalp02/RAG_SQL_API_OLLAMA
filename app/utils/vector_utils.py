from langchain_chroma import Chroma
from .model_utils import load_embeddings
import os

def get_vectorstore(collection: str, namespace: str, embedding_model: str, persist_dir: str):
    """Return a Chroma vectorstore bound to a namespace and embedding model."""
    os.makedirs(os.path.join(persist_dir, namespace), exist_ok=True)
    embeddings = load_embeddings(embedding_model)
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=os.path.join(persist_dir, namespace),
    )
