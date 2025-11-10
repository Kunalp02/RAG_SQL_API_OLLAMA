from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
import os

# Default model configuration
DEFAULT_LLM_MODEL = "qwen3:1.7b"
DEFAULT_EMBED_MODEL = "nomic-embed-text:latest"

# Persistence directory
PERSIST_DIR = os.path.join(os.getcwd(), "chroma_data")
os.makedirs(PERSIST_DIR, exist_ok=True)

# Default embeddings and LLM (used if not overridden)
embeddings = OllamaEmbeddings(model=DEFAULT_EMBED_MODEL, base_url="http://localhost:11434")
llm = ChatOllama(model=DEFAULT_LLM_MODEL, base_url="http://localhost:11434", temperature=0.3)

# Default vectorstore
vectorstore = Chroma(
    collection_name="default",
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)
