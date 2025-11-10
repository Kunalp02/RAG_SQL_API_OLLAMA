from langchain_ollama import OllamaEmbeddings, ChatOllama

def load_embeddings(model_name: str):
    """Return an embedding instance dynamically."""
    return OllamaEmbeddings(model=model_name, base_url="http://localhost:11434")

def load_llm(model_name: str, temperature: float = 0.3):
    """Return an LLM instance dynamically."""
    return ChatOllama(model=model_name, base_url="http://localhost:11434", temperature=temperature)
