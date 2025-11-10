from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import (
    rag_routes,
    chat_routes,
    sql_routes,
    embedding_routes,
    db_routes,
    retrieve_routes,
)

app = FastAPI(title="RAG + SQL + Chat API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(rag_routes.router)
app.include_router(chat_routes.router)
app.include_router(sql_routes.router)
app.include_router(embedding_routes.router)
app.include_router(db_routes.router)
app.include_router(retrieve_routes.router)

@app.get("/")
def root():
    return {"message": "🧠 RAG + SQL + Chat API is running!"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
