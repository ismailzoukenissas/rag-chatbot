import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.auth import router as auth_router
from backend.api.routes import router
from backend.api.sources import router as sources_router
from backend.llm.client import warm_up


@asynccontextmanager
async def lifespan(app: FastAPI):
    # charge les modèles en arrière-plan : l'API démarre tout de suite
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="RAG Chatbot API", version="1.0.0", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(router)
app.include_router(sources_router)
