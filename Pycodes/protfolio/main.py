from contextlib import asynccontextmanager
from fastapi import FastAPI
from routers import auth, chat
import ragpipeline


@asynccontextmanager
async def lifespan(app):
    ragpipeline.build_indexes()   # build FAISS indexes when app starts
    yield


app = FastAPI(title="Policy RAG", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(chat.router)