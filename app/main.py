import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import db
from app.api.answers import router as answers_router
from app.api.documents import router as documents_router
from app.ingestion import load_model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    db.pool.open()
    try:
        logging.info("Loading embedding model")
        load_model()
        logging.info("Embedding model loaded")
        yield
    finally:
        db.pool.close()

app = FastAPI(lifespan=lifespan)
app.include_router(documents_router)
app.include_router(answers_router)