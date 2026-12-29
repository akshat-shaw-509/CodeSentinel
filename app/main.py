from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api.routes import router
from app.db import init_db
from app.observability import configure_logging, reset_request_id, set_request_id


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    # Creates the SQLite (or MySQL/Postgres) tables on first run
    init_db()
    yield


app = FastAPI(
    title="CodeSentinel",
    description="CodeSentinel is a code analysis tool that helps developers identify potential security vulnerabilities and code quality issues in their codebase.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    token, rid = set_request_id(request.headers.get("x-request-id"))
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        reset_request_id(token)

app.include_router(router, prefix="/api/v1")


@app.get("/")
def root():
    return {
        "service": "CodeSentinel",
        "version": "1.0.0",
        "docs": "/docs",
    }
