import sys
from pathlib import Path

# ── Make sure 'src' is importable regardless of where you run from ──────────
ROOT_DIR = Path(__file__).parent.parent.parent   # Rag_pgvector/
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
# ────────────────────────────────────────────────────────────────────────────

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from starlette.middleware.base import BaseHTTPMiddleware

from src.backend.core.config import settings
from src.backend.db.session import engine
from src.backend.db.models import Base
from src.backend.api.routes import router

# ── Frontend directory ────────────────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)   # ensure it always exists
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
)

# ── No-cache middleware (must be added before routes) ─────────────────────────
class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static") or request.url.path == "/":
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

app.add_middleware(NoCacheStaticMiddleware)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API routes (MUST come before the static mount) ───────────────────────────
app.include_router(router, prefix="/api/v1")


# ── Startup: create DB tables & enable pgvector ───────────────────────────────
@app.on_event("startup")
async def startup_event():
    """
    On application startup, ensures all necessary tables exist.
    In production, use Alembic for migrations instead.
    """
    async with engine.begin() as conn:
        try:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        except Exception as e:
            print(f"Warning: Could not enable pgvector extension automatically. Error: {e}")
        await conn.run_sync(Base.metadata.create_all)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {"status": "healthy", "service": settings.app_name}


# ── Favicon ───────────────────────────────────────────────────────────────────
@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


# ── Frontend index ────────────────────────────────────────────────────────────
@app.get("/")
async def serve_frontend():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return Response(content="Frontend not found. Check src/frontend/index.html", status_code=404)


# ── Static files (CSS / JS) — mounted LAST so it doesn't shadow API routes ───
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")