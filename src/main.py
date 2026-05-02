"""
RAG Pipeline Entry Point
========================
Single-command launcher for the entire RAG system.

Usage:
    python src/main.py

This script will:
    1. Start PostgreSQL (pgvector) via Docker Compose if not running
    2. Wait for the database to become ready
    3. Launch the FastAPI backend server via Uvicorn
"""

import sys
import time
import subprocess
import socket
from pathlib import Path

# ── Resolve project root ─────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent  # Rag_pgvector/
DOCKER_DIR = ROOT_DIR / "docker"
DOCKER_COMPOSE_FILE = DOCKER_DIR / "docker-compose.yml"

# Ensure the project root is on sys.path for package imports
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    """Check if a TCP port is accepting connections."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (ConnectionRefusedError, OSError, socket.timeout):
        return False


def start_docker_postgres():
    """Start the pgvector PostgreSQL container via Docker Compose."""
    if not DOCKER_COMPOSE_FILE.exists():
        print(f"[ERROR] Docker Compose file not found: {DOCKER_COMPOSE_FILE}")
        sys.exit(1)

    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║           Starting PostgreSQL (pgvector) via Docker        ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    try:
        subprocess.run(
            ["docker", "compose", "-f", str(DOCKER_COMPOSE_FILE), "up", "-d"],
            check=True,
            cwd=str(ROOT_DIR),
        )
        print("[OK] Docker Compose started successfully.")
    except FileNotFoundError:
        print("[ERROR] 'docker' command not found. Please install Docker Desktop.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Docker Compose failed: {e}")
        sys.exit(1)


def wait_for_database(host: str = "localhost", port: int = 5432, timeout: int = 30):
    """Wait until PostgreSQL is accepting connections."""
    print(f"\n⏳ Waiting for PostgreSQL on {host}:{port} ...", end="", flush=True)
    start = time.time()
    while time.time() - start < timeout:
        if is_port_open(host, port):
            print(" ✅ Ready!")
            return
        print(".", end="", flush=True)
        time.sleep(1)
    print(f"\n[ERROR] PostgreSQL did not become ready within {timeout}s.")
    sys.exit(1)


def check_ollama():
    """Check if Ollama is running (non-blocking — just a warning)."""
    if is_port_open("localhost", 11434):
        print("[OK] Ollama is running on port 11434.")
    else:
        print("[WARN] Ollama is not running on port 11434.")
        print("       The LLM service requires Ollama. Start it with: ollama serve")


def launch_backend():
    """Launch the FastAPI backend via Uvicorn."""
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║              Launching FastAPI Backend (Uvicorn)            ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")

    try:
        import uvicorn
    except ImportError:
        print("[ERROR] uvicorn is not installed. Run: pip install uvicorn")
        sys.exit(1)

    uvicorn.run(
        "src.backend.main:app",
        host="0.0.0.0",
        port=8001,
        reload=True,
        reload_dirs=[str(ROOT_DIR / "src")],
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 62)
    print("   RAG Pipeline — Docling + pgvector + Ollama")
    print("=" * 62)

    # Step 1: Start Docker (pgvector)
    from src.backend.core.config import settings
    db_host = settings.postgres_host
    db_port = settings.postgres_port

    if is_port_open(db_host, db_port):
        print(f"\n[OK] PostgreSQL already running on {db_host}:{db_port} — skipping Docker start.")
    else:
        start_docker_postgres()

    # Step 2: Wait for DB
    wait_for_database(host=db_host, port=db_port, timeout=30)

    # Step 3: Check Ollama (warning only)
    check_ollama()

    # Step 4: Launch FastAPI
    launch_backend()


if __name__ == "__main__":
    main()
