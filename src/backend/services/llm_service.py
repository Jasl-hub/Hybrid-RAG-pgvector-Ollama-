import yaml
import asyncio
import httpx
from pathlib import Path
from typing import List, Dict

from src.backend.core.config import settings, ROOT_DIR

PROMPTS_DIR = ROOT_DIR / "config" / "prompts"

# ─── Ollama settings ──────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = getattr(settings, 'llm_model', 'gemma:2b')  # reads from settings.yml
# ─────────────────────────────────────────────────────────────────────────────


class LocalLLMService:
    def __init__(self):
        self.model = OLLAMA_MODEL
        self.base_url = OLLAMA_BASE_URL
        self.system_prompt = self._load_prompt()
        print(f"[LLM] Using Ollama model: {self.model} at {self.base_url}")

    def _load_prompt(self) -> str:
        prompt_path = PROMPTS_DIR / "rag_prompt.yml"
        if prompt_path.exists():
            with open(prompt_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                return data.get("system_prompt", "")
        return (
            "You are a helpful assistant. "
            "Use the following context to answer the question:\n\n{{context}}"
        )

    def _build_messages(self, system: str, query: str, conversation_history: list = None) -> List[Dict]:
        messages = [{"role": "system", "content": system}]
        if conversation_history:
            recent = conversation_history[-4:]
            for turn in recent:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role == "assistant" and len(content) > 300:
                    content = content[:300] + "..."
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": query})
        return messages

    async def _run_inference(self, messages: List[Dict]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 512,
                "repeat_penalty": 1.3,
            },
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data.get("message", {}).get("content", "").strip()
        return text if text else "Error: LLM generated an empty response."

    async def generate_direct_response(self, query: str) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Reply briefly and naturally."},
            {"role": "user", "content": query},
        ]
        try:
            return await self._run_inference(messages)
        except Exception as e:
            return f"Error during LLM generation: {str(e)}"

    # ── Relevance gate (kept from your HF version) ───────────────────────────
    MIN_RERANK_SCORE = -6.0

    @staticmethod
    def _has_relevant_chunks(context_chunks: List[Dict], threshold: float = -6.0) -> bool:
        scores = [
            chunk.get("rerank_score") if chunk.get("rerank_score") is not None else chunk.get("rerank")
            for chunk in context_chunks
        ]
        scores = [s for s in scores if s is not None]
        if not scores:
            return bool(context_chunks)
        return max(scores) >= threshold

    async def generate_rag_response(self, query: str, context_chunks: List[Dict], conversation_history: list = None) -> str:
        if context_chunks and not self._has_relevant_chunks(context_chunks):
            print(f"[LLM] All chunks below relevance threshold — answering from general knowledge.")
            context_chunks = []

        if context_chunks:
            formatted_chunks = []
            for chunk in context_chunks:
                meta = chunk.get('metadata', {}) if isinstance(chunk.get('metadata'), dict) else {}
                filename = meta.get('filename', 'unknown')
                page = meta.get('page_no', '?')
                headings = meta.get('headings', [])
                section = headings[-1] if headings else ''
                content = chunk.get('content', '')
                header_parts = [f"Source: {filename}", f"Page {page}"]
                if section:
                    header_parts.append(f"Section: {section}")
                header = " | ".join(header_parts)
                formatted_chunks.append(f"[{header}]\n{content}")
            context_str = "\n\n".join(formatted_chunks)
        else:
            context_str = "No document context retrieved. Answer from general knowledge."

        formatted_system = self.system_prompt.replace("{{context}}", context_str)
        messages = self._build_messages(formatted_system, query, conversation_history)

        try:
            return await self._run_inference(messages)
        except Exception as e:
            return f"Error during LLM generation: {str(e)}"


# Singleton instance
llm_service = LocalLLMService()