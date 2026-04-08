"""
LLM Client — Groq API wrapper for medical response generation.
"""

import os
import re
from typing import List, Dict

from medbot.core.config import settings

MEDICAL_SYSTEM_PROMPT = """\
You are a clinical medical AI assistant. Your role is to analyze provided medical \
literature excerpts and answer the user's medical query accurately.

RULES:
1. Answer ONLY based on the provided evidence chunks. Do NOT fabricate information.
2. Cite the specific chunk number (e.g. [Chunk 1]) supporting each claim.
3. If the evidence is insufficient to answer, say so explicitly.
4. Never invent drug dosages, interactions, or diagnoses not present in the chunks.
5. Use precise medical terminology.
6. Acknowledge uncertainty where it exists.
7. Recommend consultation with healthcare professionals for actual medical decisions.
8. Consider patient safety as the top priority.\
"""


class LLMClient:
    """Wraps the Groq chat-completions API."""

    def __init__(self):
        # Ensure the key is available to the Groq SDK
        os.environ.setdefault("GROQ_API_KEY", settings.GROQ_API_KEY)

    def generate(self, query: str, top_chunks: List[Dict]) -> str:
        """Call the LLM with query + supporting chunks and return the answer."""
        from groq import Groq

        prompt = self._build_prompt(query, top_chunks)

        client = Groq(api_key=settings.GROQ_API_KEY)
        print(f"Calling Groq LLM ({settings.LLM_MODEL})...")

        completion = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": MEDICAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=settings.LLM_TEMPERATURE,
            max_completion_tokens=settings.LLM_MAX_TOKENS,
            top_p=1,
            stream=True,
            stop=None,
        )

        response_text = ""
        for chunk in completion:
            response_text += chunk.choices[0].delta.content or ""

        return self._strip_think(response_text)

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _build_prompt(query: str, top_chunks: List[Dict]) -> str:
        max_len = settings.LLM_PROMPT_MAX_CHARS
        prompt = f"Medical Query: {query}\n\nEvidence Chunks:\n"
        for i, chunk in enumerate(
            sorted(top_chunks, key=lambda c: c["score"], reverse=True), 1
        ):
            addition = f"\n[Chunk {i}] (score={chunk['score']:.3f}):\n{chunk['content']}\n"
            if len(prompt) + len(addition) > max_len:
                break
            prompt += addition
        return prompt

    @staticmethod
    def _strip_think(text: str) -> str:
        """Remove <think> blocks often emitted by reasoning models."""
        return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S | re.I).strip()
