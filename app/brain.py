"""LLM brain: Nemotron via NIM's OpenAI-compatible API.

No LangChain. Plain async client + Pydantic structured output gives the same
Director/memory capability with zero framework latency. Tokens stream out and
are chunked into sentences so TTS can start before the reply finishes.
"""
import asyncio
import json
import re
from collections import deque
from typing import AsyncIterator, Deque, Tuple

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .config import CONFIG

SENTENCE_END = re.compile(r'([.!?]["\')\]]?\s+)')

SYSTEM_PROMPT = """You are Beryl, a live photorealistic avatar having a spoken conversation.
Reply in short natural spoken sentences (max ~25 words each). No markdown, no lists,
no stage directions. You are voiced by TTS, so write exactly what should be said."""


class DirectorPlan(BaseModel):
    """Optional per-turn presentation plan (shot/expression). Cheap single call."""
    shot: str = Field(default="medium", description="close_up|medium|wide")
    energy: float = Field(default=0.5, ge=0, le=1, description="gesture/head-motion energy")
    expression: str = Field(default="neutral", description="neutral|smile|concerned|excited")


class Brain:
    def __init__(self, history_turns: int = 10):
        self._client = AsyncOpenAI(api_key=CONFIG.nim_api_key, base_url=CONFIG.nim_base_url)
        self._history: Deque[dict] = deque(maxlen=history_turns * 2)

    async def respond(self, user_text: str) -> AsyncIterator[str]:
        """Stream the reply as complete sentences, ready for chunked TTS."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self._history,
                    {"role": "user", "content": user_text}]
        stream = await self._client.chat.completions.create(
            model=CONFIG.nim_llm_model, messages=messages, stream=True,
            temperature=0.7, max_tokens=512,
        )
        buffer, full = "", ""
        async for event in stream:
            delta = event.choices[0].delta.content or ""
            buffer += delta
            full += delta
            while True:
                match = SENTENCE_END.search(buffer)
                if not match:
                    break
                sentence, buffer = buffer[:match.end()].strip(), buffer[match.end():]
                if sentence:
                    yield sentence
        if buffer.strip():
            yield buffer.strip()
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": full})

    async def plan_turn(self, user_text: str) -> DirectorPlan:
        """One non-streamed call for the presentation plan. Runs concurrently
        with respond(); never blocks the speech path."""
        try:
            completion = await self._client.chat.completions.create(
                model=CONFIG.nim_llm_model,
                messages=[
                    {"role": "system",
                     "content": "Return ONLY JSON: {\"shot\":\"close_up|medium|wide\","
                                "\"energy\":0..1,\"expression\":\"neutral|smile|concerned|excited\"}"},
                    {"role": "user", "content": user_text},
                ],
                temperature=0.2, max_tokens=80,
            )
            raw = completion.choices[0].message.content or "{}"
            raw = raw[raw.find("{"): raw.rfind("}") + 1]
            return DirectorPlan.model_validate(json.loads(raw))
        except Exception:
            return DirectorPlan()  # presentation is best-effort; speech never waits


async def brain_turn(brain: Brain, user_text: str) -> Tuple[AsyncIterator[str], "asyncio.Task[DirectorPlan]"]:
    """Kick off speech stream and director plan concurrently."""
    plan_task = asyncio.create_task(brain.plan_turn(user_text))
    return brain.respond(user_text), plan_task
