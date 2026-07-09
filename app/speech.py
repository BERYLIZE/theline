"""Riva streaming ASR + TTS over gRPC (NVCF cloud or local Riva container).

LangChain has no primitives for this; this is the custom 'nervous system'.
ASR yields (transcript, is_final) as the user speaks; TTS yields PCM chunks
as they are synthesized so the avatar's mouth starts moving on the first chunk.
"""
import asyncio
from typing import AsyncIterator, Iterator, Optional, Tuple

import riva.client

from .config import CONFIG

SAMPLE_RATE_IN = 16000   # mic audio expected by ASR
SAMPLE_RATE_OUT = 22050  # Riva TTS default output


def _auth(function_id: str) -> riva.client.Auth:
    metadata = []
    if CONFIG.riva_server.startswith("grpc.nvcf.nvidia.com"):
        metadata = [
            ("function-id", function_id),
            ("authorization", f"Bearer {CONFIG.nim_api_key}"),
        ]
    return riva.client.Auth(uri=CONFIG.riva_server, use_ssl=CONFIG.riva_use_ssl,
                            metadata_args=metadata)


class StreamingASR:
    """Feed 16 kHz mono PCM chunks in; get partial/final transcripts out."""

    def __init__(self):
        self._service = riva.client.ASRService(_auth(CONFIG.riva_function_id_asr))
        self._config = riva.client.StreamingRecognitionConfig(
            config=riva.client.RecognitionConfig(
                encoding=riva.client.AudioEncoding.LINEAR_PCM,
                sample_rate_hertz=SAMPLE_RATE_IN,
                language_code="en-US",
                max_alternatives=1,
                enable_automatic_punctuation=True,
            ),
            interim_results=True,
        )

    async def transcribe(self, audio_chunks: "asyncio.Queue[Optional[bytes]]"
                         ) -> AsyncIterator[Tuple[str, bool]]:
        """Bridge the async mic queue into Riva's sync generator API without
        blocking the event loop. Sentinel None in the queue ends the stream."""
        loop = asyncio.get_running_loop()
        out: "asyncio.Queue[Optional[Tuple[str, bool]]]" = asyncio.Queue()

        def chunk_iter() -> Iterator[bytes]:
            while True:
                chunk = asyncio.run_coroutine_threadsafe(audio_chunks.get(), loop).result()
                if chunk is None:
                    return
                yield chunk

        def run() -> None:
            try:
                for response in self._service.streaming_response_generator(
                        audio_chunks=chunk_iter(), streaming_config=self._config):
                    for result in response.results:
                        if result.alternatives:
                            text = result.alternatives[0].transcript.strip()
                            if text:
                                loop.call_soon_threadsafe(out.put_nowait, (text, result.is_final))
            finally:
                loop.call_soon_threadsafe(out.put_nowait, None)

        task = loop.run_in_executor(None, run)
        while True:
            item = await out.get()
            if item is None:
                break
            yield item
        await task


class StreamingTTS:
    """Sentence in, PCM16 chunks out — first chunk typically <300 ms."""

    def __init__(self):
        self._service = riva.client.SpeechSynthesisService(_auth(CONFIG.riva_function_id_tts))

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        out: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()

        def run() -> None:
            try:
                responses = self._service.synthesize_online(
                    text, voice_name=CONFIG.riva_tts_voice, language_code="en-US",
                    sample_rate_hz=SAMPLE_RATE_OUT,
                )
                for resp in responses:
                    if resp.audio:
                        loop.call_soon_threadsafe(out.put_nowait, resp.audio)
            finally:
                loop.call_soon_threadsafe(out.put_nowait, None)

        task = loop.run_in_executor(None, run)
        while True:
            chunk = await out.get()
            if chunk is None:
                break
            yield chunk
        await task
