"""Avatar renderers: audio in → video frames out.

Two backends behind one interface:
  - IdleAvatar: no-GPU fallback (template video loop, silent-safe) so the whole
    pipeline runs and can be latency-tested before renting the GPU.
  - MuseTalkAvatar: real-time lip-sync via MuseTalk 1.5's realtime inference
    (30+ fps on a 24 GB card). Requires the MuseTalk repo + weights + a
    prepared avatar (see README).
"""
import asyncio
import sys
import time
from pathlib import Path
from typing import AsyncIterator, Optional

import numpy as np

from .config import CONFIG


class BaseAvatar:
    """Continuous frame producer. push_audio() feeds speech PCM; frames() yields
    RGB ndarrays at CONFIG.avatar_fps forever (ambient loop when silent)."""

    def __init__(self):
        self._audio: "asyncio.Queue[bytes]" = asyncio.Queue()

    async def push_audio(self, pcm16: bytes, sample_rate: int) -> None:
        await self._audio.put(pcm16)

    def interrupt(self) -> None:
        """Barge-in: drop queued speech audio immediately."""
        while not self._audio.empty():
            self._audio.get_nowait()

    async def frames(self) -> AsyncIterator[np.ndarray]:
        raise NotImplementedError


class IdleAvatar(BaseAvatar):
    """Breathing-idle placeholder: renders a slowly pulsing frame so WebRTC,
    timing, and the full loop can be verified with zero GPU cost."""

    async def frames(self) -> AsyncIterator[np.ndarray]:
        h, w = CONFIG.video_height, CONFIG.video_width
        period = 1.0 / CONFIG.avatar_fps
        start = time.perf_counter()
        while True:
            t = time.perf_counter() - start
            # gentle 0.2 Hz luminance breathing + speech flash when audio queued
            base = 96 + int(24 * np.sin(2 * np.pi * 0.2 * t))
            speaking = not self._audio.empty()
            if speaking:
                self._audio.get_nowait()
            frame = np.full((h, w, 3), base + (40 if speaking else 0), dtype=np.uint8)
            yield frame
            await asyncio.sleep(max(0.0, period - ((time.perf_counter() - start) % period)))


class MuseTalkAvatar(BaseAvatar):
    """Adapter around MuseTalk 1.5 realtime inference.

    MuseTalk's realtime mode precomputes latents for a prepared avatar
    (scripts/realtime_inference.py) and then lip-syncs incoming audio at 30+
    fps. We import its Avatar class and drive it chunk-by-chunk.
    """

    def __init__(self):
        super().__init__()
        musetalk_dir = Path(CONFIG.musetalk_dir).resolve()
        if not musetalk_dir.exists():
            raise RuntimeError(
                f"MuseTalk not found at {musetalk_dir}. Run scripts/setup_musetalk.sh "
                "or set AVATAR_BACKEND=idle to test without a GPU.")
        sys.path.insert(0, str(musetalk_dir))
        from scripts.realtime_inference import Avatar  # type: ignore

        self._impl = Avatar(
            avatar_id=CONFIG.avatar_id,
            video_path="",          # prepared avatars load from results/avatars/<id>
            bbox_shift=0,
            batch_size=4,
            preparation=False,
        )
        self._frame_out: "asyncio.Queue[np.ndarray]" = asyncio.Queue(maxsize=CONFIG.avatar_fps)

    async def run(self) -> None:
        """Consume audio queue → MuseTalk inference (thread) → frame queue."""
        loop = asyncio.get_running_loop()
        while True:
            pcm = await self._audio.get()
            frames = await loop.run_in_executor(None, self._impl.infer_audio_chunk, pcm)
            for frame in frames:
                await self._frame_out.put(frame)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        idle = IdleAvatar()
        idle_frames = idle.frames()
        period = 1.0 / CONFIG.avatar_fps
        while True:
            try:
                frame = self._frame_out.get_nowait()
            except asyncio.QueueEmpty:
                frame = await anext(idle_frames)  # ambient loop between utterances
            yield frame
            await asyncio.sleep(period)


def make_avatar() -> BaseAvatar:
    if CONFIG.avatar_backend == "musetalk":
        return MuseTalkAvatar()
    return IdleAvatar()
