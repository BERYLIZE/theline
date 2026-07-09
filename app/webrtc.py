"""WebRTC delivery: avatar frames + TTS audio to the browser via aiortc."""
import asyncio
import fractions
import time
from typing import Optional

import numpy as np
from aiortc import MediaStreamTrack
from av import AudioFrame, VideoFrame

from .config import CONFIG

AUDIO_SAMPLE_RATE = 48000
AUDIO_PTIME = 0.020  # 20 ms frames
AUDIO_SAMPLES = int(AUDIO_SAMPLE_RATE * AUDIO_PTIME)


class AvatarVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, avatar):
        super().__init__()
        self._gen = avatar.frames()
        self._start: Optional[float] = None
        self._pts = 0

    async def recv(self) -> VideoFrame:
        frame_nd = await anext(self._gen)
        frame = VideoFrame.from_ndarray(frame_nd, format="rgb24")
        self._pts += 1
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, CONFIG.avatar_fps)
        return frame


class TTSAudioTrack(MediaStreamTrack):
    """Plays PCM16 pushed by the pipeline; emits silence otherwise so the
    track never starves and lip-sync timing stays stable."""
    kind = "audio"

    def __init__(self):
        super().__init__()
        self._buffer = bytearray()
        self._lock = asyncio.Lock()
        self._pts = 0
        self._start: Optional[float] = None

    async def push(self, pcm16_48k: bytes) -> None:
        async with self._lock:
            self._buffer.extend(pcm16_48k)

    def clear(self) -> None:
        """Barge-in support: cut playback instantly."""
        self._buffer.clear()

    async def recv(self) -> AudioFrame:
        if self._start is None:
            self._start = time.monotonic()
        # pace to real time
        target = self._start + (self._pts / AUDIO_SAMPLE_RATE)
        wait = target - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)

        needed = AUDIO_SAMPLES * 2  # int16 mono
        async with self._lock:
            chunk = bytes(self._buffer[:needed])
            del self._buffer[:len(chunk)]
        if len(chunk) < needed:
            chunk += b"\x00" * (needed - len(chunk))

        samples = np.frombuffer(chunk, dtype=np.int16).reshape(1, -1)
        frame = AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = AUDIO_SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, AUDIO_SAMPLE_RATE)
        self._pts += AUDIO_SAMPLES
        return frame


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int = AUDIO_SAMPLE_RATE) -> bytes:
    """Cheap linear resampler for TTS→WebRTC rate matching."""
    if src_rate == dst_rate:
        return pcm
    x = np.frombuffer(pcm, dtype=np.int16)
    n_out = int(len(x) * dst_rate / src_rate)
    idx = np.linspace(0, len(x) - 1, n_out)
    y = np.interp(idx, np.arange(len(x)), x.astype(np.float32))
    return y.astype(np.int16).tobytes()
