"""aiohttp server: serves the demo page and WebRTC signaling.

Browser mic audio comes in over the peer connection, is downsampled to 16 kHz
PCM for Riva ASR; avatar video + TTS audio go back on the same connection.
"""
import asyncio
import json
import logging
from pathlib import Path

import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription

from .avatar import MuseTalkAvatar, make_avatar
from .config import CONFIG
from .pipeline import Session
from .speech import SAMPLE_RATE_IN
from .webrtc import AvatarVideoTrack, TTSAudioTrack

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("server")

ROOT = Path(__file__).parent
pcs: set = set()


async def index(_request: web.Request) -> web.Response:
    return web.FileResponse(ROOT / "static" / "index.html")


async def offer(request: web.Request) -> web.Response:
    params = await request.json()
    pc = RTCPeerConnection()
    pcs.add(pc)

    avatar = make_avatar()
    audio_track = TTSAudioTrack()
    session = Session(avatar, audio_track)

    pc.addTrack(AvatarVideoTrack(avatar))
    pc.addTrack(audio_track)

    tasks = [asyncio.create_task(session.run())]
    if isinstance(avatar, MuseTalkAvatar):
        tasks.append(asyncio.create_task(avatar.run()))

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            tasks.append(asyncio.create_task(_pump_mic(track, session)))

    @pc.on("connectionstatechange")
    async def on_state():
        if pc.connectionState in ("failed", "closed"):
            for t in tasks:
                t.cancel()
            await session.mic_queue.put(None)
            pcs.discard(pc)

    await pc.setRemoteDescription(RTCSessionDescription(**params))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return web.json_response(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})


async def _pump_mic(track, session: Session) -> None:
    """Browser audio (48 kHz) → 16 kHz mono PCM chunks for ASR."""
    from .webrtc import resample_pcm16
    try:
        while True:
            frame = await track.recv()
            pcm = frame.to_ndarray()
            if pcm.ndim == 2:  # (channels, samples) → mono
                pcm = pcm.mean(axis=0)
            pcm16 = pcm.astype(np.int16).tobytes()
            await session.mic_queue.put(
                resample_pcm16(pcm16, frame.sample_rate, SAMPLE_RATE_IN))
    except Exception:
        await session.mic_queue.put(None)


async def on_shutdown(_app: web.Application) -> None:
    await asyncio.gather(*[pc.close() for pc in pcs])
    pcs.clear()


def main() -> None:
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.router.add_static("/static/", ROOT / "static")
    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host=CONFIG.host, port=CONFIG.port)


if __name__ == "__main__":
    main()
