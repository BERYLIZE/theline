"""The conversation loop: mic → ASR → brain → TTS → avatar + audio track.

This is the latency-critical 'nervous system' the LLM framework can't provide:
- partial transcripts arm a fast-react state (gaze/attention could hook here)
- final transcript triggers the brain; sentences stream to TTS immediately
- user speech during playback = barge-in: cancel TTS, flush audio + avatar
"""
import asyncio
import logging
from typing import Optional

from .avatar import BaseAvatar
from .brain import Brain
from .speech import SAMPLE_RATE_OUT, StreamingASR, StreamingTTS
from .webrtc import TTSAudioTrack, resample_pcm16

log = logging.getLogger("pipeline")


class Session:
    def __init__(self, avatar: BaseAvatar, audio_track: TTSAudioTrack):
        self.avatar = avatar
        self.audio_track = audio_track
        self.brain = Brain()
        self.asr = StreamingASR()
        self.tts = StreamingTTS()
        self.mic_queue: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()
        self._speak_task: Optional[asyncio.Task] = None

    async def run(self) -> None:
        """Main loop: consume ASR events until the mic stream ends."""
        async for text, is_final in self.asr.transcribe(self.mic_queue):
            if not is_final:
                if self._speak_task and not self._speak_task.done():
                    self._barge_in()
                continue
            log.info("user: %s", text)
            if self._speak_task and not self._speak_task.done():
                self._barge_in()
            self._speak_task = asyncio.create_task(self._respond(text))

    def _barge_in(self) -> None:
        log.info("barge-in: cancelling current reply")
        if self._speak_task:
            self._speak_task.cancel()
        self.audio_track.clear()
        self.avatar.interrupt()

    async def _respond(self, user_text: str) -> None:
        try:
            async for sentence in self.brain.respond(user_text):
                log.info("beryl: %s", sentence)
                async for pcm in self.tts.synthesize(sentence):
                    # one PCM chunk fans out to both consumers in parallel
                    await asyncio.gather(
                        self.audio_track.push(resample_pcm16(pcm, SAMPLE_RATE_OUT)),
                        self.avatar.push_audio(pcm, SAMPLE_RATE_OUT),
                    )
        except asyncio.CancelledError:
            pass  # barge-in
        except Exception:
            log.exception("response pipeline failed")
