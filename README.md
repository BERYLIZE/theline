# theline — live conversational avatar

Real-time talking avatar: **mic → Riva ASR (NIM cloud) → Nemotron (NIM cloud) →
Riva TTS (NIM cloud) → MuseTalk lip-sync (local GPU) → WebRTC to browser.**

The cost model is the point: everything except the face runs on NIM cloud
endpoints (your API key, no GPU rental). The rented GPU renders the face only.
No LangChain — the glue is plain async Python; the brain is a direct
OpenAI-compatible client with Pydantic structured output.

```
browser mic ──WebRTC──▶ server ──16k PCM──▶ Riva ASR (stream)
                                              │ partial → barge-in
                                              ▼ final
                                        Brain (Nemotron)
                                          │ sentences (stream)
                                          ▼
                                     Riva TTS (stream)
                                     │ PCM chunks
                        ┌────────────┴────────────┐
                        ▼                         ▼
                 TTSAudioTrack              MuseTalk avatar
                 (browser audio)           (30fps lip-sync)
                        └───────────WebRTC────────┘
```

## Quick start (no GPU, verifies the whole loop)

```bash
cp .env.example .env      # fill NIM_API_KEY + Riva function IDs
pip install -r requirements.txt
AVATAR_BACKEND=idle python -m app.server
# open http://localhost:8010, click Start, speak
```

`idle` mode renders a placeholder video track but runs the full
ASR→LLM→TTS→audio path — use it to measure end-to-end latency before paying
for a GPU.

## GPU box (RunPod/Vast, 24 GB: 4090 / A10G / L4)

```bash
bash scripts/setup_musetalk.sh                       # clone + HF weights
# prepare your avatar once, from a short front-facing video:
(cd third_party/MuseTalk && python -m scripts.realtime_inference \
    --avatar_id avatar1 --preparation --video_path /path/to/face.mp4)
AVATAR_BACKEND=musetalk python -m app.server
```

Or containerized: `docker compose up --build` (host networking for WebRTC UDP).

## Layout

| File | Role |
|---|---|
| `app/brain.py` | Nemotron via NIM, sentence-streamed replies + DirectorPlan |
| `app/speech.py` | Riva streaming ASR + TTS (gRPC, async-bridged) |
| `app/avatar.py` | `IdleAvatar` (free) / `MuseTalkAvatar` (GPU) behind one interface |
| `app/webrtc.py` | aiortc video/audio tracks, barge-in-aware audio buffer |
| `app/pipeline.py` | The conversation loop: streaming, interruption, fan-out |
| `app/server.py` | Signaling + static demo page |

## Swapping to the all-open stack

The interfaces are backend-agnostic. To go fully open-source later:
ASR → Qwen3-ASR / Parakeet; LLM → Qwen3-8B on an HF Inference Endpoint
(OpenAI-compatible, only `NIM_BASE_URL`/model change); TTS → Qwen3-TTS with
your cloned voice; face → LongCat-Video-Avatar-1.5 for higher realism.

## Security

Never commit `.env`. Any key that has ever been pasted into a chat, uploaded,
or logged is compromised — rotate it before going live.
