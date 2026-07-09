"""Central configuration loaded from environment (.env supported)."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class Config:
    # NIM cloud LLM
    nim_api_key: str = field(default_factory=lambda: os.environ["NIM_API_KEY"])
    nim_base_url: str = os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
    nim_llm_model: str = os.getenv("NIM_LLM_MODEL", "nvidia/nemotron-3-ultra")

    # Riva speech
    riva_server: str = os.getenv("RIVA_SERVER", "grpc.nvcf.nvidia.com:443")
    riva_use_ssl: bool = field(default_factory=lambda: _bool("RIVA_USE_SSL", True))
    riva_function_id_asr: str = os.getenv("RIVA_FUNCTION_ID_ASR", "")
    riva_function_id_tts: str = os.getenv("RIVA_FUNCTION_ID_TTS", "")
    riva_tts_voice: str = os.getenv("RIVA_TTS_VOICE", "English-US.Female-1")

    # Avatar renderer
    avatar_backend: str = os.getenv("AVATAR_BACKEND", "idle")
    musetalk_dir: str = os.getenv("MUSETALK_DIR", "./third_party/MuseTalk")
    avatar_id: str = os.getenv("AVATAR_ID", "avatar1")
    avatar_fps: int = int(os.getenv("AVATAR_FPS", "25"))
    video_width: int = int(os.getenv("VIDEO_WIDTH", "512"))
    video_height: int = int(os.getenv("VIDEO_HEIGHT", "512"))

    # Server
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8010"))


CONFIG = Config()
