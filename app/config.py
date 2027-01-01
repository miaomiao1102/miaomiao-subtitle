import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"

# Provider selection: mock | google | whisper  /  mock | google | qwen | gemini
TRANSCRIBE_PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "mock").lower()
TRANSLATE_PROVIDER = os.getenv("TRANSLATE_PROVIDER", "mock").lower()

# API keys: environment only, never hardcode
GOOGLE_SPEECH_API_KEY = os.getenv("GOOGLE_SPEECH_API_KEY", "")
GOOGLE_TRANSLATE_API_KEY = os.getenv("GOOGLE_TRANSLATE_API_KEY", "")
# Source language for speech recognition; alternatives help auto-detect
# Japanese / English / Thai material when the primary guess is wrong.
SOURCE_LANGUAGE = os.getenv("SOURCE_LANGUAGE", "ko-KR")
ALTERNATIVE_LANGUAGES = [
    x.strip() for x in os.getenv(
        "ALTERNATIVE_LANGUAGES", "zh-CN,ja-JP,en-US").split(",") if x.strip()
]
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3.8-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_API_KEY_2 = os.getenv("GEMINI_API_KEY_2", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash")
# AI translation provider default: gemini | qwen | off.
# Auto-off per provider when its API key is empty; keys only via env.
REFINE_PROVIDER = os.getenv("REFINE_PROVIDER", "gemini").lower()
REFINE_BATCH_SIZE = int(os.getenv("REFINE_BATCH_SIZE", "100"))
REFINE_MAX_CHARS = int(os.getenv("REFINE_MAX_CHARS", "200000"))
REFINE_TIMEOUT_SEC = float(os.getenv("REFINE_TIMEOUT_SEC", "180"))
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
# On-screen OCR: auto (tesseract kor if installed, else mock) | tesseract | mock
OCR_PROVIDER = os.getenv("OCR_PROVIDER", "auto").lower()
# 画面字幕本地 OCR（可选，未装自动回退 Gemini 视觉）:
# auto = 装了 paddleocr/easyocr 就本地认（省 Gemini 额度），都没装走 Gemini
# paddle | easyocr | gemini 可强制。本地引擎不进 requirements.txt，
# 服务器真装时另装 paddlepaddle+paddleocr（韩语模型 korean）。
ONSCREEN_OCR_PROVIDER = os.getenv("ONSCREEN_OCR_PROVIDER", "auto").lower()
ONSCREEN_OCR_MIN_CONF = float(os.getenv("ONSCREEN_OCR_MIN_CONF", "0.5"))

SPEECH_MODEL = os.getenv("SPEECH_MODEL", "video")
GOOGLE_PROJECT = os.getenv("GOOGLE_PROJECT", "tokyo-vpn-519422")
# chirp_3（抗噪+说话人分离）只在 us/eu 等多区域有，旧的 us-central1
# 是 chirp_2 的区域；adapters 会按模型自动映射，这里默认 us。
SPEECH_V2_REGION = os.getenv("SPEECH_V2_REGION", "us")
SPEECH_V2_MODEL = os.getenv("SPEECH_V2_MODEL", "chirp_3")
# 说话人分离开关（chirp_3 / V1 均支持，ko-KR 在名单内，不另收费）
DIARIZATION = os.getenv("DIARIZATION", "1").lower() not in ("0", "false", "off")
MAX_SPEAKERS = int(os.getenv("MAX_SPEAKERS", "8"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
MAX_DURATION_SEC = int(os.getenv("MAX_DURATION_SEC", "3600"))  # 1 hour
# Invite code gate: empty = no check (local dev); set in production.
INVITE_CODE = os.getenv("INVITE_CODE", "")
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))
JOB_RETENTION_HOURS = float(os.getenv("JOB_RETENTION_HOURS", "24"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".aac"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
