import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"

# Provider selection: mock | google | whisper  /  mock | qwen | gemini
TRANSCRIBE_PROVIDER = os.getenv("TRANSCRIBE_PROVIDER", "mock").lower()
TRANSLATE_PROVIDER = os.getenv("TRANSLATE_PROVIDER", "mock").lower()

# API keys: environment only, never hardcode
GOOGLE_SPEECH_API_KEY = os.getenv("GOOGLE_SPEECH_API_KEY", "")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
# On-screen OCR: auto (tesseract kor if installed, else mock) | tesseract | mock
OCR_PROVIDER = os.getenv("OCR_PROVIDER", "auto").lower()

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
MAX_DURATION_SEC = int(os.getenv("MAX_DURATION_SEC", "600"))  # 10 min MVP limit
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".aac"}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
