"""Transcription and translation adapters.

Providers are selected by env vars (see config.py). Without real API keys,
use the mock providers: they return clearly-labelled sample data so the full
pipeline can be tested end to end. Mock output is NOT a real transcription.
"""
import base64
import json
import subprocess
from dataclasses import dataclass

import httpx

from . import config


@dataclass
class Segment:
    start: float  # seconds
    end: float
    ko: str
    zh: str = ""


# ---------------- Transcription ----------------

_MOCK_LINES = [
    ("안녕하세요, 오늘도 와줘서 고마워요.", "大家好，谢谢你们今天也来。"),
    ("요즘 연습을 열심히 하고 있어요.", "最近在努力练习。"),
    ("다음 무대도 기대해 주세요.", "请期待下一个舞台。"),
    ("사랑해요, 또 만나요.", "爱你们，下次见。"),
]


def transcribe_mock(audio_path: str, duration: float) -> list[Segment]:
    """MOCK: sample Korean lines spread over the audio duration. Not real STT."""
    segs, t, i = [], 0.0, 0
    step = 3.0
    while t < max(duration, step):
        ko, _ = _MOCK_LINES[i % len(_MOCK_LINES)]
        segs.append(Segment(t, min(t + step, max(duration, t + step)), f"[mock] {ko}"))
        t += step
        i += 1
        if i >= 20:
            break
    return segs


def transcribe_google(audio_path: str, duration: float) -> list[Segment]:
    """Google Cloud Speech-to-Text (sync recognize, <= ~1 min audio).

    Longer audio needs async recognize with a GCS URI; see README.
    Key from env GOOGLE_SPEECH_API_KEY only.
    """
    if not config.GOOGLE_SPEECH_API_KEY:
        raise RuntimeError("GOOGLE_SPEECH_API_KEY not set")
    if duration > 55:
        raise RuntimeError("Google sync STT limited to ~55s; use async+GCS for longer (see README)")
    audio_b64 = base64.b64encode(open(audio_path, "rb").read()).decode()
    body = {
        "config": {
            "encoding": "LINEAR16",
            "sampleRateHertz": 16000,
            "languageCode": "ko-KR",
            "enableWordTimeOffsets": True,
            "enableAutomaticPunctuation": True,
        },
        "audio": {"content": audio_b64},
    }
    r = httpx.post(
        "https://speech.googleapis.com/v1/speech:recognize",
        params={"key": config.GOOGLE_SPEECH_API_KEY},
        json=body, timeout=120,
    )
    r.raise_for_status()
    segs = []
    for result in r.json().get("results", []):
        alt = result["alternatives"][0]
        words = alt.get("words", [])
        if words:
            start = float(words[0]["startTime"].rstrip("s"))
            end = float(words[-1]["endTime"].rstrip("s"))
        else:
            start, end = 0.0, duration
        segs.append(Segment(start, end, alt["transcript"].strip()))
    return segs


def transcribe_whisper(audio_path: str, duration: float) -> list[Segment]:
    """Local Whisper via the `whisper` CLI (openai-whisper), if installed.

    Intended for the Colab GPU / bigger server route; not bundled in MVP deps.
    """
    out = subprocess.run(
        ["whisper", audio_path, "--model", config.WHISPER_MODEL,
         "--language", "ko", "--output_format", "json", "--output_dir", "/tmp"],
        capture_output=True, text=True, timeout=3600,
    )
    if out.returncode != 0:
        raise RuntimeError(f"whisper CLI failed (installed?): {out.stderr[-500:]}")
    import pathlib
    stem = pathlib.Path(audio_path).stem
    data = json.loads(open(f"/tmp/{stem}.json").read())
    return [Segment(s["start"], s["end"], s["text"].strip()) for s in data["segments"]]


def transcribe(audio_path: str, duration: float) -> list[Segment]:
    provider = config.TRANSCRIBE_PROVIDER
    if provider == "google":
        return transcribe_google(audio_path, duration)
    if provider == "whisper":
        return transcribe_whisper(audio_path, duration)
    return transcribe_mock(audio_path, duration)


# ---------------- Translation ----------------

_MOCK_ZH = {ko: zh for ko, zh in _MOCK_LINES}


def translate_mock(segs: list[Segment]) -> list[Segment]:
    """MOCK: dictionary lookup for sample lines. Not real translation."""
    for s in segs:
        raw = s.ko.replace("[mock] ", "")
        s.zh = "[mock] " + _MOCK_ZH.get(raw, "（示例译文）")
    return segs


def _translate_batch_llm(lines: list[str], call) -> list[str]:
    prompt = (
        "把下面编号的韩语字幕逐行翻译成简体中文。保留编号，每行一条译文，"
        "口语化、符合追星粉丝语境，不要解释。\n"
        + "\n".join(f"{i+1}. {line}" for i, line in enumerate(lines))
    )
    text = call(prompt)
    out = {}
    for row in text.strip().splitlines():
        row = row.strip()
        if ". " in row:
            num, _, zh = row.partition(". ")
            if num.isdigit():
                out[int(num)] = zh.strip()
    return [out.get(i + 1, "") for i in range(len(lines))]


def translate_qwen(segs: list[Segment]) -> list[Segment]:
    if not config.QWEN_API_KEY:
        raise RuntimeError("QWEN_API_KEY not set")
    def call(prompt: str) -> str:
        r = httpx.post(
            f"{config.QWEN_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {config.QWEN_API_KEY}"},
            json={"model": config.QWEN_MODEL,
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    for s, zh in zip(segs, _translate_batch_llm([s.ko for s in segs], call)):
        s.zh = zh
    return segs


def translate_gemini(segs: list[Segment]) -> list[Segment]:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set")
    def call(prompt: str) -> str:
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent",
            params={"key": config.GEMINI_API_KEY},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    for s, zh in zip(segs, _translate_batch_llm([s.ko for s in segs], call)):
        s.zh = zh
    return segs


def translate(segs: list[Segment]) -> list[Segment]:
    provider = config.TRANSLATE_PROVIDER
    if provider == "qwen":
        return translate_qwen(segs)
    if provider == "gemini":
        return translate_gemini(segs)
    return translate_mock(segs)
