"""Transcription and translation adapters.

Providers are selected by env vars (see config.py). Without real API keys,
use the mock providers: they return clearly-labelled sample data so the full
pipeline can be tested end to end. Mock output is NOT a real transcription.
"""
import base64
import html as html_mod
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import config


@dataclass
class Segment:
    start: float  # seconds
    end: float
    ko: str
    zh: str = ""



# ---------------- Google auth (API key env, else VM service account) ----------------

_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/token"
)
_token_cache = {"value": "", "expires_at": 0.0}


def _metadata_access_token() -> str:
    """OAuth token from the GCP VM metadata server (no key on disk)."""
    now = time.time()
    if _token_cache["value"] and _token_cache["expires_at"] - 60 > now:
        return _token_cache["value"]
    r = httpx.get(_METADATA_TOKEN_URL,
                  headers={"Metadata-Flavor": "Google"}, timeout=5)
    r.raise_for_status()
    data = r.json()
    _token_cache["value"] = data["access_token"]
    _token_cache["expires_at"] = now + float(data.get("expires_in", 3600))
    return _token_cache["value"]


def _google_auth(api_key: str):
    """Return (params, headers): env API key first, else metadata token."""
    if api_key:
        return {"key": api_key}, {}
    try:
        token = _metadata_access_token()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            "no Google API key in env and metadata token unavailable "
            f"(not on a GCP VM?): {e}") from e
    return {}, {"Authorization": f"Bearer {token}"}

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


def _recognize_chunk(audio_path: str, offset: float, chunk_dur: float) -> list[Segment]:
    """One sync-recognize call for a <=50s chunk; times shifted by offset."""
    params, headers = _google_auth(config.GOOGLE_SPEECH_API_KEY)
    audio_b64 = base64.b64encode(Path(audio_path).read_bytes()).decode()
    alt_langs = [c for c in config.ALTERNATIVE_LANGUAGES
                 if c != config.SOURCE_LANGUAGE][:3]
    body = {
        "config": {
            "encoding": "LINEAR16",
            "sampleRateHertz": 16000,
            "languageCode": config.SOURCE_LANGUAGE,
            "alternativeLanguageCodes": alt_langs,
            "enableWordTimeOffsets": True,
            "enableAutomaticPunctuation": True,
            "model": config.SPEECH_MODEL,
            "useEnhanced": True,
        },
        "audio": {"content": audio_b64},
    }
    r = httpx.post(
        "https://speech.googleapis.com/v1/speech:recognize",
        params=params, headers=headers, json=body, timeout=180,
    )
    if r.status_code == 400:
        # Some model/language combos are rejected; retry plainer configs.
        for drop in (("useEnhanced",), ("useEnhanced", "model"),
                     ("useEnhanced", "model", "alternativeLanguageCodes")):
            cfg = {k: v for k, v in body["config"].items() if k not in drop}
            r = httpx.post(
                "https://speech.googleapis.com/v1/speech:recognize",
                params=params, headers=headers,
                json={"config": cfg, "audio": body["audio"]}, timeout=180,
            )
            if r.status_code != 400:
                break
    if r.status_code >= 400:
        raise RuntimeError(f"Google Speech {r.status_code}: {r.text[:300]}")
    segs = []
    for result in r.json().get("results", []):
        alt = result["alternatives"][0]
        text = alt.get("transcript", "").strip()
        if not text:
            continue
        words = alt.get("words", [])
        if words:
            start = float(words[0]["startTime"].rstrip("s"))
            end = float(words[-1]["endTime"].rstrip("s"))
        else:
            start, end = 0.0, chunk_dur
        segs.append(Segment(offset + start, offset + end, text))
    return segs


def _recognize_chunk_v2(audio_path: str, offset: float, chunk_dur: float) -> list[Segment]:
    """Speech-to-Text V2 (Chirp), much better with noisy background audio."""
    params, headers = _google_auth(config.GOOGLE_SPEECH_API_KEY)
    audio_b64 = base64.b64encode(Path(audio_path).read_bytes()).decode()
    region = config.SPEECH_V2_REGION
    url = (f"https://{region}-speech.googleapis.com/v2/projects/"
           f"{config.GOOGLE_PROJECT}/locations/{region}/recognizers/_:recognize")
    body = {
        "config": {
            "explicitDecodingConfig": {
                "encoding": "LINEAR16",
                "sampleRateHertz": 16000,
                "audioChannelCount": 1,
            },
            "languageCodes": [config.SOURCE_LANGUAGE],
            "model": config.SPEECH_V2_MODEL,
            "features": {"enableAutomaticPunctuation": True,
                         "enableWordTimeOffsets": True},
        },
        "content": audio_b64,
    }
    r = httpx.post(url, params=params, headers=headers, json=body, timeout=180)
    if r.status_code >= 400:
        raise RuntimeError(f"Google Speech V2 {r.status_code}: {r.text[:300]}")
    segs = []
    for result in r.json().get("results", []):
        alts = result.get("alternatives", [])
        if not alts:
            continue
        text = alts[0].get("transcript", "").strip()
        if not text:
            continue
        words = alts[0].get("words", [])
        def _t(v):
            return float(str(v).rstrip("s")) if v else 0.0
        if words:
            start, end = _t(words[0].get("startOffset")), _t(words[-1].get("endOffset"))
        else:
            start, end = 0.0, chunk_dur
        segs.append(Segment(offset + start, offset + max(end, start + 0.5), text))
    return segs


def _recognize_chunk_any(audio_path: str, offset: float, chunk_dur: float) -> list[Segment]:
    try:
        segs = _recognize_chunk_v2(audio_path, offset, chunk_dur)
        if segs:
            return segs
    except Exception:
        pass
    return _recognize_chunk(audio_path, offset, chunk_dur)


def transcribe_google(audio_path: str, duration: float) -> list[Segment]:
    """Google Cloud Speech-to-Text, chunked for long audio.

    Sync recognize caps at ~1 minute, so audio is sliced into 50s chunks
    with ffmpeg and recognized sequentially; segment times are offset back
    onto the original timeline. Auth: GOOGLE_SPEECH_API_KEY env, else the
    VM service-account token from the metadata server.
    """
    chunk_sec = 50.0
    if duration <= chunk_sec:
        return _recognize_chunk_any(audio_path, 0.0, duration)
    segs: list[Segment] = []
    with tempfile.TemporaryDirectory(prefix="stt-chunks-") as tmp:
        offset = 0.0
        idx = 0
        while offset < duration:
            chunk_path = str(Path(tmp) / f"chunk-{idx:04d}.wav")
            out = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", str(offset),
                 "-t", str(chunk_sec), "-i", audio_path,
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", chunk_path],
                capture_output=True, text=True, timeout=300,
            )
            if out.returncode != 0:
                raise RuntimeError(f"ffmpeg chunk failed: {out.stderr[-300:]}")
            segs.extend(_recognize_chunk_any(
                chunk_path, offset, min(chunk_sec, duration - offset)))
            offset += chunk_sec
            idx += 1
    segs.sort(key=lambda s: s.start)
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



def translate_google(segs: list[Segment]) -> list[Segment]:
    """Google Cloud Translation v2 -> zh-CN, batched.

    Source language is left unset so the API auto-detects (ko/ja/en/th...).
    Auth: GOOGLE_TRANSLATE_API_KEY env, else metadata-server token.
    """
    params, headers = _google_auth(config.GOOGLE_TRANSLATE_API_KEY)
    lines = [s.ko for s in segs]
    out: list[str] = []
    i = 0
    while i < len(lines):
        batch, chars = [], 0
        while i + len(batch) < len(lines) and len(batch) < 50 \
                and chars + len(lines[i + len(batch)]) <= 10000:
            batch.append(lines[i + len(batch)])
            chars += len(batch[-1])
        if not batch:  # single over-long line: send it alone
            batch = [lines[i]]
        r = httpx.post(
            "https://translation.googleapis.com/language/translate/v2",
            params=params, headers=headers,
            json={"q": batch, "target": "zh-CN", "format": "text"},
            timeout=120,
        )
        r.raise_for_status()
        translations = r.json()["data"]["translations"]
        out.extend(html_mod.unescape(t["translatedText"])
                   for t in translations)
        i += len(batch)
    for s, zh in zip(segs, out):
        s.zh = zh
    return segs


def translate(segs: list[Segment]) -> list[Segment]:
    provider = config.TRANSLATE_PROVIDER
    if provider == "google":
        return translate_google(segs)
    if provider == "qwen":
        return translate_qwen(segs)
    if provider == "gemini":
        return translate_gemini(segs)
    return translate_mock(segs)
