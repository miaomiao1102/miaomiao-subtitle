"""Transcription and translation adapters.

Providers are selected by env vars (see config.py). Without real API keys,
use the mock providers: they return clearly-labelled sample data so the full
pipeline can be tested end to end. Mock output is NOT a real transcription.
"""
import base64
import importlib
import importlib.util
import html as html_mod
import json
import re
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
    refined: bool = False  # True once AI refine overwrote zh
    kind: str = "caption"   # caption | annotation （画面标注）
    bbox: dict | None = None  # annotation: {x,y,w,h} ratios of frame
    speaker: int | None = None  # 说话人分离标签（1 起），无分离时 None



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


# ---------------- Sentence splitting ----------------
# Chirp often returns a whole paragraph as one result. Split into
# subtitle-sized lines BEFORE translation so each line is translated,
# displayed and burned on its own beat.
_SENT_END = "。！？.!?…"
_MAX_SEG_SEC = 4.0      # cut a line once it runs this long
_MAX_SEG_CHARS = 22     # ... or this many non-space characters
_MIN_SEG_SEC = 0.4      # fragments shorter than this merge into a neighbour


def _is_tiny(seg: Segment) -> bool:
    text = seg.ko.strip()
    if seg.end - seg.start < _MIN_SEG_SEC:
        return True
    return len(text) <= 2 and not any(c in _SENT_END for c in text)


def _merge_tiny(segs: list[Segment]) -> list[Segment]:
    """Merge flicker-short fragments into the previous line (or the next
    one when the fragment is first)."""
    out: list[Segment] = []
    pending: Segment | None = None
    for seg in segs:
        if pending is not None:
            if pending.speaker is not None and seg.speaker is not None \
                    and pending.speaker != seg.speaker:
                out.append(pending)  # 不同说话人不合并，碎片也独立成句
            else:
                seg = Segment(pending.start, seg.end,
                              (pending.ko + " " + seg.ko).strip(),
                              speaker=pending.speaker or seg.speaker)
            pending = None
        if _is_tiny(seg):
            if out and not (out[-1].speaker is not None
                            and seg.speaker is not None
                            and out[-1].speaker != seg.speaker):
                prev = out[-1]
                out[-1] = Segment(prev.start, seg.end,
                                  (prev.ko + " " + seg.ko).strip(),
                                  speaker=prev.speaker or seg.speaker)
            elif out:
                out.append(seg)
            else:
                pending = seg
        else:
            out.append(seg)
    if pending is not None:
        out.append(pending)
    return out


def _join_words(words: list[str]) -> str:
    text = ""
    for w in words:
        if not text or w[:1] in _SENT_END + ",，、)）」』":
            text += w
        else:
            text += " " + w
    return text.strip()


def _attach_punctuation(words, transcript: str):
    """Best effort: Chirp word tokens may drop the punctuation that the
    transcript has. If the two match apart from spaces/punctuation, copy
    the punctuation back onto the word it follows."""
    concat = "".join(w[0] for w in words)
    bounds, pos = [], 0
    for w in words:
        pos += len(w[0])
        bounds.append(pos)
    out = [list(w) for w in words]
    j = 0  # index into concat
    for ch in transcript:
        if ch.isspace():
            continue
        if j < len(concat) and ch == concat[j]:
            j += 1
        elif ch in _SENT_END + ",，、" and j > 0:
            idx = next(i for i, b in enumerate(bounds) if b >= j)
            out[idx][0] += ch
        else:
            return words  # transcript and words diverge; keep words as-is
    return [tuple(w) for w in out]


def _word_speaker(word):
    return word[3] if len(word) > 3 else None


def _cur_speaker(cur):
    """Majority speaker label of the words in one line."""
    labels = [s for s in (_word_speaker(w) for w in cur) if s is not None]
    if not labels:
        return None
    return max(set(labels), key=labels.count)


def _split_words(words, offset: float) -> list[Segment]:
    """words: [(text, start, end, speaker?)] relative to chunk. Cut on
    sentence punctuation, ~4s duration, ~22 chars, or a speaker change,
    always at a word boundary."""
    segs, cur = [], []

    def flush():
        if cur:
            segs.append(Segment(
                offset + cur[0][1], offset + cur[-1][2],
                _join_words([w[0] for w in cur]), speaker=_cur_speaker(cur)))

    for word in words:
        spk, cur_spk = _word_speaker(word), _cur_speaker(cur)
        if cur and spk is not None and cur_spk is not None and spk != cur_spk:
            flush()
            cur = []
        cur.append(word)
        text = _join_words([w[0] for w in cur])
        dur = cur[-1][2] - cur[0][1]
        chars = len(re.sub(r"\s", "", text))
        tail = text.rstrip("\"')）」』")
        if (tail and tail[-1] in _SENT_END) or dur >= _MAX_SEG_SEC \
                or chars >= _MAX_SEG_CHARS:
            flush()
            cur = []
    flush()
    return _merge_tiny(segs)


def _split_text(text: str, start: float, end: float) -> list[Segment]:
    """No word offsets: split on punctuation (then length), allocate the
    segment's time span proportionally to character count."""
    pieces = [m.group(0).strip() for m in
              re.finditer(r"[^。！？.!?…]+[。！？.!?…]*", text) if m.group(0).strip()]
    lines: list[str] = []
    for piece in pieces:
        while len(re.sub(r"\s", "", piece)) > _MAX_SEG_CHARS:
            # cut at the last space/comma within the char budget
            budget, count, cut = _MAX_SEG_CHARS, 0, -1
            for i, ch in enumerate(piece):
                if not ch.isspace():
                    count += 1
                if ch in " ,，、" and count <= budget:
                    cut = i
                if count > budget:
                    break
            if cut <= 0:
                cut = budget
            lines.append(piece[:cut].strip(" ,，、"))
            piece = piece[cut:].strip(" ,，、")
        if piece:
            lines.append(piece)
    if not lines:
        return []
    total = sum(max(len(re.sub(r"\s", "", ln)), 1) for ln in lines)
    span = max(end - start, 0.1 * len(lines))
    segs, t = [], start
    for ln in lines:
        dur = span * max(len(re.sub(r"\s", "", ln)), 1) / total
        segs.append(Segment(t, t + dur, ln))
        t += dur
    segs[-1].end = max(end, segs[-1].start + 0.1)
    return _merge_tiny(segs)


def _segments_from_result(text: str, words, offset: float,
                          chunk_dur: float) -> list[Segment]:
    """words: [(text, start, end, speaker?)] relative to chunk, may be empty."""
    words = [(w[0], w[1], w[2], w[3] if len(w) > 3 else None)
             for w in words if w[0].strip() and w[2] > w[1]]
    if words:
        return _split_words(_attach_punctuation(words, text), offset)
    return _split_text(text, offset, offset + chunk_dur)



# ---------------- Glossary -> speech adaptation ----------------

def _glossary_phrases(glossary: str, cap: int = 300) -> list[str]:
    """Split the UI glossary string into biasing phrases for Chirp.

    UI format: "AND2BLE, 앤투블, N:DCLO ANDCLO 앤클로, 章昊 장하오
    ZHANG HAO, ..." — keep each comma chunk (multi-word sequence hint)
    plus its individual tokens (group/member/fandom names), deduped.
    """
    out: list[str] = []
    seen: set[str] = set()
    def add(tok: str):
        tok = tok.strip(" \t|/·")
        if len(tok) >= 2 and tok not in seen and len(out) < cap:
            seen.add(tok); out.append(tok)
    for chunk in re.split(r"[,，、;；\n]+", glossary or ""):
        chunk = chunk.strip()
        if not chunk:
            continue
        if " " in chunk and len(chunk) <= 40:
            add(chunk)
        for tok in re.split(r"[\s|/]+", chunk):
            add(tok)
    return out


def _v2_adaptation(phrases: list[str]) -> dict:
    """Speech-to-Text V2 model adaptation (inline PhraseSet).

    REST shape: config.adaptation.phraseSets[].inlinePhraseSet.phrases[]
    each {"value": ..., "boost": ...}.
    """
    return {"phraseSets": [{"inlinePhraseSet": {"phrases": [
        {"value": ph, "boost": 10} for ph in phrases]}}]}


def _recognize_chunk(audio_path: str, offset: float, chunk_dur: float,
                     phrases: list[str] | None = None) -> list[Segment]:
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
            "diarizationConfig": {
                "enableSpeakerDiarization": True,
                "minSpeakerCount": 1,
                "maxSpeakerCount": config.MAX_SPEAKERS,
            },
        },
        "audio": {"content": audio_b64},
    }
    if phrases:
        # V1 biasing: speechContexts phrases + boost.
        body["config"]["speechContexts"] = [
            {"phrases": phrases, "boost": 10}]
    r = httpx.post(
        "https://speech.googleapis.com/v1/speech:recognize",
        params=params, headers=headers, json=body, timeout=180,
    )
    if r.status_code == 400:
        # Some model/language combos are rejected; retry plainer configs.
        for drop in (("speechContexts",), ("useEnhanced",),
                     ("useEnhanced", "model"),
                     ("useEnhanced", "model", "diarizationConfig"),
                     ("useEnhanced", "model", "alternativeLanguageCodes",
                      "speechContexts", "diarizationConfig")):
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
        words = [(w.get("word", ""),
                  float(str(w.get("startTime", "0s")).rstrip("s")),
                  float(str(w.get("endTime", "0s")).rstrip("s")),
                  int(w["speakerTag"]) if w.get("speakerTag") else None)
                 for w in alt.get("words", [])]
        segs.extend(_segments_from_result(text, words, offset, chunk_dur))
    return segs


def _parse_speaker_label(value) -> int | None:
    """Chirp 3 word speakerLabel: "1", "speaker_1", ... -> 1."""
    if value is None:
        return None
    m = re.search(r"(\d+)", str(value))
    return int(m.group(1)) if m else None


# chirp_3 只在 us/eu 多区域等少数 location 有；旧配置 us-central1 是
# chirp_2 的区域，配 chirp_3 会直接报错，这里自动映射到 us。
_CHIRP3_LOCATIONS = {"us", "eu", "asia-northeast1", "asia-southeast1",
                     "asia-south1", "europe-west2", "europe-west3",
                     "northamerica-northeast1"}


def _v2_location(model: str) -> str:
    region = (config.SPEECH_V2_REGION or "us").strip()
    if model == "chirp_3" and region not in _CHIRP3_LOCATIONS:
        return "us"
    if model == "chirp_2" and region in ("us", "eu", "global"):
        return "us-central1"
    return region


def _recognize_chunk_v2(audio_path: str, offset: float, chunk_dur: float,
                        phrases: list[str] | None = None,
                        model: str | None = None) -> list[Segment]:
    """Speech-to-Text V2. Default chirp_3: 抗噪更好且带说话人分离
    （chirp_2 不支持 diarization，韩语 ko-KR 在 chirp_3 分离名单内）。"""
    params, headers = _google_auth(config.GOOGLE_SPEECH_API_KEY)
    audio_b64 = base64.b64encode(Path(audio_path).read_bytes()).decode()
    model = model or config.SPEECH_V2_MODEL
    region = _v2_location(model)
    url = (f"https://{region}-speech.googleapis.com/v2/projects/"
           f"{config.GOOGLE_PROJECT}/locations/{region}/recognizers/_:recognize")
    features = {"enableAutomaticPunctuation": True,
                "enableWordTimeOffsets": True}
    if config.DIARIZATION and model == "chirp_3":
        # 空配置即开启说话人分离（官方文档写法）。
        features["diarizationConfig"] = {}
    body = {
        "config": {
            "explicitDecodingConfig": {
                "encoding": "LINEAR16",
                "sampleRateHertz": 16000,
                "audioChannelCount": 1,
            },
            "languageCodes": [config.SOURCE_LANGUAGE],
            "model": model,
            "features": features,
        },
        "content": audio_b64,
    }
    if phrases:
        # Feed group/member/fandom names so e.g. 하오 is not heard as 하와.
        body["config"]["adaptation"] = _v2_adaptation(phrases)
    r = httpx.post(url, params=params, headers=headers, json=body, timeout=180)
    if r.status_code >= 400:
        raise RuntimeError(
            f"Google Speech V2 {model} {r.status_code}: {r.text[:300]}")
    segs = []
    for result in r.json().get("results", []):
        alts = result.get("alternatives", [])
        if not alts:
            continue
        text = alts[0].get("transcript", "").strip()
        if not text:
            continue
        def _t(v):
            return float(str(v).rstrip("s")) if v else 0.0
        words = [(w.get("word", ""), _t(w.get("startOffset")),
                  _t(w.get("endOffset")),
                  _parse_speaker_label(w.get("speakerLabel")))
                 for w in alts[0].get("words", [])]
        segs.extend(_segments_from_result(text, words, offset, chunk_dur))
    return segs


def _speech_seconds(audio_path: str, chunk_dur: float) -> float:
    """粗估这段音频里有多少秒是人声/响声（ffmpeg silencedetect）。
    只用来判断识别结果是不是漏了一大截，估不准不影响字幕本身。"""
    try:
        out = subprocess.run(
            ["ffmpeg", "-i", audio_path, "-af",
             "silencedetect=noise=-38dB:d=0.25", "-f", "null", "-"],
            capture_output=True, text=True, timeout=120)
        silent, start = 0.0, None
        for line in out.stderr.splitlines():
            m = re.search(r"silence_start:\s*([0-9.]+)", line)
            if m:
                start = float(m.group(1))
            m = re.search(r"silence_end:\s*([0-9.]+)", line)
            if m and start is not None:
                silent += max(0.0, float(m.group(1)) - start)
                start = None
        if start is not None:
            silent += max(0.0, chunk_dur - start)
        return max(0.0, chunk_dur - silent)
    except Exception:  # noqa: BLE001 - 估算失败就当不知道
        return 0.0


def _coverage(segs: list[Segment]) -> tuple[float, int]:
    covered = sum(max(0.0, s.end - s.start) for s in segs)
    chars = sum(len(re.sub(r"\s", "", s.ko)) for s in segs)
    return covered, chars


def _recognize_chunk_any(audio_path: str, offset: float, chunk_dur: float,
                         phrases: list[str] | None = None,
                         force_all: bool = False) -> list[Segment]:
    """识别一段音频，带覆盖检查防漏句。

    以前只要返回任意一句就接受，某段漏了大半也悄悄过去。现在先估
    人声秒数，结果覆盖太低（或整段为空但明明有人声）就换模型重试：
    chirp_3+词表 -> chirp_3 无词表 -> chirp_2+词表 -> V1，最后取
    覆盖最全的那份。正常段只跑一次，不多花钱；只有可疑段才重试。
    """
    attempts = [
        lambda: _recognize_chunk_v2(audio_path, offset, chunk_dur, phrases),
    ]
    if phrases:
        attempts.append(
            lambda: _recognize_chunk_v2(audio_path, offset, chunk_dur))
    if config.SPEECH_V2_MODEL != "chirp_2":
        attempts.append(lambda: _recognize_chunk_v2(
            audio_path, offset, chunk_dur, phrases, model="chirp_2"))
    attempts.append(
        lambda: _recognize_chunk(audio_path, offset, chunk_dur, phrases))

    speech = _speech_seconds(audio_path, chunk_dur)
    best: list[Segment] | None = None
    last_error: Exception | None = None
    for i, attempt in enumerate(attempts):
        try:
            segs = attempt()
        except Exception as e:  # noqa: BLE001 - 换下一个模型
            print(f"[stt] offset={offset:.1f} attempt{i} error: {e}",
                  flush=True)
            last_error = e
            continue
        # 取文字最多的那份（覆盖秒数会被拉长的假时间戳骗）。
        if best is None or (_coverage(segs)[1], _coverage(segs)[0]) \
                > (_coverage(best)[1], _coverage(best)[0]):
            best = segs
        covered, chars = _coverage(segs)
        print(f"[stt] offset={offset:.1f} dur={chunk_dur:.1f} "
              f"speech={speech:.1f} attempt{i} segs={len(segs)} "
              f"covered={covered:.1f} chars={chars}", flush=True)
        if force_all:
            continue  # 可疑段：所有模型都听一遍，取文字最多的
        # 结果够全，或这段本来就没什么人声（纯音乐/静音），收工。
        if segs and (speech <= 2.0 or covered >= 0.35 * speech):
            return segs
        if not segs and speech <= 2.0:
            return segs
        # 覆盖太低：继续换模型重试，取最全的。
    if best is not None:
        return best
    if last_error is not None:
        raise last_error
    return []


def _extract_slice(audio_path: str, start: float, dur: float,
                   dst: str, boost: bool = False) -> bool:
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(max(0.0, start)),
           "-t", str(dur), "-i", audio_path]
    if boost:
        # 小声人声补听：动态拉平+放大，让耳语/远处问话浮出来。
        cmd += ["-af", "dynaudnorm=f=150:g=21,volume=1.8"]
    cmd += ["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return out.returncode == 0


def _remap_chunk_speakers(prev: list[Segment], chunk: list[Segment],
                          overlap_start: float,
                          overlap_end: float) -> list[Segment]:
    """把新一段的说话人编号对齐到全局编号。

    每段单独识别时编号从 1 重新数。靠重叠区里同一时刻的两份字幕
    投票对齐：重叠区里新段的说话人 X 和旧段的说话人 Y 时间重合
    最多，就认定 X 就是 Y。没证据时保留原编号（主说话人通常两段
    都是 1 号），冲突时给新编号，绝不把两个人并成一个。
    """
    if not prev or not any(s.speaker is not None for s in chunk):
        return chunk
    votes: dict[int, dict[int, float]] = {}
    for seg in chunk:
        if seg.speaker is None or seg.end <= overlap_start \
                or seg.start >= overlap_end:
            continue
        for old in prev:
            if old.speaker is None:
                continue
            overlap = min(seg.end, old.end) - max(seg.start, old.start)
            if overlap > 0.2:
                votes.setdefault(seg.speaker, {})[old.speaker] = \
                    votes.setdefault(seg.speaker, {}).get(old.speaker, 0) \
                    + overlap
    mapping: dict[int, int] = {}
    used: set[int] = set()
    # 票数高的先定，避免弱证据抢走编号。
    ranked = sorted(
        ((max(v.values()), local, max(v, key=v.get))
         for local, v in votes.items()), reverse=True)
    for _score, local, global_id in ranked:
        if local not in mapping and global_id not in used:
            mapping[local] = global_id
            used.add(global_id)
    next_id = max([s.speaker or 0 for s in prev] + [0]) + 1
    for seg in chunk:
        if seg.speaker is None:
            continue
        if seg.speaker not in mapping:
            if seg.speaker not in used:
                mapping[seg.speaker] = seg.speaker
            else:
                mapping[seg.speaker] = next_id
                next_id += 1
            used.add(mapping[seg.speaker])
        seg.speaker = mapping[seg.speaker]
    return chunk


def _dedupe_overlap(segs: list[Segment]) -> list[Segment]:
    """重叠分段会把同一句话识别两遍：时间重合大半且文字相近的只留
    一份（留文字更全的那份，时间取并集）。"""
    import difflib
    out: list[Segment] = []
    for seg in sorted(segs, key=lambda s: (s.start, s.end)):
        merged = False
        for i in range(len(out) - 1, max(-1, len(out) - 4), -1):
            old = out[i]
            overlap = min(seg.end, old.end) - max(seg.start, old.start)
            shorter = min(seg.end - seg.start, old.end - old.start)
            if shorter <= 0 or overlap < 0.5 * shorter:
                continue
            a = re.sub(r"\s", "", old.ko)
            b = re.sub(r"\s", "", seg.ko)
            if difflib.SequenceMatcher(None, a, b).ratio() < 0.45:
                continue
            keep = seg if len(b) > len(a) else old
            out[i] = Segment(min(old.start, seg.start),
                             max(old.end, seg.end), keep.ko,
                             speaker=keep.speaker or old.speaker
                             or seg.speaker)
            merged = True
            break
        if not merged:
            out.append(seg)
    return sorted(out, key=lambda s: s.start)


def _suspicious_spans(duration: float,
                      segs: list[Segment]) -> list[tuple[float, float, int]]:
    """找出疑似漏句的时间段：(start, end, replace_index)。

    replace_index >= 0 表示这段本身是一句被拉长的稀疏字幕（如 12 秒
    只有一句短句，里面的小声问话被吞了），补听找到更全的结果时
    替换掉它；-1 表示纯空白段，补听结果直接加入。
    """
    segs = sorted(segs, key=lambda x: x.start)
    spans: list[tuple[float, float, int]] = []
    bounds = [(0.0, segs[0].start)] if segs else [(0.0, duration)]
    bounds += [(a.end, b.start) for a, b in zip(segs, segs[1:])]
    if segs:
        bounds.append((segs[-1].end, duration))
    for a, b in bounds:
        if b - a > 3.0:
            spans.append((a, b, -1))
    for i, seg in enumerate(segs):
        dur = seg.end - seg.start
        chars = len(re.sub(r"\s", "", seg.ko))
        if dur > 5.0 and chars < 1.5 * dur:
            spans.append((seg.start, seg.end, i))
    return spans


def _fill_gaps(audio_path: str, duration: float, segs: list[Segment],
               phrases: list[str], on_progress=None) -> list[Segment]:
    """补漏：>3 秒空白段、和被拉长的稀疏句（长时长少字，里面藏着
    小声人声），切出来放大音量、所有模型都重听一遍取文字最多的，
    把漏掉的句子补回来。"""
    segs = sorted(segs, key=lambda x: x.start)
    spans = _suspicious_spans(duration, segs)
    if not spans:
        return segs
    # 最多补 20 个最长的可疑段，防音乐长段把额度烧光。
    spans = sorted(spans, key=lambda g: g[1] - g[0], reverse=True)[:20]
    print(f"[stt] relisten spans: "
          f"{[(round(a, 1), round(b, 1), i) for a, b, i in spans]}",
          flush=True)
    added: list[Segment] = []
    replace_idx: set[int] = set()
    with tempfile.TemporaryDirectory(prefix="stt-gaps-") as tmp:
        for idx, (gap_start, gap_end, repl) in enumerate(spans):
            if on_progress:
                on_progress(idx, len(spans))
            pad_start = max(0.0, gap_start - 1.0)
            slice_dur = min(duration, gap_end + 1.0) - pad_start
            slice_path = str(Path(tmp) / f"gap-{idx:04d}.wav")
            if not _extract_slice(audio_path, pad_start, slice_dur,
                                  slice_path, boost=True):
                continue
            if repl < 0 and _speech_seconds(slice_path, slice_dur) <= 1.0:
                continue  # 真没人声，空白是对的
            try:
                found = _recognize_chunk_any(
                    slice_path, pad_start, slice_dur, phrases,
                    force_all=True)
            except Exception:  # noqa: BLE001 - 补漏失败不拖垮整单
                continue
            kept = [seg for seg in found
                    if gap_start - 0.5 <= (seg.start + seg.end) / 2
                    <= gap_end + 0.5]
            if repl >= 0:
                old_chars = len(re.sub(r"\s", "", segs[repl].ko))
                new_chars = sum(len(re.sub(r"\s", "", x.ko)) for x in kept)
                if kept and new_chars > old_chars:
                    replace_idx.add(repl)
                    added.extend(kept)
                    print(f"[stt] relisten {gap_start:.1f}-{gap_end:.1f} "
                          f"replaced sparse seg: {old_chars}->{new_chars} "
                          f"chars, {len(kept)} segs", flush=True)
                else:
                    print(f"[stt] relisten {gap_start:.1f}-{gap_end:.1f} "
                          f"no better result ({new_chars} vs {old_chars})",
                          flush=True)
            elif kept:
                added.extend(kept)
                print(f"[stt] relisten gap {gap_start:.1f}-{gap_end:.1f} "
                      f"found {len(kept)} segs", flush=True)
    if not added:
        return segs
    base = [seg for i, seg in enumerate(segs) if i not in replace_idx]
    added = _remap_chunk_speakers(base, added, 0.0, duration)
    return _dedupe_overlap(base + added)


def transcribe_google(audio_path: str, duration: float,
                      glossary: str = "", on_progress=None) -> list[Segment]:
    """Google Cloud Speech-to-Text, chunked for long audio.

    Sync recognize caps at ~1 minute. Audio is sliced into 50s chunks
    stepping 45s, so neighbouring chunks overlap 5s: a sentence sitting
    on a boundary is heard whole by one of them, and the overlap lets
    per-chunk speaker labels be aligned to global ones. Duplicates from
    the overlap are merged, then silent-looking gaps with real speech
    are re-recognized to fill missed lines. Auth: GOOGLE_SPEECH_API_KEY
    env, else the VM service-account token from the metadata server.
    """
    phrases = _glossary_phrases(glossary)
    chunk_sec, step_sec = 50.0, 45.0

    def _report(frac: float, detail: str):
        if on_progress:
            on_progress(min(1.0, max(0.0, frac)), detail)

    def _gap_progress(done: int, total: int):
        _report(0.75 + 0.25 * done / max(total, 1),
                f"补听小声人声 {done}/{total} 段")

    if duration <= chunk_sec:
        _report(0.05, "韩语听写中")
        segs = _recognize_chunk_any(audio_path, 0.0, duration, phrases)
        _report(0.75, "听写完成，检查漏句")
        segs = _fill_gaps(audio_path, duration, segs, phrases,
                          on_progress=_gap_progress)
        _report(1.0, "听写完成")
        return _merge_tiny(sorted(segs, key=lambda s: s.start))
    segs: list[Segment] = []
    total_chunks = max(1, int((duration - chunk_sec + step_sec - 1)
                              // step_sec) + 1) if duration > chunk_sec else 1
    with tempfile.TemporaryDirectory(prefix="stt-chunks-") as tmp:
        offset, idx = 0.0, 0
        while offset < duration:
            _report(0.75 * idx / total_chunks,
                    f"韩语听写 {idx + 1}/{total_chunks} 段")
            chunk_path = str(Path(tmp) / f"chunk-{idx:04d}.wav")
            this_dur = min(chunk_sec, duration - offset)
            if not _extract_slice(audio_path, offset, this_dur, chunk_path):
                raise RuntimeError("ffmpeg chunk failed")
            chunk_segs = _recognize_chunk_any(
                chunk_path, offset, this_dur, phrases)
            if segs and idx > 0:
                chunk_segs = _remap_chunk_speakers(
                    segs, chunk_segs, offset, offset + (chunk_sec - step_sec))
            segs.extend(chunk_segs)
            segs = _dedupe_overlap(segs)
            _report(0.75 * (idx + 1) / total_chunks,
                    f"韩语听写 {idx + 1}/{total_chunks} 段")
            if offset + chunk_sec >= duration:
                break
            offset += step_sec
            idx += 1
    _report(0.75, "听写完成，检查漏句")
    segs = _fill_gaps(audio_path, duration, segs, phrases,
                      on_progress=_gap_progress)
    _report(1.0, "听写完成")
    return _merge_tiny(sorted(segs, key=lambda s: s.start))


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


def transcribe(audio_path: str, duration: float,
               glossary: str = "", on_progress=None) -> list[Segment]:
    provider = config.TRANSCRIBE_PROVIDER
    if provider == "google":
        return transcribe_google(audio_path, duration, glossary,
                                 on_progress=on_progress)
    if provider == "whisper":
        return transcribe_whisper(audio_path, duration)
    return transcribe_mock(audio_path, duration)


# ---------------- On-screen captions source (画面字幕) ----------------

def _extract_caption_frames(src: str, tmp: str) -> list[tuple[float, Path]]:
    """3fps frames with timestamps; every frame kept.

    Captions can appear/disappear inside a second and a caption swap is
    too small an image change for scene detection, so extraction keeps
    everything; _dedupe_caption_frames then drops unchanged frames by
    caption-strip hash before anything is sent to Gemini. Timestamps
    come from the showinfo filter (pts_time per frame).
    """
    pattern = str(Path(tmp) / "f-%05d.jpg")
    vf = "fps=3,scale=768:-2,showinfo"
    out = subprocess.run(
        ["ffmpeg", "-y", "-v", "info", "-i", src, "-vf", vf,
         "-fps_mode", "vfr", "-q:v", "5", pattern],
        capture_output=True, text=True, timeout=900)
    files = sorted(Path(tmp).glob("f-*.jpg"))
    times = [float(m) for m in
             re.findall(r"pts_time:([0-9]+(?:\.[0-9]+)?)", out.stderr)]
    if not files:
        raise RuntimeError(
            f"抽帧失败：{out.stderr[-300:] if out.stderr else 'no frames'}")
    if len(times) < len(files):
        times += [float(i) for i in range(len(times), len(files))]
    return list(zip(times, files))


# Bottom strip where burned-in captions live; hashed locally so frames
# whose caption region did not change never reach Gemini (free quota).
_HASH_W, _HASH_H = 64, 18
_HASH_THRESHOLD = 0.02   # >2% of hash bits flipped vs last kept = change
_HASH_MAX_GAP = 3.0      # heartbeat: keep a frame at least every 3s


def _caption_region_hashes(src: str, full_frame: bool = False) -> list[int]:
    """Perceptual (average) hash of the bottom caption strip, 3fps.

    ffmpeg crops the bottom 35%, shrinks to 64x18 gray and streams raw
    bytes; each frame becomes a 1152-bit hash vs its own mean. No image
    library needed. Returns [] on any failure (caller keeps all frames).
    """
    crop = "" if full_frame else "crop=iw:ih*0.35:0:ih*0.65,"
    vf = f"fps=3,{crop}scale={_HASH_W}:{_HASH_H},format=gray"
    try:
        out = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf,
             "-fps_mode", "vfr", "-f", "rawvideo", "-"],
            capture_output=True, timeout=900)
    except Exception:  # noqa: BLE001 - dedup is best-effort, never fatal
        return []
    size = _HASH_W * _HASH_H
    raw = out.stdout
    hashes = []
    for i in range(0, len(raw) - size + 1, size):
        px = raw[i:i + size]
        mean = sum(px) / size
        h = 0
        for p in px:
            h = (h << 1) | (p > mean)
        hashes.append(h)
    return hashes


def _dedupe_caption_frames(
        frames: list[tuple[float, Path]],
        hashes: list[int]) -> list[tuple[float, Path]]:
    """Keep only frames where the caption strip changed (+heartbeat).

    Compared against the last KEPT frame so slow drift accumulates.
    A caption appearing/disappearing flips the strip hash, so those
    frames are kept and segment timing still follows the screen.
    Fail-open: hash/frame count mismatch keeps every frame.
    """
    if not frames or len(hashes) != len(frames):
        return frames
    bits = _HASH_W * _HASH_H
    kept = [frames[0]]
    last_hash, last_t = hashes[0], frames[0][0]
    for (t, path), h in zip(frames[1:], hashes[1:]):
        changed = bin(h ^ last_hash).count("1") / bits > _HASH_THRESHOLD
        if changed or t - last_t >= _HASH_MAX_GAP:
            kept.append((t, path))
            last_hash, last_t = h, t
    if kept[-1] is not frames[-1]:
        kept.append(frames[-1])  # final state (caption gone at the end)
    return kept


def _vision_batch(frames: list[tuple[float, Path]], glossary: str,
                  model: str, api_key: str) -> list[dict]:
    """One Gemini vision call over a batch of timestamped frames."""
    prompt = (
        "下面是视频画面帧（本地已按字幕区域去重，只剩字幕可能变化的帧），"
        "每帧前标了时间 t=秒。视频本身带韩文字幕，"
        "请逐帧报告：只认画面里的字幕行（底部/顶部字幕条里的韩语台词），忽略招牌、"
        "水印、界面按钮和纯人名标签。每一帧都要报一条，包括没有字幕的帧（ko填空字符串），"
        "短暂出现一帧的字幕也不能漏。字幕原文照抄韩语，"
        "不要翻译、不要改写、不要补没出现的字。")
    if glossary.strip():
        prompt += ("词表（团名/成员名/粉丝名，拼写按词表纠正）："
                   + glossary.strip()[:2000])
    prompt += ('只返回 JSON 数组，不要其他文字，格式：'
               '[{"t": 秒, "ko": "韩文字幕或空字符串"}]，帧数与输入一致。')
    parts: list[dict] = [{"text": prompt}]
    for t, path in frames:
        parts.append({"text": f"t={t:.2f}s"})
        parts.append({"inlineData": {
            "mimeType": "image/jpeg",
            "data": base64.b64encode(path.read_bytes()).decode()}})
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent",
        headers={"x-goog-api-key": api_key},
        json={"contents": [{"parts": parts}],
              "generationConfig": {"temperature": 0.1, "maxOutputTokens": 8192,
                                   "thinkingConfig": {"thinkingLevel": "low"},
                                   "responseMimeType": "application/json"}},
        timeout=180)
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(),
                  flags=re.M).strip()
    rows = json.loads(text)
    out = []
    for row in rows if isinstance(rows, list) else []:
        ko = str(row.get("ko", "")).strip()
        if "t" in row:
            out.append({"t": float(row.get("t") or 0), "ko": ko})
        elif ko:  # tolerate old start/end shape
            out.append({"t": float(row.get("start", 0) or 0), "ko": ko})
    return out


def _vision_batch_checked(frames, glossary, attempts, depth=0):
    """Vision batch with coverage check: Gemini sometimes returns rows
    for only the first part of a batch (captions stopped ~46s).
    Missing frame times are re-asked in halves until covered."""
    last_err=None
    for model,key in attempts:
        try:
            rows=_vision_batch(frames, glossary, model, key); break
        except Exception as e:
            last_err=e
    else:
        raise RuntimeError(f"画面字幕识别失败：{last_err}")
    got={round(float(r["t"]),2) for r in rows}
    missing=[f for f in frames if round(f[0],2) not in got]
    if missing and depth<4:
        # re-ask missing frames in halves
        mid=max(1,len(missing)//2)
        for part in (missing[:mid], missing[mid:]):
            if part:
                rows.extend(_vision_batch_checked(part, glossary, attempts, depth+1))
    elif missing:
        # last resort: mark missing as empty so timing still closes
        rows.extend({"t":t,"ko":""} for t,_ in missing)
    return rows


def _merge_caption_rows(rows: list[dict], duration: float) -> list[Segment]:
    """Caption rows -> segments that follow the screen exactly.

    Rows are sparse after local dedup (only change/heartbeat frames),
    so consecutive rows with the same caption merge however far apart:
    a disappearance in between would itself be a change frame with an
    empty row. A segment ends at the first row where the caption
    changed or disappeared (never earlier), or at the video end.
    One-frame captions are kept.
    """
    by_t: dict[float, str] = {}
    for row in rows:
        t = round(float(row["t"]), 2)
        ko = str(row.get("ko", "")).strip()
        if t not in by_t or (ko and not by_t[t]):
            by_t[t] = ko
    times = sorted(by_t)
    if not times:
        return []
    gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
    interval = min(gaps) if gaps else 1 / 3
    segs: list[Segment] = []
    run_start = None
    run_ko = ""
    prev_t = None
    for t in times:
        ko = by_t[t]
        same = (run_start is not None and ko
                and re.sub(r"\s+", "", ko) == re.sub(r"\s+", "", run_ko))
        if same:
            prev_t = t
            continue
        if run_start is not None:
            segs.append(Segment(round(run_start, 2), round(t, 2), run_ko))
            run_start = None
        if ko:
            run_start, run_ko = t, ko
        prev_t = t
    if run_start is not None:
        # No disappearance row followed, so it stayed up to the end.
        end = duration if duration else (prev_t or run_start) + interval
        segs.append(Segment(round(run_start, 2),
                            round(max(end, run_start + interval), 2), run_ko))
    return [s for s in segs if s.end > s.start and s.ko.strip()]



# ---------------- 本地 OCR（可选，省 Gemini 额度） ----------------
# 评估：PaddleOCR 韩语（korean 模型）CPU 可跑、安装比 EasyOCR 轻
# （EasyOCR 拖 torch，几百 MB 起），故 auto 优先 PaddleOCR。
# 两者都不进 requirements.txt：装了用本地认+已有帧去重，
# 没装/认不出回退 Gemini 视觉，行为与原来一致。
last_onscreen_provider = ""
_ocr_engine = {"name": None, "obj": None}


def onscreen_ocr_available() -> str:
    """Which engine would read on-screen captions, without importing
    heavy OCR libs: paddle | easyocr | gemini | none."""
    want = config.ONSCREEN_OCR_PROVIDER
    def _installed(name):
        try:
            return importlib.util.find_spec(name) is not None
        except Exception:  # noqa: BLE001
            return name in __import__("sys").modules
    if want in ("paddle", "auto") and _installed("paddleocr"):
        return "paddle"
    if want in ("easyocr", "auto") and _installed("easyocr"):
        return "easyocr"
    if want == "gemini" or want == "auto":
        return "gemini" if (config.GEMINI_API_KEY
                            or config.GEMINI_API_KEY_2) else "none"
    return "none"


def _get_ocr_engine(name: str):
    if _ocr_engine["name"] == name and _ocr_engine["obj"] is not None:
        return _ocr_engine["obj"]
    if name == "paddle":
        mod = importlib.import_module("paddleocr")
        try:  # PaddleOCR 2.x
            obj = mod.PaddleOCR(lang="korean", use_angle_cls=False,
                                show_log=False)
        except TypeError:  # 3.x dropped some kwargs
            obj = mod.PaddleOCR(lang="korean")
    else:
        mod = importlib.import_module("easyocr")
        obj = mod.Reader(["ko"], gpu=False, verbose=False)
    _ocr_engine.update(name=name, obj=obj)
    return obj


def _jpeg_size(path: Path):
    """(w,h) from JPEG SOF marker, stdlib only; None if unknown."""
    try:
        data = path.read_bytes()
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h = int.from_bytes(data[i + 5:i + 7], "big")
                w = int.from_bytes(data[i + 7:i + 9], "big")
                return w, h
            i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    except Exception:  # noqa: BLE001
        pass
    return None


def _ocr_lines(name: str, engine, path: Path,
               include_annotations: bool = False):
    """[(center_y_ratio, text, bbox)] Hangul lines above confidence floor.

    bbox is {x,y,w,h} as frame ratios. By default only caption-zone
    lines (bottom/top) are kept; include_annotations keeps every
    Hangul line on screen （综艺标注等） with its position."""
    raw = []
    if name == "paddle":
        result = None
        for call in (lambda: engine.ocr(str(path), cls=False),
                     lambda: engine.predict(str(path)),
                     lambda: engine.ocr(str(path))):
            try:
                result = call()
                break
            except TypeError:
                continue
        page = result[0] if result else None
        if isinstance(page, dict):  # PaddleOCR 3.x dict shape
            texts = page.get("rec_texts") or []
            scores = page.get("rec_scores") or [1.0] * len(texts)
            polys = page.get("rec_polys") or page.get("dt_polys") or []
            for j, text in enumerate(texts):
                poly = polys[j] if j < len(polys) else []
                xs = [float(p[0]) for p in poly] if len(poly) else []
                ys = [float(p[1]) for p in poly] if len(poly) else []
                raw.append((xs, ys, str(text), float(scores[j])))
        else:  # 2.x: [[[x,y],...], (text, conf)]
            for item in page or []:
                box, (text, conf) = item[0], item[1]
                raw.append(([float(p[0]) for p in box],
                            [float(p[1]) for p in box],
                            str(text), float(conf)))
    else:  # easyocr readtext -> [(box, text, conf)]
        for box, text, conf in engine.readtext(str(path)):
            raw.append(([float(p[0]) for p in box],
                        [float(p[1]) for p in box], str(text), float(conf)))
    size = _jpeg_size(path)
    width, height = size if size else (0, 0)
    lines = []
    for xs, ys, text, conf in raw:
        text = text.strip()
        if conf < config.ONSCREEN_OCR_MIN_CONF:
            continue
        if not re.search(r"[\uac00-\ud7a3]", text):
            continue  # Korean only; drop signs/logos without Hangul
        cy = (sum(ys) / len(ys) / height) if ys and height else 0.8
        bbox = None
        if xs and ys and width and height:
            bbox = {"x": round(min(xs) / width, 4),
                    "y": round(min(ys) / height, 4),
                    "w": round((max(xs) - min(xs)) / width, 4),
                    "h": round((max(ys) - min(ys)) / height, 4)}
        lines.append((cy, text, bbox))
    if include_annotations:
        return sorted(lines)
    # Prefer caption zones (bottom strip / top bar) when any line is
    # there; otherwise keep all Hangul lines rather than lose captions.
    zoned = [x for x in lines if x[0] >= 0.55 or x[0] <= 0.18]
    return sorted(zoned or lines)


def _is_caption_zone(cy: float) -> bool:
    return cy >= 0.55 or cy <= 0.18


def _local_ocr_rows(frames, name: str,
                    include_annotations: bool = False) -> list[dict]:
    engine = _get_ocr_engine(name)
    rows = []
    for t, path in frames:
        lines = _ocr_lines(name, engine, path, include_annotations)
        if not include_annotations:
            rows.append({"t": t, "ko": " ".join(x[1] for x in lines)})
            continue
        zoned = [x for x in lines if _is_caption_zone(x[0])]
        # No caption-zone line: treat all as captions (old behaviour),
        # otherwise non-zone Hangul lines are annotations with bbox.
        caption = zoned or lines
        ann = [x for x in lines if x not in caption] if zoned else []
        rows.append({"t": t,
                     "ko": " ".join(x[1] for x in caption),
                     "annotations": [{"ko": x[1], "bbox": x[2]}
                                     for x in ann if x[2]]})
    return rows


def _merge_annotation_rows(rows: list[dict],
                           duration: float) -> list[Segment]:
    """Annotation rows -> kind=annotation segments following the screen.

    Same text near the same bbox across consecutive rows merges; a
    segment ends at the first row where it is gone (never earlier),
    or at the video end. bbox is averaged over sightings."""
    active: list[dict] = []
    done: list[Segment] = []
    times = [float(r["t"]) for r in rows]
    for i, row in enumerate(rows):
        t = float(row["t"])
        seen = []
        for ann in row.get("annotations") or []:
            ko = str(ann.get("ko", "")).strip()
            bbox = ann.get("bbox") or {}
            if not ko or not bbox:
                continue
            hit = None
            for a in active:
                if a in seen:
                    continue
                if (re.sub(r"\s+", "", a["ko"]) == re.sub(r"\s+", "", ko)
                        and abs(a["bbox"]["x"] - bbox["x"]) < 0.08
                        and abs(a["bbox"]["y"] - bbox["y"]) < 0.08):
                    hit = a
                    break
            if hit is None:
                hit = {"start": t, "ko": ko, "bbox": dict(bbox), "_n": 1}
                active.append(hit)
            else:
                n = hit["_n"]
                for k in ("x", "y", "w", "h"):
                    hit["bbox"][k] = round(
                        (hit["bbox"][k] * n + bbox[k]) / (n + 1), 4)
                hit["_n"] = n + 1
            seen.append(hit)
        for a in list(active):
            if a not in seen:
                active.remove(a)
                if t > a["start"]:
                    done.append(Segment(round(a["start"], 2), round(t, 2),
                                        a["ko"], kind="annotation",
                                        bbox=a["bbox"]))
    end_all = duration or (times[-1] + 1 / 3 if times else 0)
    for a in active:
        if end_all > a["start"]:
            done.append(Segment(round(a["start"], 2),
                                round(end_all, 2), a["ko"],
                                kind="annotation", bbox=a["bbox"]))
    return sorted(done, key=lambda s: (s.start, s.bbox["y"]))


def transcribe_onscreen(src: str, duration: float,
                        glossary: str = "",
                        include_annotations: bool = False) -> list[Segment]:
    """Segments from the video's own burned-in Korean captions.

    Extract 3fps frames -> local caption-strip hash dedup (unchanged
    frames never leave the server) -> Gemini vision reads caption
    lines with timestamps -> same Segment shape as listen mode;
    translation afterwards goes through the normal pipeline.
    """
    global last_onscreen_provider
    if config.TRANSCRIBE_PROVIDER == "mock":
        last_onscreen_provider = "mock"
        return transcribe_mock(src, duration)
    with tempfile.TemporaryDirectory(prefix="onscreen-frames-") as tmp:
        frames = _extract_caption_frames(src, tmp)
        frames = _dedupe_caption_frames(
            frames, _caption_region_hashes(src, full_frame=include_annotations))
        cap = 3600  # safety cap after dedup; thin evenly beyond it
        if len(frames) > cap:
            step = len(frames) / cap
            frames = [frames[int(i * step)] for i in range(cap)]
        # 本地 OCR 优先（装了才用）：认字在服务器本地，Gemini 只翻译。
        engine_name = onscreen_ocr_available()
        if engine_name in ("paddle", "easyocr"):
            try:
                ocr_rows = _local_ocr_rows(frames, engine_name,
                                           include_annotations)
                segs = _merge_caption_rows(ocr_rows, duration)
                if include_annotations and segs:
                    segs = sorted(
                        segs + _merge_annotation_rows(ocr_rows, duration),
                        key=lambda s: (s.start, s.kind != "caption"))
            except Exception:  # noqa: BLE001 - fall back to Gemini
                segs = []
            if segs:
                last_onscreen_provider = f"local-ocr-{engine_name}"
                return segs
        keys = [k for k in (config.GEMINI_API_KEY,
                            config.GEMINI_API_KEY_2) if k]
        if not keys:
            raise RuntimeError(
                "画面字幕需要本地 OCR 或 Gemini 密钥，后端还没开通，"
                "请先切回「听写」")
        attempts = [(config.GEMINI_MODEL, keys[0]),
                    (config.GEMINI_FALLBACK_MODEL, keys[0])]
        if len(keys) > 1:
            attempts.append((config.GEMINI_MODEL, keys[1]))
        rows: list[dict] = []
        batch, overlap = 24, 4  # smaller batches: full row coverage
        for i in range(0, len(frames), batch - overlap):
            chunk = frames[i:i + batch]
            if i and len(chunk) <= overlap:
                break
            rows.extend(_vision_batch_checked(chunk, glossary, attempts))
    last_onscreen_provider = "gemini-vision"
    segs = _merge_caption_rows(rows, duration)
    if not segs:
        raise RuntimeError(
            "没认出画面字幕：这个视频可能没有自带韩文字幕，"
            "请切回「听写」再试")
    return segs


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


# ---------------- AI translation (Gemini) ----------------
# User picks 机翻 (MT) or AI翻译 before starting. AI mode translates
# the Korean original directly in context batches; a failed batch
# falls back to machine translation for that batch only.

def ai_providers() -> dict:
    """Which AI translation providers have a key configured (env only)."""
    return {"gemini": bool(config.GEMINI_API_KEY),
            "qwen": bool(config.QWEN_API_KEY)}


def resolve_ai_provider(requested: str = "") -> str:
    """Requested provider if it has a key, else the other one, else ''."""
    avail = ai_providers()
    req = requested if requested in avail else "gemini"
    if avail.get(req):
        return req
    other = "qwen" if req == "gemini" else "gemini"
    return other if avail.get(other) else ""


def refine_enabled(provider: str = "") -> bool:
    if provider:
        return bool(ai_providers().get(provider))
    return any(ai_providers().values())


def _refine_prompt(segs: list[Segment], start: int, end: int,
                   glossary: str = "") -> str:
    """Prompt for segs[start:end], with 2 lines of context on each side
    (context is for understanding only, not to be translated)."""
    lines = [
        "你是专业韩中字幕翻译。把下面编号的韩语字幕逐条精翻成简体中文。",
        "要求：口语自然，像真人字幕组；结合上下文判断说话人——路人/旁人介绍某人用「这是…」，本人自述才用「我是…」；"
        "成员自称或昵称要自然：하오야 译「昊呀」不要生硬全名「章昊」，正式介绍/全名场合才用全名；其他成员同理用昵称感译法。""保留语气、玩笑和粉丝梗，不要直译腔；译文要短，适合字幕一行显示；不要增删原意，不要解释。",
    ]
    if glossary.strip():
        lines.append(
            "词表（团名/成员名/粉丝名都是专有名词，译名必须统一；听写常把名字听错，要结合上下文判断：只有当那个词在句中位置和语义上确实是人名/团名/粉丝名、且直译会让句子不通顺时，才按词表名字纠正译出（例如「안녕 앤클로 하와야」是自我介绍，하와 应纠正为成员章昊、按昵称自然译「昊」，앤클로 译 ANDCLO）；普通词语即使发音相近也不要乱改成名字）："
            + glossary.strip()[:4000])
    multi_speaker = len({s.speaker for s in segs
                         if s.speaker is not None}) > 1
    if multi_speaker:
        lines.append(
            "每条前面的[说话人N]是语音分离出的说话人编号，同一编号是"
            "同一个人；用它判断谁在介绍谁、谁在自述，译文里不要带"
            "这个标记。")
    def _tagged(s):
        if multi_speaker and s.speaker is not None:
            return f"[说话人{s.speaker}] {s.ko}"
        return s.ko
    before = segs[max(0, start - 2):start]
    after = segs[end:end + 2]
    if before:
        lines.append("上文（仅供理解，不要翻译）：")
        lines += [f"  {_tagged(s)}" for s in before]
    lines.append("待译字幕：")
    lines += [f"{i}. {_tagged(segs[i])}" for i in range(start, end)]
    if after:
        lines.append("下文（仅供理解，不要翻译）：")
        lines += [f"  {_tagged(s)}" for s in after]
    lines.append(
        '只返回 JSON 数组，不要任何其他文字，格式：[{"i": 编号, "zh": "译文"}, ...]，'
        "编号与待译字幕一一对应，每条都要有。")
    return "\n".join(lines)


def _parse_refine_json(text: str, valid: set[int]) -> dict[int, str]:
    """Parse Gemini's JSON array reply; tolerate code fences / stray text."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    lo, hi = text.find("["), text.rfind("]")
    if lo < 0 or hi <= lo:
        raise ValueError("no JSON array in refine reply")
    rows = json.loads(text[lo:hi + 1])
    out: dict[int, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            i = int(row.get("i"))
        except (TypeError, ValueError):
            continue
        zh = str(row.get("zh") or "").strip()
        if i in valid and zh:
            out[i] = zh
    if not out:
        raise ValueError("refine reply had no usable rows")
    return out


def _refine_batch_gemini(segs: list[Segment], start: int, end: int,
                         glossary: str, model: str = "", api_key: str = "") -> dict[int, str]:
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model or config.GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": api_key or config.GEMINI_API_KEY},
        json={
            "contents": [{"parts": [{"text": _refine_prompt(
                segs, start, end, glossary)}]}],
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "high"},
            },
        },
        timeout=config.REFINE_TIMEOUT_SEC,
    )
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_refine_json(text, set(range(start, end)))


def _refine_batch_qwen(segs: list[Segment], start: int, end: int,
                       glossary: str) -> dict[int, str]:
    """Same prompt/JSON contract as Gemini, via Qwen OpenAI-compatible API."""
    r = httpx.post(
        f"{config.QWEN_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {config.QWEN_API_KEY}"},
        json={"model": config.QWEN_MODEL,
              "messages": [{"role": "user", "content": _refine_prompt(
                  segs, start, end, glossary)}],
              "temperature": 0.3,
              "enable_thinking": False},
        timeout=config.REFINE_TIMEOUT_SEC,
    )
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    return _parse_refine_json(text, set(range(start, end)))


def _mt_fallback(batch_segs: list[Segment]):
    """Machine-translate one batch as fallback for a failed AI batch."""
    provider = config.TRANSLATE_PROVIDER
    try:
        if provider == "google":
            translate_google(batch_segs)
        elif provider == "qwen":
            translate_qwen(batch_segs)
        elif provider == "gemini":
            translate_google(batch_segs)
        else:
            translate_mock(batch_segs)
    except Exception:  # noqa: BLE001 - leave zh empty rather than fail job
        pass


# ---------------- Repair pass: stray romanization ----------------
# Gemini 3.5 Lite sometimes ignores the glossary and romanizes names
# (하와야 -> "Hawaya", 앤클로 -> "Anclo"). After AI translation, scan
# zh for Latin strings that are not an allowed glossary spelling and
# re-translate just those lines with the stronger fallback model.

_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?::[A-Za-z0-9]+)?"
                          r"(?:[-'][A-Za-z]+)?")
_LATIN_OK = {"OK", "AI", "MV", "OST", "SNS", "ID", "VIP", "MC", "DJ"}


def _allowed_latin(glossary: str) -> set[str]:
    """Allowed Latin spellings from the glossary (AND2BLE, ANDCLO,
    N:DCLO, member English names...), upper-cased for comparison."""
    return {t.upper() for t in _LATIN_TOKEN.findall(glossary or "")} | _LATIN_OK


def _bad_latin(zh: str, ko: str, allowed: set[str]) -> list[str]:
    """Latin tokens in zh that are neither glossary spellings nor
    English actually present in the original line."""
    ko_upper = (ko or "").upper()
    bad = []
    for tok in _LATIN_TOKEN.findall(zh or ""):
        if sum(c.isalpha() for c in tok) < 2:
            continue  # single letter, e.g. B站
        if tok.upper() in allowed or tok.upper() in ko_upper:
            continue
        if tok not in bad:
            bad.append(tok)
    return bad


def _repair_prompt(segs: list[Segment], idxs: list[int],
                   bad: dict[int, list[str]], glossary: str) -> str:
    lines = [
        "你是专业韩中字幕翻译。下面几条字幕上次译错了：把韩语人名/团名/"
        "粉丝名音译成了拉丁字母串，没有按词表纠正。请结合上下文重新翻译，"
        "名字一律用词表里的正确写法（如成员中文名、ANDCLO），不要音译；"
        "只有原文真的说了英文时才保留英文。译文口语自然、短，适合字幕一行。",
    ]
    if glossary.strip():
        lines.append("词表（团名/成员名/粉丝名，译名必须按此）："
                     + glossary.strip()[:4000])
    for i in idxs:
        before = segs[i - 1].ko if i > 0 else ""
        after = segs[i + 1].ko if i + 1 < len(segs) else ""
        if before:
            lines.append(f"上文（仅供理解）：{before}")
        lines.append(f"{i}. 原文：{segs[i].ko}")
        lines.append(f"   上次错译：{segs[i].zh}"
                     f"（其中 {'、'.join(bad[i])} 是音译错的）")
        if after:
            lines.append(f"下文（仅供理解）：{after}")
    lines.append(
        '只返回 JSON 数组，不要任何其他文字，格式：[{"i": 编号, "zh": "译文"}, ...]，'
        "编号与上面一一对应，每条都要有。")
    return "\n".join(lines)


def _repair_batch_gemini(segs, idxs, bad, glossary, model, api_key):
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent",
        headers={"x-goog-api-key": api_key},
        json={
            "contents": [{"parts": [{"text": _repair_prompt(
                segs, idxs, bad, glossary)}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "high"},
            },
        },
        timeout=config.REFINE_TIMEOUT_SEC,
    )
    r.raise_for_status()
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_refine_json(text, set(idxs))


def _repair_latin(segs: list[Segment], glossary: str = "") -> int:
    """Re-translate lines whose zh contains non-glossary Latin strings
    with the fallback model. Returns count newly AI-translated.
    Never raises; lines stay as-is if repair fails or is no cleaner."""
    if not config.GEMINI_API_KEY:
        return 0
    allowed = _allowed_latin(glossary)
    bad = {i: _bad_latin(s.zh, s.ko, allowed)
           for i, s in enumerate(segs)
           if s.zh and not s.zh.startswith("[mock]")}
    bad = {i: b for i, b in bad.items() if b}
    if not bad:
        return 0
    newly = 0
    idxs = sorted(bad)
    for start in range(0, len(idxs), 40):
        chunk = idxs[start:start + 40]
        out = {}
        attempts = [(config.GEMINI_FALLBACK_MODEL, config.GEMINI_API_KEY)]
        if config.GEMINI_API_KEY_2:
            attempts.append((config.GEMINI_FALLBACK_MODEL,
                             config.GEMINI_API_KEY_2))
        for model, key in attempts:
            try:
                out = _repair_batch_gemini(segs, chunk, bad, glossary,
                                           model, key)
                break
            except Exception:  # noqa: BLE001 - quota/model/key retry
                out = {}
        for i, zh in out.items():
            # Only replace when the repair is actually cleaner.
            if len(_bad_latin(zh, segs[i].ko, allowed)) < len(bad[i]):
                if not segs[i].refined:
                    newly += 1
                segs[i].zh = zh
                segs[i].refined = True
    return newly



def ai_translate(segs: list[Segment], glossary: str = "",
                 on_progress=None, provider: str = "gemini") -> int:
    """AI-translate ko -> zh directly (no machine translation first),
    ~40 lines per batch with context. A failed batch falls back to
    machine translation for that batch only. Returns AI-translated count.
    Never raises."""
    total_chars = sum(len(s.ko) for s in segs)
    if not segs or total_chars > config.REFINE_MAX_CHARS:
        _mt_fallback(segs)
        return 0
    provider = resolve_ai_provider(provider)
    if not provider:
        _mt_fallback(segs)
        return 0
    done = 0
    batch = max(1, config.REFINE_BATCH_SIZE)
    for start in range(0, len(segs), batch):
        end = min(start + batch, len(segs))
        out = {}
        # Try chosen provider, then the other AI provider, then MT.
        order = [provider] + [p for p in ("gemini", "qwen") if p != provider]
        for prov in order:
            if not ai_providers().get(prov):
                continue
            try:
                if prov == "qwen":
                    out = _refine_batch_qwen(segs, start, end, glossary)
                else:
                    try:
                        out = _refine_batch_gemini(segs, start, end, glossary)
                    except Exception:  # noqa: BLE001 - quota/model retry
                        try:
                            out = _refine_batch_gemini(
                                segs, start, end, glossary,
                                model=config.GEMINI_FALLBACK_MODEL)
                        except Exception:  # noqa: BLE001
                            if not config.GEMINI_API_KEY_2:
                                raise
                            # Second free key: its own daily quota.
                            out = _refine_batch_gemini(
                                segs, start, end, glossary,
                                api_key=config.GEMINI_API_KEY_2)
                break
            except Exception:  # noqa: BLE001 - timeout/429/bad JSON
                out = {}
        missing = [segs[i] for i in range(start, end) if i not in out]
        if missing:
            _mt_fallback(missing)
        for i, zh in out.items():
            segs[i].zh = zh
            segs[i].refined = True
            done += 1
        if on_progress:
            try:
                on_progress(end, len(segs))
            except Exception:  # noqa: BLE001
                pass
    done += _repair_latin(segs, glossary)
    return done


def refine(segs: list[Segment], glossary: str = "",
           on_progress=None) -> int:
    """Back-compat alias for ai_translate."""
    if not refine_enabled():
        return 0
    return ai_translate(segs, glossary, on_progress,
                        provider=config.REFINE_PROVIDER)
