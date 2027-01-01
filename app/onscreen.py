"""On-screen Korean caption OCR (画面韩文标注翻译).

Pipeline: extract 1fps frames -> OCR (tesseract kor if installed, else
mock) -> merge same caption across consecutive frames -> translate ko->zh
via existing translation adapter.

IMPORTANT honesty note: this machine has NO tesseract installed, so the
default provider falls back to mock sample captions. Real OCR requires
deploying with `tesseract-ocr` + `tesseract-ocr-kor`, or wiring a cloud
OCR provider here (OCR_PROVIDER env: auto|tesseract|mock).
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import adapters, config

_HANGUL = re.compile(r"[가-힣]")


def ocr_available() -> bool:
    if not shutil.which("tesseract"):
        return False
    out = subprocess.run(["tesseract", "--list-langs"],
                         capture_output=True, text=True, timeout=30)
    return "kor" in out.stdout.split()


def provider() -> str:
    p = config.OCR_PROVIDER
    if p in ("tesseract", "mock"):
        return p
    return "tesseract" if ocr_available() else "mock"


def _mock_ocr(duration: float) -> list[dict]:
    """MOCK: two sample on-screen captions. NOT real OCR."""
    d = max(duration, 6.0)
    return [
        {"start": 0.0, "end": round(d * 0.4, 1), "x": 0.06, "y": 0.08,
         "w": 0.34, "h": 0.07, "ko": "[mock] 오늘의 미션",
         "zh": "[mock] 今天的任务"},
        {"start": round(d * 0.45, 1), "end": round(d * 0.85, 1),
         "x": 0.58, "y": 0.78, "w": 0.36, "h": 0.07,
         "ko": "[mock] 자막: 하오의 하루", "zh": "[mock] 字幕：昊的一天"},
    ]


def _tesseract_frame(img: Path, fw: int, fh: int) -> list[dict]:
    out = subprocess.run(
        ["tesseract", str(img), "stdout", "-l", "kor", "--psm", "11", "tsv"],
        capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        return []
    lines: dict[tuple, dict] = {}
    rows = out.stdout.splitlines()
    if not rows:
        return []
    header = rows[0].split("\t")
    idx = {name: i for i, name in enumerate(header)}
    for row in rows[1:]:
        c = row.split("\t")
        if len(c) < len(header):
            continue
        try:
            conf = float(c[idx["conf"]])
            left, top = int(c[idx["left"]]), int(c[idx["top"]])
            w, h = int(c[idx["width"]]), int(c[idx["height"]])
        except (ValueError, KeyError):
            continue
        text = c[idx["text"]].strip()
        if conf < 40 or not text or not _HANGUL.search(text):
            continue
        key = (c[idx["block_num"]], c[idx["par_num"]], c[idx["line_num"]])
        cur = lines.setdefault(key, {"words": [], "x0": left, "y0": top,
                                     "x1": left + w, "y1": top + h})
        cur["words"].append(text)
        cur["x0"], cur["y0"] = min(cur["x0"], left), min(cur["y0"], top)
        cur["x1"], cur["y1"] = max(cur["x1"], left + w), max(cur["y1"], top + h)
    items = []
    for cur in lines.values():
        ko = " ".join(cur["words"]).strip()
        if len(_HANGUL.findall(ko)) < 2:
            continue
        items.append({
            "x": round(cur["x0"] / fw, 4), "y": round(cur["y0"] / fh, 4),
            "w": round((cur["x1"] - cur["x0"]) / fw, 4),
            "h": round((cur["y1"] - cur["y0"]) / fh, 4), "ko": ko, "zh": ""})
    return items


def _tesseract_ocr(src: Path, duration: float) -> list[dict]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, timeout=60)
    if "," not in probe.stdout:
        return []
    fw, fh = (int(v) for v in probe.stdout.strip().split(",")[:2])
    scale_w = min(fw, 1280)
    scale_h = round(fh * scale_w / fw)
    found = []
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src),
             "-vf", f"fps=1,scale={scale_w}:{scale_h}",
             str(Path(td) / "f%05d.png")],
            capture_output=True, timeout=900)
        for i, img in enumerate(sorted(Path(td).glob("f*.png"))):
            for item in _tesseract_frame(img, scale_w, scale_h):
                found.append({"start": float(i), "end": float(i + 1), **item})
    return found


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("[mock]", ""))


def merge(items: list[dict]) -> list[dict]:
    """Merge same caption seen in consecutive frames (same text, nearby
    position, gap <= 2s) into one time range."""
    merged: list[dict] = []
    for it in sorted(items, key=lambda d: (d["start"], d["y"], d["x"])):
        hit = None
        for m in merged:
            if (_norm(m["ko"]) == _norm(it["ko"])
                    and it["start"] - m["end"] <= 2.0
                    and abs(m["x"] - it["x"]) < 0.08
                    and abs(m["y"] - it["y"]) < 0.08):
                hit = m
                break
        if hit:
            n = hit.pop("_n", 1)
            for k in ("x", "y", "w", "h"):
                hit[k] = round((hit[k] * n + it[k]) / (n + 1), 4)
            hit["_n"] = n + 1
            hit["end"] = max(hit["end"], it["end"])
        else:
            merged.append({**it, "_n": 1})
    for m in merged:
        m.pop("_n", None)
    return sorted(merged, key=lambda d: d["start"])


def detect(src: Path, duration: float) -> tuple[list[dict], str]:
    """Returns (onscreen items with zh filled, provider used)."""
    prov = provider()
    if prov == "tesseract":
        items = merge(_tesseract_ocr(src, duration))
    else:
        items = _mock_ocr(duration)
    need = [it for it in items if not it.get("zh")]
    if need:
        segs = [adapters.Segment(it["start"], it["end"], it["ko"])
                for it in need]
        for it, seg in zip(need, adapters.translate(segs)):
            it["zh"] = seg.zh
    return items, prov
