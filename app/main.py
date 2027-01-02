"""Korean video subtitle translation backend (MVP, function-first).

Flow: upload video -> ffmpeg extract audio -> transcribe (ko) ->
translate (zh) -> bilingual SRT/VTT. UI is a bare placeholder;
the real UI will be built separately against API.md.
"""
import hashlib
import hmac
import json
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from . import adapters, config, onscreen as onscreen_mod
from .subtitles import to_ass, to_srt, to_vtt, validate_custom

app = FastAPI(title="Miaomiao Subtitle API", version="0.2.0")

# Frontend lives on GitHub Pages; local preview files send Origin: null.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://miaomiao1102.github.io", "null"],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

JOBS_FILE = config.DATA_DIR / "jobs.json"
_jobs: dict = {}
_lock = threading.Lock()


def _save_jobs():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_FILE.write_text(json.dumps(_jobs, ensure_ascii=False, indent=2))


def _load_jobs():
    global _jobs
    if JOBS_FILE.exists():
        try:
            _jobs = json.loads(JOBS_FILE.read_text())
        except json.JSONDecodeError:
            _jobs = {}


_load_jobs()


def _check_invite(header_code: str | None, form_code: str | None = None):
    """Invite gate: only enforced when INVITE_CODE is set in env."""
    if not config.INVITE_CODE:
        return
    given = header_code or form_code or ""
    if not hmac.compare_digest(given, config.INVITE_CODE):
        raise HTTPException(403, "invite code required or incorrect")


def _active_job_count() -> int:
    with _lock:
        return sum(1 for j in _jobs.values()
                   if j.get("status") in ("queued", "processing"))


def _cleanup_old_files():
    """Delete upload/output files older than JOB_RETENTION_HOURS."""
    cutoff = time.time() - config.JOB_RETENTION_HOURS * 3600
    for folder in (config.UPLOAD_DIR, config.OUTPUT_DIR):
        if not folder.exists():
            continue
        for f in folder.iterdir():
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
            except OSError:
                pass

_cleanup_old_files()


def _set_job(job_id: str, **fields):
    with _lock:
        _jobs[job_id].update(fields)
        _save_jobs()


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {out.stderr[-300:]}")
    return float(out.stdout.strip())


def _extract_audio(src: Path, dst: Path):
    out = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-vn", "-af",
         "highpass=f=70,afftdn=nf=-35,dynaudnorm=f=200:g=9",
         "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(dst)],
        capture_output=True, text=True, timeout=600,
    )
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg extract failed: {out.stderr[-300:]}")


def _process(job_id: str, src: Path):
    try:
        _set_job(job_id, status="processing", progress=5, stage="probe",
                 progress_detail="读取视频")
        duration = _probe_duration(src)
        if duration > config.MAX_DURATION_SEC:
            raise RuntimeError(
                f"video too long: {duration:.0f}s > limit {config.MAX_DURATION_SEC}s")
        _set_job(job_id, duration_sec=round(duration, 2), progress=10,
                 stage="probe", progress_detail="读取视频")
        glossary = _jobs.get(job_id, {}).get("glossary", "")
        source_mode = _jobs.get(job_id, {}).get("source_mode", "listen")
        if source_mode == "onscreen":
            # 画面字幕: 抽帧认字（本地 OCR 装了用本地，否则 Gemini 视觉），不提取音频。
            _set_job(job_id, progress=20, stage="onscreen_ocr",
                     progress_detail="提取画面认字",
                     transcribe_provider=adapters.onscreen_ocr_available(),
                     source_mode_effective="onscreen")
            segs = adapters.transcribe_onscreen(
                str(src), duration, glossary,
                include_annotations=bool(
                    _jobs.get(job_id, {}).get("include_annotations")))
            _set_job(job_id,
                     transcribe_provider=adapters.last_onscreen_provider)
        else:
            audio = config.OUTPUT_DIR / f"{job_id}.wav"
            _set_job(job_id, progress=15, stage="extract_audio",
                     progress_detail="提取音频")
            _extract_audio(src, audio)
            _set_job(job_id, progress=20, stage="transcribe",
                     progress_detail="韩语听写中",
                     transcribe_provider=config.TRANSCRIBE_PROVIDER,
                     source_mode_effective="listen")

            def _stt_progress(frac, detail):
                # 听写占 20%->70%，按段数/补听段数真实推进，
                # 不再整段卡在固定百分比。
                _set_job(job_id, progress=20 + int(50 * frac),
                         stage="transcribe", progress_detail=detail)

            # Glossary feeds Chirp adaptation too (names/fandom), not
            # only the translation prompt.
            segs = adapters.transcribe(str(audio), duration, glossary,
                                       on_progress=_stt_progress)

        mode = _jobs.get(job_id, {}).get("translate_mode", "mt")
        ai_provider = adapters.resolve_ai_provider(
            _jobs.get(job_id, {}).get("ai_provider", "gemini"))
        if mode == "ai" and ai_provider:
            _set_job(job_id, progress=70, stage="translate",
                     progress_detail="AI翻译中",
                     translate_provider=f"{ai_provider}-ai",
                     ai_provider_effective=ai_provider,
                     refine_model=(config.QWEN_MODEL if ai_provider == "qwen"
                                   else config.GEMINI_MODEL),
                     translate_mode_effective="ai")
            def _ai_progress(done, total):
                _set_job(job_id, progress=70 + int(27 * done / max(total, 1)),
                         progress_detail=f"AI翻译 {done}/{total} 句",
                         segments=[asdict(s) for s in segs])
            try:
                n = adapters.ai_translate(segs, glossary,
                                          on_progress=_ai_progress,
                                          provider=ai_provider)
            except Exception:  # noqa: BLE001 - AI must not fail the job
                n = 0
                adapters._mt_fallback([s for s in segs if not s.zh])
            _set_job(job_id, refined_count=n)
        else:
            # mt mode, or ai requested but no key: machine translation.
            _set_job(job_id, progress=70, stage="translate",
                     progress_detail="机翻中",
                     translate_provider=config.TRANSLATE_PROVIDER,
                     translate_mode_effective="mt")
            segs = adapters.translate(segs)

        seg_dicts = [asdict(s) for s in segs]
        (config.OUTPUT_DIR / f"{job_id}.json").write_text(
            json.dumps(seg_dicts, ensure_ascii=False, indent=2))
        _set_job(job_id, status="done", progress=100, stage="done",
                 progress_detail="出字完成",
                 segments=seg_dicts, finished_at=time.time())
        threading.Thread(target=_run_onscreen, args=(job_id,),
                         daemon=True).start()
    except Exception as e:  # noqa: BLE001 - surface failure in job status
        _set_job(job_id, status="failed", stage="failed", error=str(e),
                 finished_at=time.time())


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "transcribe_provider": config.TRANSCRIBE_PROVIDER,
        "translate_provider": config.TRANSLATE_PROVIDER,
        "refine_provider": adapters.resolve_ai_provider(
            config.REFINE_PROVIDER) or "off",
        "ai_translate_available": adapters.refine_enabled(),
        "ai_providers": adapters.ai_providers(),
        "source_modes": ["listen", "onscreen"],
        "onscreen_available": adapters.onscreen_ocr_available() != "none",
        "onscreen_ocr": adapters.onscreen_ocr_available(),
        "mock_mode": config.TRANSCRIBE_PROVIDER == "mock"
        or config.TRANSLATE_PROVIDER == "mock",
        "max_upload_mb": config.MAX_UPLOAD_MB,
        "max_duration_sec": config.MAX_DURATION_SEC,
        "source_language": config.SOURCE_LANGUAGE,
        "speech_model": config.SPEECH_V2_MODEL,
        "diarization": config.DIARIZATION,
        "invite_required": bool(config.INVITE_CODE),
        "max_concurrent_jobs": config.MAX_CONCURRENT_JOBS,
        "active_jobs": _active_job_count(),
    }


@app.post("/api/jobs", status_code=202)
async def create_job(file: UploadFile = File(...),
                     glossary: str | None = Form(None),
                     translate_mode: str | None = Form(None),
                     ai_provider: str | None = Form(None),
                     source_mode: str | None = Form(None),
                     include_annotations: str | None = Form(None),
                     invite_code: str | None = Form(None),
                     x_invite_code: str | None = Header(None)):
    _check_invite(x_invite_code, invite_code)
    _cleanup_old_files()
    if _active_job_count() >= config.MAX_CONCURRENT_JOBS:
        raise HTTPException(429, "too many jobs processing, try again later")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"unsupported file type: {ext or '(none)'}")
    job_id = uuid.uuid4().hex[:12]
    src = config.UPLOAD_DIR / f"{job_id}{ext}"
    size = 0
    with open(src, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > config.MAX_UPLOAD_MB * 1024 * 1024:
                f.close()
                src.unlink(missing_ok=True)
                raise HTTPException(413, f"file too large > {config.MAX_UPLOAD_MB}MB")
            f.write(chunk)
    if _active_job_count() >= config.MAX_CONCURRENT_JOBS:
        src.unlink(missing_ok=True)
        raise HTTPException(429, "too many jobs processing, try again later")
    with _lock:
        _jobs[job_id] = {
            "id": job_id, "filename": file.filename, "size_bytes": size,
            "status": "queued", "progress": 0, "stage": "queued", "src_path": str(src),
            "created_at": time.time(),
            "glossary": (glossary or "")[:4000],
            "translate_mode": "ai" if translate_mode == "ai" else "mt",
            "ai_provider": ai_provider if ai_provider in ("gemini", "qwen") else "gemini",
            "source_mode": source_mode if source_mode in ("listen", "onscreen") else "listen",
            "include_annotations": str(include_annotations).lower()
                in ("1", "true", "on", "yes"),
        }
        _save_jobs()
    threading.Thread(target=_process, args=(job_id, src), daemon=True).start()
    return {"id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job


@app.get("/api/jobs/{job_id}/subtitles")
def get_subtitles(job_id: str,
                  format: str = Query("srt", pattern="^(srt|vtt|json)$"),
                  lang: str = Query("bilingual", pattern="^(bilingual|zh|ko)$"),
                  download: bool = False):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job["status"] != "done":
        raise HTTPException(409, f"job not done: {job['status']}")
    segs = [adapters.Segment(**s) for s in job["segments"]]
    if format == "json":
        return JSONResponse(job["segments"])
    text = to_srt(segs, lang) if format == "srt" else to_vtt(segs, lang)
    headers = {}
    if download:
        headers["Content-Disposition"] = \
            f'attachment; filename="{job_id}.{lang}.{format}"'
    return PlainTextResponse(text, headers=headers,
                             media_type="text/plain; charset=utf-8")



def _run_onscreen(job_id: str):
    try:
        job = _jobs[job_id]
        _set_job(job_id, onscreen_status="processing")
        src = Path(job.get("src_path") or "")
        if not src.exists():
            hits = sorted(config.UPLOAD_DIR.glob(f"{job_id}.*"))
            src = hits[0] if hits else src
        items, prov = onscreen_mod.detect(
            src, job.get("duration_sec") or 0)
        _set_job(job_id, onscreen=items, onscreen_status="done",
                 onscreen_provider=prov)
    except Exception as e:  # noqa: BLE001
        _set_job(job_id, onscreen=[], onscreen_status="failed",
                 onscreen_error=str(e))


@app.get("/api/jobs/{job_id}/onscreen")
def get_onscreen(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if "onscreen" not in job and job.get("onscreen_status") != "processing":
        threading.Thread(target=_run_onscreen, args=(job_id,),
                         daemon=True).start()
        return {"id": job_id, "status": "processing", "onscreen": []}
    return {"id": job_id,
            "status": job.get("onscreen_status", "done"),
            "provider": job.get("onscreen_provider"),
            "error": job.get("onscreen_error"),
            "onscreen": job.get("onscreen", [])}


class ExportRequest(BaseModel):
    lang: str = "bilingual"          # bilingual | zh | ko
    font_size: str | int | float = 100  # percent 30-200, or small|medium|large
    position: str = "bottom"         # bottom | top
    aspect: str = "original"         # original | vertical | horizontal
    style: str = "thin_outline"    # thin_outline|soft_shadow|black_bar|pink_white|yellow_black|plain_white (+legacy)
    font: str = "sans"               # sans (Noto Sans CJK) | serif (Noto Serif CJK)
    weight: str = "bold"             # normal | bold | extrabold (legacy)
    font_weight: float | None = None  # 100-900 continuous
    segments: list | None = None     # optional hand-edited segments from UI
    include_onscreen: bool = False   # burn zh labels under on-screen captions
    onscreen: list | None = None     # optional hand-edited onscreen items
    # Free-form style; when given it overrides the preset field by field.
    # The same fields may also be sent flat at top level (custom wins).
    custom: dict | None = None
    box: str | None = None               # none | box
    box_color: str | None = None         # #RRGGBB
    box_opacity: float | None = None     # 0-100
    box_radius: float | None = None      # 0-40 (ASS: padding approx.)
    font_color: str | None = None        # #RRGGBB
    outline: str | None = None           # on | off
    outline_color: str | None = None     # #RRGGBB
    outline_width: float | None = None   # 0-6
    shadow: str | None = None            # on | off
    shadow_strength: float | None = None  # 0-10
    line_spacing: float | None = None     # 0.8-2.0
    # Export-mode live preview (WYSIWYG): subtitle centre percent of
    # frame + font size as fraction of frame height.
    pos_x: float | None = None           # 0-100
    pos_y: float | None = None           # 0-100
    font_ratio: float | None = None      # e.g. 0.052 at 100%


def _probe_video(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60)
    if out.returncode != 0 or "," not in out.stdout:
        raise RuntimeError("no video stream (audio-only file cannot export video)")
    w, h = out.stdout.strip().split(",")[:2]
    return int(w), int(h)


def _export_dims(src_w: int, src_h: int,
                 aspect: str) -> tuple[int, int, str]:
    """导出与效果预览共用同一套输出分辨率/缩放，位置、字号、描边
    粗细都按同一分辨率算，预览所见即导出所得。"""
    if aspect == "vertical":
        return 720, 1280, \
            "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280"
    if aspect == "horizontal":
        return 1280, 720, \
            "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720"
    out_w, out_h = src_w - src_w % 2, src_h - src_h % 2
    return out_w, out_h, f"scale={out_w}:{out_h}"


def _set_export(job_id: str, **fields):
    with _lock:
        _jobs[job_id].setdefault("export", {}).update(fields)
        _save_jobs()


def _run_export(job_id: str, req: ExportRequest):
    try:
        job = _jobs[job_id]
        src = Path(job.get("src_path") or "")
        if not src.exists():  # older jobs: find retained upload by id
            hits = sorted(config.UPLOAD_DIR.glob(f"{job_id}.*"))
            if not hits:
                raise RuntimeError("original video file no longer available")
            src = hits[0]
        seg_src = req.segments or job.get("segments") or []
        segs = [adapters.Segment(start=float(s["start"]), end=float(s["end"]),
                                 ko=s.get("ko", ""), zh=s.get("zh", ""),
                                 kind=s.get("kind") or "caption",
                                 bbox=s.get("bbox"),
                                 speaker=s.get("speaker"))
                for s in seg_src]
        if not segs:
            raise RuntimeError("no subtitle segments to burn")
        src_w, src_h = _probe_video(src)
        duration = job.get("duration_sec") or _probe_duration(src)
        out_w, out_h, vf = _export_dims(src_w, src_h, req.aspect)
        ass_path = config.OUTPUT_DIR / f"{job_id}.export.ass"
        ass_path.write_text(to_ass(segs, req.lang, req.font_size,
                                   req.position, out_w, out_h, req.style,
                                   req.font, req.weight,
                                   onscreen=(req.onscreen if req.onscreen is not None
                                    else job.get("onscreen"))
                                   if req.include_onscreen else None,
                                   custom=req.custom,
                                   pos_x=req.pos_x, pos_y=req.pos_y,
                                   font_ratio=req.font_ratio, font_weight=req.font_weight),
                            encoding="utf-8")
        ass_esc = str(ass_path).replace("\\", "/").replace(":", "\\:")
        vf += f",ass='{ass_esc}'"
        out_path = config.OUTPUT_DIR / f"{job_id}.subtitled.mp4"
        _set_export(job_id, status="processing", progress=1)
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-i", str(src), "-vf", vf,
             "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
             "-movflags", "+faststart", "-progress", "pipe:1",
             "-nostats", str(out_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        last = 1
        for line in proc.stdout:
            if line.startswith("out_time_ms=") and duration > 0:
                try:
                    pct = int(int(line.split("=")[1]) / 1e6 / duration * 100)
                except ValueError:
                    continue
                pct = max(last, min(99, pct))
                if pct != last:
                    last = pct
                    _set_export(job_id, progress=pct)
        stderr = proc.stderr.read()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg burn-in failed: {stderr[-400:]}")
        _set_export(job_id, status="done", progress=100,
                    file=out_path.name, width=out_w, height=out_h,
                    finished_at=time.time())
    except Exception as e:  # noqa: BLE001
        _set_export(job_id, status="failed", error=str(e),
                    finished_at=time.time())


def _validate_export(req: ExportRequest):
    for field, allowed in (("lang", {"bilingual", "zh", "ko"}),
                           ("position", {"bottom", "top"}),
                           ("aspect", {"original", "vertical", "horizontal"}),
                           ("style", {"white_box", "black_box", "pink_box",
                                      "cyan_glass", "outline", "yellow_text",
                                      "thin_outline", "soft_shadow", "black_bar",
                                      "pink_white", "yellow_black",
                                      "plain_white"}),
                           ("font", {"sans", "serif"}),
                           ("weight", {"normal", "bold", "extrabold"})):
        if getattr(req, field) not in allowed:
            raise HTTPException(400, f"invalid {field}: {getattr(req, field)}")
    for field, lo, hi in (("pos_x", 0, 100), ("pos_y", 0, 100),
                          ("font_ratio", 0.01, 0.12)):
        v = getattr(req, field)
        if v is not None and not lo <= v <= hi:
            raise HTTPException(400, f"invalid {field}: {v} ({lo}-{hi})")
    if req.font_weight is not None and not 100 <= req.font_weight <= 900:
        raise HTTPException(400, f"invalid font_weight: {req.font_weight} (100-900)")
    fs = req.font_size
    if isinstance(fs, (int, float)):
        if not 30 <= fs <= 200:
            raise HTTPException(400, f"invalid font_size percent: {fs} (30-200)")
    elif fs not in {"small", "medium", "large"} and not str(fs).isdigit():
        raise HTTPException(400, f"invalid font_size: {fs}")
    flat = {k: getattr(req, k) for k in
            ("box", "box_color", "box_opacity", "box_radius", "font_color",
             "outline", "outline_color", "outline_width", "shadow",
             "shadow_strength", "line_spacing", "font_weight")
            if getattr(req, k) is not None}
    if flat or req.custom:
        try:
            req.custom = validate_custom({**flat, **(req.custom or {})})
        except ValueError as e:
            raise HTTPException(400, str(e))


@app.post("/api/jobs/{job_id}/export-video", status_code=202)
def export_video(job_id: str, req: ExportRequest,
                 x_invite_code: str | None = Header(None)):
    _check_invite(x_invite_code)
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job["status"] != "done":
        raise HTTPException(409, f"job not done: {job['status']}")
    _validate_export(req)
    if (job.get("export") or {}).get("status") == "processing":
        raise HTTPException(409, "export already in progress")
    _set_export(job_id, status="queued", progress=0, error=None,
                lang=req.lang, font_size=req.font_size,
                position=req.position, aspect=req.aspect, style=req.style,
                pos_x=req.pos_x, pos_y=req.pos_y,
                font_ratio=req.font_ratio,
                font=req.font, weight=req.weight, custom=req.custom,
                started_at=time.time())
    threading.Thread(target=_run_export, args=(job_id, req),
                     daemon=True).start()
    return {"id": job_id, "export_status": "queued"}


class PreviewFrameRequest(ExportRequest):
    time_sec: float = 0.0


_preview_sem = threading.Semaphore(2)


@app.post("/api/jobs/{job_id}/preview-frame")
def preview_frame(job_id: str, req: PreviewFrameRequest,
                  x_invite_code: str | None = Header(None)):
    """True WYSIWYG preview: burn one frame with the exact export ASS
    pipeline and return it as PNG. Invite-gated like export."""
    _check_invite(x_invite_code)
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job["status"] != "done":
        raise HTTPException(409, f"job not done: {job['status']}")
    _validate_export(req)
    src = Path(job.get("src_path") or "")
    if not src.exists():
        hits = sorted(config.UPLOAD_DIR.glob(f"{job_id}.*"))
        if not hits:
            raise HTTPException(410, "original video file no longer available")
        src = hits[0]
    seg_src = req.segments or job.get("segments") or []
    if not seg_src:
        raise HTTPException(409, "no subtitle segments to burn")
    duration = job.get("duration_sec") or _probe_duration(src)
    t = min(max(0.0, float(req.time_sec)), max(0.0, duration - 0.05))
    # Segment at t, else nearest, so the preview always shows a caption.
    def _dist(sg):
        return 0.0 if sg["start"] <= t < sg["end"] else min(
            abs(t - sg["start"]), abs(t - sg["end"]))
    captions = [s for s in seg_src if s.get("kind") != "annotation"] or seg_src
    chosen = min(captions, key=_dist)
    ann_at_t = [s for s in seg_src if s.get("kind") == "annotation"
                and float(s.get("start", 0)) - 0.5 <= t
                <= float(s.get("end", 0)) + 0.5]
    cache_key = hashlib.sha256(json.dumps(
        {"v": 2, "job": job_id, "t": round(t, 2), "seg": chosen, "ann": ann_at_t,
         "req": req.model_dump(exclude={"segments", "onscreen"})},
        sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.OUTPUT_DIR / f"preview-{cache_key}.png"
    if out_path.exists():
        return FileResponse(out_path, media_type="image/png",
                            headers={"X-Preview-Cache": "hit"})
    if not _preview_sem.acquire(timeout=10):
        raise HTTPException(429, "preview busy, retry")
    try:
        if out_path.exists():
            return FileResponse(out_path, media_type="image/png",
                                headers={"X-Preview-Cache": "hit"})
        src_w, src_h = _probe_video(src)
        # 与导出同一分辨率算位置/字号/描边粗细，不再把预览压到
        # 1280 宽（取整会让粗细比例和导出对不上）。
        out_w, out_h, vf = _export_dims(src_w, src_h, req.aspect)
        # Input-seek resets timestamps: shift the chosen segment (and any
        # onscreen labels overlapping t) so they are visible at 0.
        seg = adapters.Segment(start=-1.0, end=2.0,
                               ko=chosen.get("ko", ""), zh=chosen.get("zh", ""))
        ann_segs = [adapters.Segment(
            start=float(a.get("start", 0)) - t,
            end=float(a.get("end", 0)) - t, ko=a.get("ko", ""),
            zh=a.get("zh", ""), kind="annotation", bbox=a.get("bbox"))
            for a in ann_at_t]
        onscreen = None
        if req.include_onscreen:
            items = req.onscreen if req.onscreen is not None else job.get("onscreen")
            if items:
                onscreen = [dict(it, start=float(it.get("start", 0)) - t,
                                 end=float(it.get("end", 0)) - t)
                            for it in items
                            if float(it.get("start", 0)) - 0.5 <= t
                            <= float(it.get("end", 0)) + 0.5] or None
        ass_path = config.OUTPUT_DIR / f"preview-{cache_key}.ass"
        ass_path.write_text(to_ass([seg] + ann_segs, req.lang, req.font_size,
                                   req.position, out_w, out_h, req.style,
                                   req.font, req.weight, onscreen=onscreen,
                                   custom=req.custom,
                                   pos_x=req.pos_x, pos_y=req.pos_y,
                                   font_ratio=req.font_ratio,
                                   font_weight=req.font_weight),
                            encoding="utf-8")
        ass_esc = str(ass_path).replace("\\", "/").replace(":", "\\:")
        vf += f",ass='{ass_esc}'"
        tmp_path = config.OUTPUT_DIR / f"preview-{cache_key}.tmp.png"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", str(src),
             "-vf", vf, "-frames:v", "1", str(tmp_path)],
            capture_output=True, text=True, timeout=60)
        ass_path.unlink(missing_ok=True)
        if proc.returncode != 0 or not tmp_path.exists():
            raise HTTPException(500, f"preview burn failed: {proc.stderr[-300:]}")
        tmp_path.replace(out_path)
        return FileResponse(out_path, media_type="image/png",
                            headers={"X-Preview-Cache": "miss"})
    finally:
        _preview_sem.release()


@app.get("/api/jobs/{job_id}/export-video/status")
def export_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    exp = job.get("export")
    if not exp:
        raise HTTPException(404, "no export started for this job")
    return {"id": job_id, **exp}


@app.get("/api/jobs/{job_id}/export-video/download")
def export_download(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    exp = job.get("export") or {}
    if exp.get("status") != "done":
        raise HTTPException(409, f"export not done: {exp.get('status')}")
    path = config.OUTPUT_DIR / exp["file"]
    if not path.exists():
        raise HTTPException(410, "exported file no longer available")
    return FileResponse(path, media_type="video/mp4",
                        filename=f"{job_id}.subtitled.mp4")


@app.get("/", response_class=HTMLResponse)
def index():
    # Bare functional placeholder only. Real UI is built separately (see API.md).
    return """<!doctype html><meta charset=utf-8>
<title>韩语字幕翻译（功能占位页）</title>
<h1>韩语视频字幕翻译</h1>
<p>功能占位页，正式 UI 后续单独做。接口说明见 API.md。</p>
<input type=file id=f accept="video/*,audio/*">
<button onclick=up()>上传并生成字幕</button>
<pre id=out></pre>
<script>
async function up(){
  const fd=new FormData(); fd.append('file',document.getElementById('f').files[0]);
  const r=await fetch('/api/jobs',{method:'POST',body:fd});
  const j=await r.json(); const out=document.getElementById('out');
  out.textContent='任务 '+j.id+' 处理中…';
  const timer=setInterval(async()=>{
    const s=await (await fetch('/api/jobs/'+j.id)).json();
    out.textContent=JSON.stringify(s,null,2);
    if(s.status==='done'||s.status==='failed'){
      clearInterval(timer);
      if(s.status==='done') out.textContent+='\\n下载: /api/jobs/'+j.id+'/subtitles?format=srt&download=true';
    }
  },1000);
}
</script>"""
