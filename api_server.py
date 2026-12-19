"""
FastAPI Backend for Jaguar Land Rover Vision AOI Web Application.

Production Live-Inspection Endpoints (Zero Dataset Exposure):
  - GET  /api/health   : Server, OpenCV engine, and Neural Voice Pack readiness check
  - GET  /api/voices   : List curated Neural Female Voice Pack profiles
  - POST /api/tts      : Synthesize natural female voice audio (cached Edge Neural TTS MP3)
  - POST /api/inspect  : Inspect uploaded or live camera-captured part image
"""

from __future__ import annotations

import asyncio
import base64
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from inspector import InspectionResult, JaguarInspector

try:
    import edge_tts

    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False


FEMALE_VOICE_PACKS: List[Dict[str, str]] = [
    {
        "id": "en-US-AriaNeural",
        "label": "Aria HD — Natural Female (US)",
        "accent": "US English",
    },
    {
        "id": "en-GB-SoniaNeural",
        "label": "Sonia HD — Executive Female (UK)",
        "accent": "British English",
    },
    {
        "id": "en-IN-NeerjaNeural",
        "label": "Neerja HD — Clear Female (India)",
        "accent": "Indian English",
    },
    {
        "id": "en-US-JennyNeural",
        "label": "Jenny HD — Warm Assistant (US)",
        "accent": "US English",
    },
    {
        "id": "en-AU-NatashaNeural",
        "label": "Natasha HD — Studio Female (AU)",
        "accent": "Australian English",
    },
]
ALLOWED_VOICE_IDS = {v["id"] for v in FEMALE_VOICE_PACKS}
DEFAULT_FEMALE_VOICE = "en-US-AriaNeural"

# In-memory MP3 cache for instant (<1 ms) repeat playback
_TTS_CACHE: Dict[Tuple[str, str], bytes] = {}
_MAX_TTS_CACHE = 128

STANDARD_ANNOUNCEMENTS = {
    "ok": "Inspection passed. The hole bore is clean, and the green O K approval sticker is present.",
    "sticker_missing": "Inspection rejected. The hole bore is okay, but the green O K sticker is missing.",
    "hole_missing": "Inspection rejected. Primary inspection hole was not detected or is blocked.",
    "hole_burr": "Inspection rejected. Hole is undersize with an inner burr defect detected.",
    "welcome": "Jaguar Land Rover vision inspection assistant ready.",
}


async def synthesize_female_tts(text: str, voice_id: str) -> bytes:
    """Generate MP3 audio bytes using Microsoft Neural Female Voice with in-memory caching."""
    if not HAS_EDGE_TTS:
        raise RuntimeError("edge_tts is not installed")
    clean_text = text.strip()[:360]
    if not clean_text:
        raise ValueError("Empty speech text")
    voice = voice_id if voice_id in ALLOWED_VOICE_IDS else DEFAULT_FEMALE_VOICE
    cache_key = (voice, clean_text)
    if cache_key in _TTS_CACHE:
        return _TTS_CACHE[cache_key]

    comm = edge_tts.Communicate(clean_text, voice, rate="+0%", pitch="+2Hz")
    buf = bytearray()
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            buf.extend(chunk["data"])

    if not buf:
        raise RuntimeError("No audio bytes returned by neural TTS stream")

    audio_bytes = bytes(buf)
    if len(_TTS_CACHE) >= _MAX_TTS_CACHE:
        _TTS_CACHE.pop(next(iter(_TTS_CACHE)))
    _TTS_CACHE[cache_key] = audio_bytes
    return audio_bytes


async def _prewarm_default_voice() -> None:
    """Pre-cache standard verdict phrases in background so first inspection plays with zero delay."""
    if not HAS_EDGE_TTS:
        return
    for phrase in STANDARD_ANNOUNCEMENTS.values():
        try:
            await synthesize_female_tts(phrase, DEFAULT_FEMALE_VOICE)
        except Exception:
            break


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(_prewarm_default_voice())
    yield
    if not task.done():
        task.cancel()


app = FastAPI(
    title="Jaguar Land Rover Vision AOI API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

inspector = JaguarInspector()


def build_voice_announcement(res: InspectionResult) -> str:
    if res.status == "OK":
        return STANDARD_ANNOUNCEMENTS["ok"]
    if res.predicted_class == "okstickermissing":
        return STANDARD_ANNOUNCEMENTS["sticker_missing"]
    if not res.hole.detected:
        return STANDARD_ANNOUNCEMENTS["hole_missing"]
    return STANDARD_ANNOUNCEMENTS["hole_burr"]


def encode_jpeg_data_url(
    bgr_img: np.ndarray, max_width: int = 1600, quality: int = 90
) -> str:
    """Resize if needed and encode BGR numpy array to base64 JPEG data URL."""
    h, w = bgr_img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        bgr_img = cv2.resize(
            bgr_img,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", bgr_img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode image to JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_bore_zoom_data_url(overlay: np.ndarray, hole_bbox: tuple) -> str:
    """Extract a clean 380x380 zoomed view around the detected hole from the normalized overlay image."""
    h, w = overlay.shape[:2]
    hx, hy, hbw, hbh = hole_bbox
    if hbw <= 0 or hbh <= 0:
        cx, cy = w // 2, h // 2
        pad = min(w, h) // 4
    else:
        cx, cy = hx + hbw // 2, hy + hbh // 2
        pad = max(120, int(round(max(hbw, hbh) * 0.82)))
    x0, y0 = max(0, cx - pad), max(0, cy - pad)
    x1, y1 = min(w, cx + pad), min(h, cy + pad)
    crop = overlay[y0:y1, x0:x1]
    if crop.size == 0:
        crop = overlay
    zoomed = cv2.resize(crop, (380, 380), interpolation=cv2.INTER_CUBIC)
    return encode_jpeg_data_url(zoomed, max_width=380, quality=92)


def build_inspection_payload(img: np.ndarray, filename: str) -> dict:
    res, overlay = inspector.inspect_image(img, filename=filename, return_overlay=True)
    res_dict = asdict(res)
    res_dict["voice_announcement"] = build_voice_announcement(res)
    res_dict["overlay_data_url"] = encode_jpeg_data_url(
        overlay, max_width=1440, quality=91
    )
    res_dict["original_data_url"] = encode_jpeg_data_url(
        img, max_width=1280, quality=86
    )
    res_dict["bore_zoom_data_url"] = extract_bore_zoom_data_url(
        overlay, res.hole.bbox_xywh
    )
    return res_dict


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "Jaguar Land Rover Vision AOI",
        "neural_tts_available": HAS_EDGE_TTS,
    }


@app.get("/api/voices")
def list_female_voices() -> dict:
    return {
        "default": DEFAULT_FEMALE_VOICE,
        "neural_available": HAS_EDGE_TTS,
        "voices": FEMALE_VOICE_PACKS,
    }


class TTSRequest(BaseModel):
    text: str
    voice: str = DEFAULT_FEMALE_VOICE


@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest) -> Response:
    if not HAS_EDGE_TTS:
        raise HTTPException(
            status_code=503, detail="Neural TTS unavailable; use browser female voice."
        )
    try:
        audio_bytes = await synthesize_female_tts(req.text, req.voice)
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Neural TTS synthesis error: {exc}")


@app.post("/api/inspect")
async def inspect_uploaded_image(file: UploadFile = File(...)) -> dict:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=400,
            detail="Unsupported or corrupted image file. Please upload a valid BMP, PNG, JPG, or WEBP image.",
        )
    fname = file.filename or "captured_image.jpg"
    return build_inspection_payload(img, filename=fname)


# Serve built React frontend
FRONTEND_DIST = r"C:\jaguar\frontend\dist"
if os.path.isdir(FRONTEND_DIST):
    app.mount(
        "/assets",
        StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")),
        name="assets",
    )

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        target = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(target):
            return FileResponse(target)
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
