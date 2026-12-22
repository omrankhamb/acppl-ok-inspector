"""
================================================================================
FILE: api_server.py
PURPOSE: FastAPI Web Backend Connecting the React UI to the Hybrid AI Engine.
================================================================================

WHAT THIS FILE DOES (IN SIMPLE ENGLISH):
Acts as the bridge between the browser dashboard and Python computer vision:
  - GET  /api/health  : Reports server status, Neural TTS, and CNN readiness.
  - GET  /api/voices  : Returns available female voice accents for the dropdown.
  - POST /api/tts     : Converts verdict text into cached MP3 voice audio.
  - POST /api/track   : Fast live webcam tracker (~12 ms) returning normalized
                        [0..1] hole & sticker coordinates for real-time overlays.
  - POST /api/inspect : Runs full Sub-Pixel RANSAC + CNN inspection and returns
                        JSON measurements plus Base64 JPEG overlay/zoom images.
  - Static SPA Host   : Serves the built React app from `frontend/dist/`.

LIBRARIES USED AND WHY WE NEED THEM:
  - asyncio               : Background startup pre-warming of voice MP3 audio.
  - base64                : Turns JPEG image bytes into text URLs inside JSON.
  - os                    : Finds `frontend/dist` relative to this file.
  - asynccontextmanager   : Manages FastAPI startup/shutdown background tasks.
  - dataclasses.asdict    : Converts InspectionResult dataclasses into JSON dicts.
  - typing                : Type hints (Dict, List, Tuple).
  - cv2 (OpenCV)          : Decodes uploaded image bytes, crops bore zoom, encodes JPEG.
  - numpy (np)            : Wraps raw HTTP bytes into a uint8 array for OpenCV.
  - fastapi               : Web API framework, file upload handling, CORS, static host.
  - pydantic.BaseModel    : Validates incoming JSON body for POST /api/tts.
  - inspector             : Imports JaguarInspector & InspectionResult.
  - edge_tts (optional)   : Microsoft Edge Neural Female Voice MP3 synthesis.
  - uvicorn (in __main__) : ASGI server hosting FastAPI on http://127.0.0.1:8000.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from baumer_camera import HAS_NEOAPI, BaumerCamera
from inspector import InspectionResult, JaguarInspector

try:
    import edge_tts

    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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

_TTS_CACHE: Dict[Tuple[str, str], bytes] = {}
_MAX_TTS_CACHE = 128

STANDARD_ANNOUNCEMENTS = {
    "ok": "Inspection passed. The hole bore is clean, and the O K approval sticker is verified.",
    "sticker_missing": "Inspection rejected. The hole bore is okay, but the O K approval sticker is missing.",
    "hole_missing": "Inspection rejected. Primary inspection hole was not detected or is blocked.",
    "hole_burr": "Inspection rejected. Hole is undersize with an inner burr defect detected.",
    "welcome": "Jaguar Land Rover vision inspection assistant ready.",
}


async def synthesize_female_tts(text: str, voice_id: str) -> bytes:
    """
    HOW IT WORKS:
    Checks `_TTS_CACHE` (RAM dictionary) first for instant (<1 ms) repeat playback.
    If not cached yet, streams MP3 audio chunks from Microsoft Edge Neural TTS
    (`edge_tts.Communicate`), saves them in cache (up to 128 entries), and returns bytes.
    """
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
    """Pre-generates MP3 audio for the 5 standard verdicts at startup so first inspection speaks instantly."""
    if not HAS_EDGE_TTS:
        return
    for phrase in STANDARD_ANNOUNCEMENTS.values():
        try:
            await synthesize_female_tts(phrase, DEFAULT_FEMALE_VOICE)
        except Exception:
            break


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """FastAPI startup/shutdown hook: starts `_prewarm_default_voice()` in background without blocking boot."""
    task = asyncio.create_task(_prewarm_default_voice())
    yield
    if not task.done():
        task.cancel()
    baumer_cam.close()


app = FastAPI(
    title="Jaguar Land Rover Hybrid Vision AOI API",
    version="3.0.0",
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
baumer_cam = BaumerCamera(auto_connect=False)


def build_voice_announcement(res: InspectionResult) -> str:
    """Maps an InspectionResult verdict to its clear spoken English announcement sentence."""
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
    """
    HOW IT WORKS:
    Optionally shrinks wide images, compresses the OpenCV BGR array to JPEG, and
    encodes it as a Base64 Data URL (`data:image/jpeg;base64,...`) so React can
    render it directly inside `<img src={...} />` without saving temp files.
    """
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
    """
    HOW IT WORKS:
    Crops a padded square around the detected hole (`hole_bbox`) from the annotated
    overlay, resizes it cleanly to 380x380 px, and returns it as a Base64 JPEG URL
    for the dashboard's dedicated 2x Bore Rim Zoom preview card.
    """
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
    """
    HOW IT WORKS:
    Runs `inspector.inspect_image(..., return_overlay=True)`, converts the dataclass
    result to a JSON dict via `asdict()`, and attaches the spoken sentence plus the
    3 Base64 JPEG images (`overlay_data_url`, `original_data_url`, `bore_zoom_data_url`).
    """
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
    """Returns server readiness, Edge TTS availability, and whether StickerOKNet CNN loaded."""
    return {
        "status": "ok",
        "service": "Jaguar Land Rover Hybrid Vision AOI v3",
        "neural_tts_available": HAS_EDGE_TTS,
        "sticker_cnn_loaded": inspector.sticker_detector.model is not None,
    }


@app.get("/api/voices")
def list_female_voices() -> dict:
    """Returns the list of female neural voice accents to populate the UI dropdown menu."""
    return {
        "default": DEFAULT_FEMALE_VOICE,
        "neural_available": HAS_EDGE_TTS,
        "voices": FEMALE_VOICE_PACKS,
    }


# ==============================================================================
# CLASS: TTSRequest (inherits from Pydantic BaseModel)
# ==============================================================================
# SIMPLE EXPLANATION:
# Defines the exact JSON shape expected by POST /api/tts:
#   - `text`  : The sentence to speak aloud.
#   - `voice` : The chosen female voice ID (defaults to US Aria Neural).
class TTSRequest(BaseModel):
    text: str
    voice: str = DEFAULT_FEMALE_VOICE


@app.post("/api/tts")
async def tts_endpoint(req: TTSRequest) -> Response:
    """Receives `{text, voice}` JSON and returns raw `audio/mpeg` MP3 voice bytes."""
    if not HAS_EDGE_TTS:
        raise HTTPException(
            status_code=503, detail="Neural TTS unavailable; use browser female voice."
        )
    try:
        audio_bytes = await synthesize_female_tts(req.text, req.voice)
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Neural TTS synthesis error: {exc}")


@app.post("/api/track")
async def track_camera_frame(file: UploadFile = File(...)) -> dict:
    """
    HOW IT WORKS:
    Lightweight endpoint polled repeatedly while the live webcam is open.
    Decodes a small JPEG frame and calls `inspector.track_live_frame(img)`,
    returning ONLY tiny JSON coordinates (~12 ms) so live overlay rings stay smooth.
    """
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty frame")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid frame")
    return inspector.track_live_frame(img)


@app.post("/api/inspect")
async def inspect_uploaded_image(file: UploadFile = File(...)) -> dict:
    """
    HOW IT WORKS:
    Main inspection endpoint called on file upload or camera Capture button click.
    Reads raw upload bytes -> decodes with `cv2.imdecode` (rejects empty/corrupt files
    with HTTP 400) -> returns full JSON report + annotated Base64 images.
    """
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


# --- Baumer VCXU-32C Industrial Camera Endpoints ---
class BaumerConnectRequest(BaseModel):
    serial_number: Optional[str] = None


class BaumerSettingsRequest(BaseModel):
    exposure: Optional[float] = None
    gain: Optional[float] = None


def _baumer_status_payload() -> dict:
    connected = baumer_cam.is_connected()
    return {
        "neoapi_installed": HAS_NEOAPI,
        "connected": connected,
        "serial_number": baumer_cam.serial_number,
        "exposure": baumer_cam.get_exposure() if connected else None,
        "gain": baumer_cam.get_gain() if connected else None,
        "last_error": baumer_cam.last_error,
    }


@app.get("/api/baumer/status")
def baumer_status() -> dict:
    return _baumer_status_payload()


@app.post("/api/baumer/connect")
def baumer_connect(req: Optional[BaumerConnectRequest] = None) -> dict:
    sn = req.serial_number if req else None
    ok = baumer_cam.connect(serial_number=sn)
    payload = _baumer_status_payload()
    if not ok:
        raise HTTPException(
            status_code=503,
            detail=payload["last_error"] or "Failed to connect to Baumer camera.",
        )
    return payload


@app.post("/api/baumer/disconnect")
def baumer_disconnect() -> dict:
    baumer_cam.close()
    return _baumer_status_payload()


@app.post("/api/baumer/settings")
def baumer_settings(req: BaumerSettingsRequest) -> dict:
    if not baumer_cam.is_connected():
        raise HTTPException(status_code=503, detail="Baumer camera is not connected.")
    if req.exposure is not None:
        baumer_cam.set_exposure(req.exposure)
    if req.gain is not None:
        baumer_cam.set_gain(req.gain)
    return _baumer_status_payload()


@app.get("/api/baumer/frame")
def baumer_live_frame() -> Response:
    if not baumer_cam.is_connected():
        raise HTTPException(status_code=503, detail="Baumer camera is not connected.")
    frame = baumer_cam.get_frame()
    if frame is None:
        raise HTTPException(status_code=504, detail="No frame received from Baumer camera.")
    h, w = frame.shape[:2]
    if w > 1024:
        sc = 1024.0 / float(w)
        frame = cv2.resize(frame, (1024, int(round(h * sc))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode Baumer live frame.")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/api/baumer/inspect")
def baumer_capture_and_inspect() -> dict:
    if not baumer_cam.is_connected():
        raise HTTPException(status_code=503, detail="Baumer camera is not connected.")
    frame = baumer_cam.get_frame()
    if frame is None:
        raise HTTPException(status_code=504, detail="Failed to capture frame from Baumer camera.")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return build_inspection_payload(frame, filename=f"baumer_{stamp}.bmp")


# Serve built React frontend relative to current project directory
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")
if os.path.isdir(FRONTEND_DIST):
    app.mount(
        "/assets",
        StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")),
        name="assets",
    )

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        """Serves built React assets directly, or `index.html` for any frontend SPA route."""
        target = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(target):
            return FileResponse(target)
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
