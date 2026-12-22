# ACPPL OK Inspector

Real-time Hybrid OpenCV + PyTorch CNN + FastAPI + React system that inspects automotive brackets for hole burr/undersize defects and verifies that the green `"ACPPL OK"` sticker is present. Works with industrial Baumer cameras (preserving natural exposure), USB webcams, and mobile phone images, with female neural voice announcements.

## Classes
| Class | Meaning |
|---|---|
| `OK` | Clean bore and CNN-verified green `"ACPPL OK"` sticker present |
| `okstickermissing` | Bore OK, green `"ACPPL OK"` sticker missing |
| `holeundersize` | Hole undersize / inner burr, or hole not found |

## How it works
1. **Normalize resolution:** Resize input image so its longer edge is `2048 px`.
2. **Stage 1 — Hole & Burr Metrology (`inspector.py`):**
   - Segment the hole via 3 passes: backlit threshold (`140`), CLAHE + Otsu bright-background fallback, and dark-hole fallback.
   - Reject green-tinted interiors so the printed `"O"` inside the green sticker is never mistaken for a hole.
   - Refine rim contour to sub-pixel precision (`refine_rim_subpixel_devernay`), fit an outlier-filtered outer ellipse, and compute rim roughness (`<= 1.105%`), P99 burr depth (`<= 4.820%`), and virtual GO-gauge pin (`distanceTransform`).
3. **Stage 2 — Green Sticker Verification (`sticker_verifier.py`):**
   - Tight HSV green segmentation (`H: 35..85, S: 95..255, V: 65..255`), RGB green-dominance check, and `StickerOKNet` PyTorch CNN verification (`weights/sticker_ok_cnn.pt`) across all 4 rotations, plus a washed-out recovery pass (`min(R, B)` + high CNN gate) for over-exposed frames.
   - Sticker area must be at least `1.10x` the hole area.

## Setup
```bash
pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
python -B api_server.py
```
Open http://127.0.0.1:8000 (or run `start_app.bat`).

For frontend development, run `npm run dev` in `frontend/` (`http://127.0.0.1:5173`), which proxies `/api` requests to the backend on port `8000`.

## Command line
```bash
python -B inspector.py path/to/image_or_folder --out-dir results
python -B benchmark.py   # requires dataset folders OK/ and NOTOKAY/
```

## Tech stack
Python, OpenCV, NumPy, PyTorch (`StickerOKNet`), FastAPI, Uvicorn, Baumer `neoapi` (optional), React, Vite, Bootstrap 5, Edge Neural TTS.
