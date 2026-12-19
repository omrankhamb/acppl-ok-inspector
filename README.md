# ACPPL OK Inspector

Real-time OpenCV + FastAPI + React system that inspects automotive brackets for hole burr/undersize defects and checks that the green "ACPPL OK" sticker is present. Works with industrial, webcam and mobile phone images, with voice announcements.

## Classes
| Class | Meaning |
|---|---|
| `OK` | Clean bore and green sticker present |
| `okstickermissing` | Bore OK, sticker missing |
| `holeundersize` | Hole undersize / inner burr, or hole not found |

## How it works
1. Resize the image so its long edge is 2048 px.
2. Find the hole: backlit threshold first, then bright-background and dark-background fallbacks.
3. Fit an ellipse to the hole edge and measure rim roughness and P99 burr depth as a % of hole diameter.
4. Detect the green sticker in HSV color space; its area must be at least 1.15× the hole area.

## Setup
```bash
pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
python api_server.py
```
Open http://127.0.0.1:8000

For frontend development, run `npm run dev` in `frontend/` (http://127.0.0.1:5173). It forwards `/api` requests to the backend on port 8000.

## Command line
```bash
python inspector.py path/to/image_or_folder --out-dir results
python benchmark.py   # needs the dataset folders OK/ and NOTOKAY/
```

## Dataset
The dataset images are not in this repo. `benchmark.py` expects:
```
OK/VCXU-32C/*.bmp
NOTOKAY/okstickermissing/VCXU-32C/*.bmp
NOTOKAY/holeundersize/VCXU-32C/*.bmp
```

## Tech stack
Python, OpenCV, NumPy, FastAPI, React, Vite, Bootstrap, Edge neural TTS.
