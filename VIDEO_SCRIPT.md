# Jaguar Land Rover Vision AOI: Short Demo Video Script

## SPOKEN SCRIPT (read exactly)

1. "Hello everyone. This is our Jaguar Land Rover Vision Quality Inspection system. It checks every bracket part automatically and gives a pass or reject result in less than one second."
2. "Each bracket has to pass two quality checks. First, the hole must be the correct size, with no burr inside. Second, the green ACPPL OK sticker must be on the part. Doing this by hand is slow and people make mistakes, so we built a system that does it automatically."
3. *(Upload OK image)* "Now I'll upload an image from our industrial Baumer camera. The system finds the hole, measures its shape, checks the edge for burrs, and then looks for the green sticker. The result is OK. The hole is clean and the sticker is there, so this part passes."
4. *(Upload sticker-missing image)* "Next, a part with a problem. The hole on this part is fine, but the green OK sticker is missing. The system rejects it straight away and clearly says why: sticker missing."
5. *(Upload hole-undersize image)* "Now a hole defect. This hole is undersize and has a burr inside. The zoomed view highlights the defect, and the system shows measurements like peak burr and solidity. This part is rejected for hole undersize with burr."
6. *(Camera tab)* "The system works with more than the industrial camera. It also takes images from a webcam or a mobile phone, at any resolution or zoom level, because every image is resized to a standard size before it is checked."
7. "The system uses Python, OpenCV and FastAPI on the backend, with a React dashboard. We tested it on 758 real part images. It's fast, it shows the reason for every decision, and it announces the result by voice, so it's ready for the production line. Thank you."

---

**Length:** about 90 seconds · **Format:** screen recording + voice-over

---

## Before you record
1. Double-click `start_app.bat`. The app opens at http://127.0.0.1:8000.
2. Pick 3 sample images in advance:
   - **OK part:** `OK\VCXU-32C\` (any image)
   - **Sticker missing:** `NOTOKAY\okstickermissing\VCXU-32C\`
   - **Hole undersize / burr:** `NOTOKAY\holeundersize\VCXU-32C\`
3. Turn the voice assistant **ON** and click **Reset** so the counters start at zero.

---

## Scene 1: Intro (0:00 – 0:10)
**On screen:** The app home page ("Ready for Live Part Inspection").

> "This is our Jaguar Land Rover Vision Quality Inspection system. It automatically checks every bracket part for hole defects and a missing OK sticker, in under a second."

## Scene 2: The problem (0:10 – 0:20)
**On screen:** Hover over the upload area / camera tab.

> "Each bracket has to pass two checks. First, the bore hole must be the right size with no burr. Second, the green ACPPL OK sticker must be there. Checking this by hand is slow and people make mistakes, so we automated it."

## Scene 3: OK part (0:20 – 0:38)
**On screen:** Upload the **OK** image. Show the green verdict, the overlay, and the bore zoom.

> "I'll upload an image from the industrial Baumer camera. The system finds the hole, fits a reference ellipse, and measures how rough the rim is and how deep any burr goes. It also looks for the green sticker."
>
> *(Voice plays: "Inspection passed…")*
>
> "Result: **OK**. The hole is clean and the sticker is there."

## Scene 4: Sticker missing (0:38 – 0:52)
**On screen:** Upload the **sticker-missing** image. Show the red verdict.

> "This part has a good hole, but no green sticker. The system rejects it and says why: **sticker missing**."

## Scene 5: Hole undersize / burr (0:52 – 1:08)
**On screen:** Upload the **hole-undersize** image. Open the bore zoom and point to the highlighted burr and the Peak Burr / Solidity numbers.

> "In this one the hole is undersize and has a burr inside. You can see the defect highlighted in the zoomed bore view, along with measurements like peak burr and solidity. Rejected: **hole undersize with burr**."

## Scene 6: Live camera (1:08 – 1:18)
**On screen:** Switch to the **Camera** tab and capture a frame (webcam or phone).

> "It isn't limited to the industrial camera. Any image goes through the same pipeline: webcam, phone photo, any resolution. Every image is resized to a standard working size first, so the checks work at any zoom level."

## Scene 7: How it works + close (1:18 – 1:30)
**On screen:** Show the session counters/history, then click **Download** on the annotated image.

> "Under the hood it's a FastAPI and OpenCV backend with a React dashboard. We tested it on all 758 real part images: OK, sticker missing, and hole undersize. Fast, explainable inspection with voice feedback, ready for the production line. Thank you."

---

## Tips for recording
- Record at 1080p. Hide the bookmarks bar and zoom the browser to 110–125%.
- Leave 1–2 seconds after each verdict so the voice announcement finishes.
- Record the voice-over on its own if you can, then line it up with the screen capture.
- **30-second version:** use Scenes 1, 3, 5, and 7 only.
