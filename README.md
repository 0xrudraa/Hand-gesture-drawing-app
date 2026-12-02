# Air CAD & Smart Sketch Studio

A webcam-based "air CAD" desktop app. Use your hand to draw precision polygons, sketch freehand shapes that snap into clean circles and polygons, write annotations, and measure real objects held in front of the camera. Everything shows live dimensions in centimetres, and you can export a print-ready A4 blueprint PDF.

Built with OpenCV, MediaPipe (Tasks API), NumPy and FPDF. The whole app is a single file: `main.py`.

## Features

| Mode | What it does |
|------|--------------|
| **1 · POLYGON** | Pinch to drop vertices. Live edge lengths, corner angles, area and perimeter. Move near the first point and pinch to close. |
| **2 · AUTO-SHAPE** | Draw a rough shape with your index finger. When you lift your hand pose, it snaps to a clean circle or polygon. |
| **3 · WRITE** | Freehand handwriting layer drawn with your fingertip. |
| **4 · MEASURE** | Hold an object in view to see its size live. Pinch inside its box to pin the measurement. |

Plus real-world scale calibration with a credit card, undo, and PDF export.

## Requirements

- **Python 3.14+** (the project targets Python 3.14 and MediaPipe 1.2.3+)
- A webcam
- The Python libraries below

| Library | Install name | Used for |
|---------|--------------|----------|
| OpenCV | `opencv-python` | Camera capture, drawing, display |
| NumPy | `numpy` | Image arrays and geometry |
| MediaPipe | `mediapipe` | Hand landmark detection (Tasks API) |
| FPDF | `fpdf2` | PDF export |

> Install **`fpdf2`**, not `fpdf`. Both are imported as `fpdf`, so installing both causes conflicts.
> Install **`opencv-python`**, not `opencv-python-headless` (the headless build has no window support).

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment (recommended)

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the libraries

```bash
pip install -r requirements.txt
```

Or install them directly:

```bash
pip install opencv-python numpy mediapipe fpdf2
```

### 4. Download the hand model

The app needs MediaPipe's hand model file named exactly `hand_landmarker.task`, placed **in the same folder as `main.py`**.

**Windows (PowerShell)**
```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -OutFile "hand_landmarker.task"
```

**macOS / Linux**
```bash
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Or open the URL in a browser and save the file next to `main.py`.

### 5. Run

```bash
python main.py
```

## How to use

### Step 1 (recommended): calibrate the scale

By default the app assumes 38 pixels = 1 cm, which is only a rough guess. For real measurements:

1. Press **`K`**.
2. Hold a standard credit/ID card (ISO ID-1, 8.56 cm wide) flat in view.
3. **Pinch** the left edge of the card, then **pinch** the right edge.
4. The scale updates immediately and every label recalculates.

Keep your drawing or objects at about the same distance from the camera as the card. Measurements are only accurate for things lying flat at that distance.

### Step 2: pick a mode

Press **`1`–`4`** to jump to a mode, or **`M`** to cycle. **`W`** jumps straight to WRITE.

### Gestures

| Gesture | How |
|---------|-----|
| **Pinch** | Touch thumb tip to index tip. Holding it counts as one click. |
| **Pen down (draw/write)** | Index finger up, middle finger folded |
| **Pen up / hover** | Index and middle fingers both up, or hand relaxed |

### Mode details

- **POLYGON:** Pinch to place each vertex. A live line follows your finger with its length. After 3+ points, move near the first point (amber ring and "Pinch to Close") and pinch to finish the shape.
- **AUTO-SHAPE:** Draw with pen down, then switch to pen up. Circles and 3-8 sided polygons snap into place. Very small or messy strokes are ignored.
- **WRITE:** Write with pen down. Lift to start a new stroke.
- **MEASURE:** Place an object in view, ideally against a plain contrasting background. Pinch while your fingertip is inside its box to pin it.

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `M` | Cycle modes |
| `1` `2` `3` `4` | Jump to POLYGON / AUTO-SHAPE / WRITE / MEASURE |
| `W` | Jump to WRITE |
| `K` | Calibrate scale with a card |
| `Z` | Undo last vertex, or last shape/measurement |
| `E` | Erase handwriting only |
| `C` | Clear everything |
| `S` | Export blueprint PDF |
| `Q` | Quit |

## PDF export

Press **`S`** to save `air_cad_YYYYMMDD_HHMMSS.pdf` in the current folder: an A4 landscape blueprint with a grid, your shapes, dimension labels, handwriting in navy ink, a border, and a title block showing the calibrated scale and timestamp.

## Troubleshooting

- **"hand_landmarker.task not found":** download the model (step 4) and keep it next to `main.py`.
- **Camera doesn't open:** close other apps using the webcam. On macOS, allow camera access for your terminal in System Settings → Privacy & Security → Camera. If you have several cameras, change `cv2.VideoCapture(0)` in `main.py` to `1`, `2`, etc.
- **`cv2.imshow` / "function is not implemented" error:** you have the headless OpenCV build. Run `pip uninstall opencv-python-headless` then `pip install opencv-python`.
- **Pinch triggers too easily or not enough:** adjust `PINCH_THRESHOLD` near the top of `main.py`.
- **Hand not detected:** use good, even lighting and keep your hand fully in frame.
- **Measurements look off:** recalibrate with `K` and keep the object flat and at the same distance as the card.
- **Install fails on `mediapipe`:** check that your Python version has a MediaPipe build available; try a virtual environment with a supported Python version.

## Uploading to GitHub

From the project folder:

```bash
git init
git add main.py README.md requirements.txt .gitignore
git commit -m "Initial commit: Air CAD & Smart Sketch Studio"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Create the empty repository on github.com first (without a README, since you already have one). The `.gitignore` keeps the model file, generated PDFs and virtual environment out of the repo.

## License

Add a license of your choice (for example MIT) before sharing publicly.
