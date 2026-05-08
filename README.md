# 🤟 Sanket — AI Hand Gesture Recognition System

> A real-time communication bridge for the deaf and mute community, powered by Deep Learning and Computer Vision.

---

## 📝 Overview

**Sanket** (Sanskrit: *signal / gesture*) is an AI-powered system that detects hand gestures via a webcam and converts them into text and synthesised speech in real-time. Instead of typing, users sign in front of the camera to build words and sentences — enabling fluid, natural communication.

---

## 🚀 Key Features

| Feature | Detail |
|---|---|
| **36-Class Recognition** | Letters A–Z and digits 0–9 |
| **Dual-Hand Tracking** | Union bounding box for two-handed signs |
| **Auto-Capture** | Adds a letter after holding a gesture steady (configurable 0.5–3 s) |
| **Smart Word Suggestions** | Real-time autocomplete powered by `pyspellchecker` |
| **Text-to-Speech** | Reads the composed message aloud via `pyttsx3` |
| **Performance Optimised** | 8–15 FPS on standard CPUs using EfficientNetV2B3 + Keras |

---

## 🛠️ Technology Stack

- **Deep Learning** — TensorFlow / Keras (EfficientNetV2B3 backbone)
- **Hand Detection** — MediaPipe Hands (up to 2 hands simultaneously)
- **UI Framework** — CustomTkinter (Dark theme, indigo/purple palette)
- **Inference** — Keras float32 (TFLite re-export supported)
- **TTS** — pyttsx3

---

## 🧠 How It Was Built

### 1. Data Strategy
A perfectly balanced dataset of **36,000 images** (1,000 per class) trained on Kaggle T4 GPU to eliminate class bias.

### 2. Model Architecture
**EfficientNetV2B3** via Transfer Learning — best accuracy-to-size ratio (14.4 M parameters) for CPU inference.
- **Dual Pooling** — GlobalAverage + GlobalMax concatenated for richer features
- **White Canvas Preprocessing** — crops the hand ROI (union of both hands) and centres it on a white 128×128 square before inference, bridging the gap between clean training data and real-world backgrounds

### 3. Training Results
| Metric | Value |
|---|---|
| Test Accuracy | **99.92%** |
| F1 Score | **1.00** across all 36 classes |
| Training split | 80% / 10% / 10% |

---

## 📥 External Resources (required)

Due to GitHub file-size limits, the trained model files are hosted on Google Drive:

👉 **[Download from Google Drive](https://drive.google.com/drive/folders/1sE019MdjpUo358wCiCn_7j7xD4vKVuts?usp=sharing)**

Place the downloaded files as follows:

```
sanket2.O/
└── gesture_app/
    ├── best_gesture_model.keras   ← place here (283 MB)
    └── label_map.json             ← already included
```

---

## 🏃 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/nikhilkushawaha/sanket.git
cd sanket
```

### 2. Download model files

Download `best_gesture_model.keras` from the Drive link above and place it inside `gesture_app/`.

### 3. Set up the environment

```bash
cd gesture_app
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### 4. Run the app

```bash
python gesture_app.py
```

> **Note:** The Keras model takes ~60–90 s to warm up on CPU. The status dot turns **green** when ready.

---

## 📂 Project Structure

```
sanket2.O/
├── gesture_app/
│   ├── gesture_app.py          # Main UI + inference engine
│   ├── label_map.json          # {index: class} for 36 classes
│   └── requirements.txt        # Python dependencies
├── src/
│   ├── training.py             # Full Kaggle training script (EfficientNetV2B3)
│   └── image dataset.zip       # Raw training images (36,000)
├── assets/
│   └── training_curves.png     # Loss / accuracy plots
├── v4.ipynb                    # Experimental notebook
└── README.md
```

---

## 🔑 Core Code Walkthrough

### White Canvas Preprocessing
```python
def _roi_to_input(roi_rgb: np.ndarray) -> np.ndarray:
    """Centre the hand ROI on a white square canvas before inference."""
    roi_h, roi_w = roi_rgb.shape[:2]
    side   = max(roi_h, roi_w)
    canvas = np.ones((side, side, 3), dtype=np.uint8) * 255
    y_off  = (side - roi_h) // 2
    x_off  = (side - roi_w) // 2
    canvas[y_off:y_off+roi_h, x_off:x_off+roi_w] = roi_rgb
    return cv2.resize(canvas, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
```

### Dual-Hand Union Bounding Box
```python
# Collect landmarks from ALL detected hands → compute one wide bbox
all_xs, all_ys = [], []
for hl in result.multi_hand_landmarks:
    all_xs.extend([lm.x for lm in hl.landmark])
    all_ys.extend([lm.y for lm in hl.landmark])
x1 = max(0, int((min(all_xs) - ROI_PAD) * w))
y1 = max(0, int((min(all_ys) - ROI_PAD) * h))
x2 = min(w, int((max(all_xs) + ROI_PAD) * w))
y2 = min(h, int((max(all_ys) + ROI_PAD) * h))
```

### Auto-Capture Logic
```python
if smoothed == self._hold_letter:
    elapsed = now - self._hold_start
    self._hold_progress = min(elapsed / hold_dur, 1.0)
    if self._hold_progress >= 1.0:
        self._auto_add(smoothed)   # letter captured!
```

---

## 📜 License

MIT License — free to use, modify and distribute.
