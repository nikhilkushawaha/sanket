"""
Sanket — AI Hand Gesture Recognition
Real-time communication bridge for the deaf and mute community.

Features:
  - EfficientNetV2B3 (99.92% accuracy, 36 classes A–Z & 0–9)
  - Dual-hand tracking with union bounding box (two-handed signs)
  - Word prediction with 3 autocomplete suggestions
  - White canvas preprocessing for clean inference
  - Auto-capture with configurable hold timer
  - Text-to-Speech output
  - Camera selector (laptop / external / other)
"""

import customtkinter as ctk
import cv2
import json
import numpy as np
import threading
import time
import queue
from collections import deque, Counter
from PIL import Image, ImageTk, ImageDraw
import mediapipe as mp
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# TensorFlow — imported once at module level (not per-frame)
try:
    import tensorflow as tf
    _TF_AVAILABLE = True
except ImportError:
    _TF_AVAILABLE = False
    print("WARNING: TensorFlow not found. Model will not load.")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ── Paths ─────────────────────────────────────────────────────────────────────
# NOTE: The downloaded asl_model.tflite is a different/incompatible model.
# We force Keras mode by pointing TFLITE_PATH to a non-existent file.
# If you re-export gesture_model.tflite from best_gesture_model.keras,
# remove the '_disabled' suffix to re-enable TFLite fast inference.
TFLITE_PATH = "gesture_model.tflite_disabled"
KERAS_PATH  = "best_gesture_model.keras"
LABEL_MAP   = "label_map.json"

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE      = 128
CONF_THRESH   = 0.65
SMOOTH_FRAMES = 10
HISTORY_MAX   = 8
ROI_PAD       = 0.15
NUM_SUGGEST   = 3

CAM_W, CAM_H  = 320, 240
DISP_W        = 520
DISP_H        = 390

MP_EVERY_N    = 2
INFER_EVERY_N = 2
DRAW_EVERY_N  = 3

AUTO_HOLD_SEC = 1.5
AUTO_COOLDOWN = 1.5

# ── Colours ───────────────────────────────────────────────────────────────────
BG_PRIMARY   = "#0a0d14"
BG_SECONDARY = "#141824"
BG_CARD      = "#1a1f30"
BG_CARD2     = "#20263a"
ACCENT       = "#818cf8"   # indigo-400
ACCENT2      = "#a855f7"   # purple-500
ACCENT3      = "#38bdf8"   # sky-400
SUCCESS      = "#34d399"   # emerald-400
WARNING      = "#fbbf24"   # amber-400
DANGER       = "#f87171"   # red-400
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED   = "#64748b"
TEXT_DIM     = "#334155"


# ══════════════════════════════════════════════════════════════════════════════
# WORD PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════

class WordPredictor:
    """
    Lightweight word predictor using pyspellchecker's frequency dictionary.
    Falls back to a hardcoded common-word list if pyspellchecker is not installed.
    """

    FALLBACK_WORDS = [
        "the","be","to","of","and","a","in","that","have","it",
        "for","not","on","with","he","as","you","do","at","this",
        "but","his","by","from","they","we","say","her","she","or",
        "an","will","my","one","all","would","there","their","what",
        "so","up","out","if","about","who","get","which","go","me",
        "when","make","can","like","time","no","just","him","know",
        "take","people","into","year","your","good","some","could",
        "them","see","other","than","then","now","look","only","come",
        "its","over","think","also","back","after","use","two","how",
        "our","work","first","well","way","even","new","want","because",
        "any","these","give","day","most","hello","help","here","hand",
        "please","thank","sorry","yes","name","need","water","food",
        "home","school","love","friend","family","mother","father",
        "brother","sister","doctor","hospital","police","emergency",
        "stop","start","open","close","left","right","up","down",
        "yes","no","maybe","okay","fine","good","bad","happy","sad",
    ]

    def __init__(self):
        self._spell = None
        self._words = []
        self._ready = False
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from spellchecker import SpellChecker
            self._spell = SpellChecker()
            # Pull the full word list sorted by frequency (most common first)
            self._words = sorted(
                self._spell.word_frequency.words(),
                key=lambda w: self._spell.word_frequency[w],
                reverse=True
            )
            self._ready = True
        except ImportError:
            # pyspellchecker not installed — use fallback list
            self._words = self.FALLBACK_WORDS
            self._ready = True

    def suggest(self, prefix: str, n: int = NUM_SUGGEST) -> list[str]:
        """Return up to n suggestions starting with prefix (case-insensitive)."""
        if not prefix or not self._ready:
            return []
        prefix = prefix.lower()
        results = []
        for w in self._words:
            if w.startswith(prefix) and len(w) > len(prefix):
                results.append(w.upper())
                if len(results) >= n:
                    break
        return results


# ══════════════════════════════════════════════════════════════════════════════
# PLACEHOLDER
# ══════════════════════════════════════════════════════════════════════════════

def _make_placeholder(w=DISP_W, h=DISP_H) -> ImageTk.PhotoImage:
    img  = Image.new("RGB", (w, h), "#0d1018")
    draw = ImageDraw.Draw(img)
    for x in range(0, w, 40):
        draw.line([(x,0),(x,h)], fill="#161c2a", width=1)
    for y in range(0, h, 40):
        draw.line([(0,y),(w,y)], fill="#161c2a", width=1)
    cx, cy = w//2, h//2
    for r, col in [(130,"#1a2340"),(100,"#1e2d50"),(72,"#243562"),(48,"#2d3f78")]:
        draw.ellipse([cx-r,cy-r,cx+r,cy+r], outline=col, width=2)
    hc, ho = "#2a4a8a", "#3d6acc"
    draw.polygon([(cx-32,cy+10),(cx-38,cy-10),(cx-30,cy-30),(cx+30,cy-30),
                  (cx+38,cy-10),(cx+32,cy+10),(cx+28,cy+42),(cx-28,cy+42)],
                 fill=hc, outline=ho)
    for fx,fy,fw,fh in [(cx-26,cy-62,14,38),(cx-8,cy-70,14,44),
                         (cx+8,cy-66,14,40),(cx+24,cy-56,14,30)]:
        draw.rounded_rectangle([fx,fy,fx+fw,fy+fh], radius=6, fill=hc, outline=ho)
    draw.polygon([(cx-38,cy-8),(cx-55,cy-18),(cx-62,cy),
                  (cx-56,cy+18),(cx-38,cy+12)], fill=hc, outline=ho)
    for r, alpha in [(16,30),(10,60),(5,120),(3,200)]:
        ov = Image.new("RGBA",(w,h),(0,0,0,0))
        ImageDraw.Draw(ov).ellipse([cx-r,cy-r+6,cx+r,cy+r+6], fill=(77,156,249,alpha))
        img  = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
        draw = ImageDraw.Draw(img)
    for bx,by in [(18,18),(w-18,18),(18,h-18),(w-18,h-18)]:
        sx = 1 if bx < w//2 else -1
        sy = 1 if by < h//2 else -1
        draw.line([(bx,by),(bx+sx*24,by)], fill="#2a3a5a", width=2)
        draw.line([(bx,by),(bx,by+sy*24)], fill="#2a3a5a", width=2)
    bx0 = cx-100
    draw.rounded_rectangle([bx0,20,bx0+200,48], radius=14, fill="#151e30", outline="#253050")
    draw.ellipse([bx0+14,30,bx0+22,38], fill="#334155")
    draw.text((bx0+30,28), "CAMERA OFFLINE", fill="#4a5a7a")
    draw.text((cx,cy+70), "Press  [Start Camera]  to begin", fill="#3a5080", anchor="mm")
    draw.text((cx,cy+90), "EfficientNetV2B3  ·  99.92%  ·  A–Z & 0–9",
              fill="#253050", anchor="mm")
    return ImageTk.PhotoImage(img)


# ══════════════════════════════════════════════════════════════════════════════
# ARC HELPER
# ══════════════════════════════════════════════════════════════════════════════

def _draw_arc(frame, cx, cy, radius, progress, letter):
    cv2.circle(frame, (cx,cy), radius, (50,50,80), 3)
    sweep = int(360 * progress)
    if sweep > 0:
        col = (80,220,80) if progress < 0.5 else \
              (60,180,240) if progress < 0.85 else (60,100,255)
        cv2.ellipse(frame,(cx,cy),(radius,radius),-90,0,sweep,col,4,cv2.LINE_AA)
    if letter:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw,th),_ = cv2.getTextSize(letter, font, 1.0, 2)
        cv2.putText(frame, letter, (cx-tw//2, cy+th//2),
                    font, 1.0, (255,255,255), 2, cv2.LINE_AA)
    pct = f"{int(progress*100)}%"
    (pw,_),_ = cv2.getTextSize(pct, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.putText(frame, pct, (cx-pw//2, cy+radius+14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180,180,180), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
# SPEAK
# ══════════════════════════════════════════════════════════════════════════════

def _speak_in_thread(text: str):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"TTS error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# WHITE CANVAS PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def _roi_to_input(roi_rgb: np.ndarray) -> np.ndarray:
    roi_h, roi_w = roi_rgb.shape[:2]
    side   = max(roi_h, roi_w)
    canvas = np.ones((side, side, 3), dtype=np.uint8) * 255
    y_off  = (side - roi_h) // 2
    x_off  = (side - roi_w) // 2
    canvas[y_off:y_off+roi_h, x_off:x_off+roi_w] = roi_rgb
    return cv2.resize(canvas, (IMG_SIZE, IMG_SIZE)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ══════════════════════════════════════════════════════════════════════════════

class GestureApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Sanket")
        self.geometry("1360x840")
        self.minsize(1200, 780)
        self.configure(fg_color=BG_PRIMARY)

        # Word predictor
        self.predictor = WordPredictor()

        # Model
        self.use_tflite       = False
        self.interpreter      = None
        self.input_idx        = None
        self.output_idx       = None
        self.tflite_is_logits = False
        self.predict_fn       = None
        self.model_loaded     = False
        self.idx2label        = {}

        # Camera
        self.camera_running = False
        self.cap            = None
        self.cam_index      = 0

        # Prediction
        self.pred_buffer   = deque(maxlen=SMOOTH_FRAMES)
        self.current_pred  = ""
        self.current_conf  = 0.0
        self.smoothed_pred = ""

        # Text
        self.current_text = ""
        self.history      = []

        # Threading
        self.frame_queue        = queue.Queue(maxsize=2)
        self._ui_update_pending = False
        self.frame_count        = 0
        self.fps_time           = time.time()

        # Frame skip
        self._frame_n     = 0
        self._last_result = None
        self._last_probs  = None
        self._last_bbox   = None
        self._inp_buf     = np.zeros((1,IMG_SIZE,IMG_SIZE,3), dtype=np.float32)

        # Auto-capture
        self.auto_mode          = True
        self._hold_letter       = ""
        self._hold_start        = 0.0
        self._hold_progress     = 0.0
        self._last_capture_time = 0.0
        self._just_captured     = False

        # MediaPipe — track up to 2 hands for two-handed signs
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        self.hands    = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )

        self._build_ui()
        self._show_placeholder()
        self._load_model()

    # ── Placeholder ───────────────────────────────────────────────────────────

    def _show_placeholder(self):
        try:
            ph = _make_placeholder(DISP_W, DISP_H)
            self.cam_label.configure(image=ph, text="")
            self.cam_label.image = ph
        except Exception:
            self.cam_label.configure(image=None,
                text="Press [Start Camera] to begin")

    # ══════════════════════════════════════════════════════════════════════════
    # UI BUILD
    # ══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):

        # ── Header ────────────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color=BG_SECONDARY, corner_radius=0, height=60)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        ctk.CTkLabel(hdr, text="🤟  Sanket",
                     font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
                     text_color=TEXT_PRIMARY).pack(side="left", padx=20, pady=16)

        # Tagline next to title
        ctk.CTkLabel(hdr, text="|",
                     font=ctk.CTkFont(size=16), text_color="#2d3452").pack(
            side="left", padx=(0, 8))
        ctk.CTkLabel(hdr, text="Sign Language → Text → Speech",
                     font=ctk.CTkFont(family="Segoe UI", size=11),
                     text_color="#6272a4").pack(side="left")

        self.status_dot = ctk.CTkLabel(hdr, text="⬤  Model Loading...",
                                        font=ctk.CTkFont(size=12), text_color=WARNING)
        self.status_dot.pack(side="right", padx=20)

        self.infer_label = ctk.CTkLabel(hdr, text="",
                                         font=ctk.CTkFont(size=11), text_color=ACCENT)
        self.infer_label.pack(side="right", padx=8)

        ctk.CTkLabel(hdr, text="EfficientNetV2B3 · 36 Classes · 99.92%",
                     font=ctk.CTkFont(size=11), text_color="#3d4566"
                     ).pack(side="right", padx=8)

        # ── Status bar ────────────────────────────────────────────────────────
        sb = ctk.CTkFrame(self, fg_color=BG_SECONDARY, corner_radius=0, height=32)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)

        self.fps_label = ctk.CTkLabel(sb, text="FPS: —",
                                       font=ctk.CTkFont(size=11), text_color=TEXT_MUTED)
        self.fps_label.pack(side="left", padx=14)

        self.autocap_status = ctk.CTkLabel(sb, text="Auto-capture: ON",
                                            font=ctk.CTkFont(size=11), text_color=SUCCESS)
        self.autocap_status.pack(side="left", padx=14)

        self.cam_status = ctk.CTkLabel(sb, text="Camera: 0 (Laptop)",
                                        font=ctk.CTkFont(size=11), text_color=TEXT_MUTED)
        self.cam_status.pack(side="left", padx=14)

        ctk.CTkLabel(sb,
                     text="Sanket  ·  EfficientNetV2B3  ·  36 Classes  ·  99.92% Accuracy",
                     font=ctk.CTkFont(size=11), text_color="#3d4566"
                     ).pack(side="right", padx=14)

        # ── Body ──────────────────────────────────────────────────────────────
        body = ctk.CTkFrame(self, fg_color=BG_PRIMARY)
        body.pack(fill="both", expand=True, padx=12, pady=(10,8))
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # ── LEFT column ───────────────────────────────────────────────────────
        left = ctk.CTkFrame(body, fg_color=BG_PRIMARY, width=DISP_W+20)
        left.grid(row=0, column=0, sticky="ns", padx=(0,8))
        left.pack_propagate(False)
        left.grid_propagate(False)

        # Camera feed card
        cam_card = ctk.CTkFrame(left, fg_color=BG_CARD, corner_radius=14,
                                 width=DISP_W+16, height=DISP_H+16)
        cam_card.pack(pady=(0,8))
        cam_card.pack_propagate(False)

        self.cam_label = ctk.CTkLabel(cam_card, text="", fg_color=BG_CARD,
                                       corner_radius=10,
                                       width=DISP_W, height=DISP_H)
        self.cam_label.pack(padx=8, pady=8)

        # Prediction bar
        pbar = ctk.CTkFrame(left, fg_color=BG_CARD, corner_radius=12,
                             width=DISP_W+16, height=100)
        pbar.pack(pady=(0,8))
        pbar.pack_propagate(False)

        CELL_W = (DISP_W - 12) // 3

        det = ctk.CTkFrame(pbar, fg_color=BG_CARD2, corner_radius=10,
                            width=CELL_W, height=84)
        det.place(x=8, y=8)
        det.pack_propagate(False)
        ctk.CTkLabel(det, text="DETECTED",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TEXT_MUTED).pack(pady=(8,0))
        self.pred_label = ctk.CTkLabel(det, text="—",
                                        font=ctk.CTkFont(family="Segoe UI",
                                                          size=32, weight="bold"),
                                        text_color=ACCENT)
        self.pred_label.pack(expand=True)

        conf = ctk.CTkFrame(pbar, fg_color=BG_CARD2, corner_radius=10,
                             width=CELL_W, height=84)
        conf.place(x=8+CELL_W+4, y=8)
        conf.pack_propagate(False)
        ctk.CTkLabel(conf, text="CONFIDENCE",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TEXT_MUTED).pack(pady=(8,0))
        self.conf_label = ctk.CTkLabel(conf, text="0%",
                                        font=ctk.CTkFont(size=18, weight="bold"),
                                        text_color=SUCCESS)
        self.conf_label.pack()
        self.conf_bar = ctk.CTkProgressBar(conf, height=6, progress_color=SUCCESS)
        self.conf_bar.set(0)
        self.conf_bar.pack(fill="x", padx=10, pady=(4,8))

        smo = ctk.CTkFrame(pbar, fg_color=BG_CARD2, corner_radius=10,
                            width=CELL_W, height=84)
        smo.place(x=8+CELL_W*2+8, y=8)
        smo.pack_propagate(False)
        ctk.CTkLabel(smo, text="SMOOTHED",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color=TEXT_MUTED).pack(pady=(8,0))
        self.smooth_label = ctk.CTkLabel(smo, text="—",
                                          font=ctk.CTkFont(family="Segoe UI",
                                                            size=32, weight="bold"),
                                          text_color=ACCENT2)
        self.smooth_label.pack(expand=True)

        # Gesture History — fills remaining left space
        hist = ctk.CTkFrame(left, fg_color=BG_CARD, corner_radius=14,
                             width=DISP_W+16)
        hist.pack(fill="both", expand=True)

        ctk.CTkLabel(hist, text="Gesture History",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=TEXT_PRIMARY).pack(anchor="w", padx=14, pady=(12,4))

        self.history_frame = ctk.CTkFrame(hist, fg_color="transparent")
        self.history_frame.pack(fill="x", padx=10, pady=(0,12))
        self._render_history()

        # ── RIGHT column ──────────────────────────────────────────────────────
        right = ctk.CTkFrame(body, fg_color=BG_PRIMARY)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_rowconfigure(2, weight=1)
        right.grid_columnconfigure(0, weight=1)

        # Camera Control card
        ctrl = ctk.CTkFrame(right, fg_color=BG_CARD, corner_radius=14)
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0,8))

        ctrl_top = ctk.CTkFrame(ctrl, fg_color="transparent")
        ctrl_top.pack(fill="x", padx=14, pady=(12,6))
        ctk.CTkLabel(ctrl_top, text="Camera Control",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=TEXT_PRIMARY).pack(side="left")

        cam_sel_f = ctk.CTkFrame(ctrl_top, fg_color="transparent")
        cam_sel_f.pack(side="right")
        ctk.CTkLabel(cam_sel_f, text="Camera:",
                     font=ctk.CTkFont(size=11),
                     text_color=TEXT_MUTED).pack(side="left", padx=(0,6))
        self.cam_selector = ctk.CTkSegmentedButton(
            cam_sel_f,
            values=["0 — Laptop", "1 — External", "2 — Other"],
            command=self._on_cam_select,
            font=ctk.CTkFont(size=11), height=28)
        self.cam_selector.set("0 — Laptop")
        self.cam_selector.pack(side="left")

        btn_f = ctk.CTkFrame(ctrl, fg_color="transparent")
        btn_f.pack(fill="x", padx=10, pady=(0,12))
        self.start_btn = ctk.CTkButton(btn_f, text="▶  Start Camera",
                                        font=ctk.CTkFont(size=12, weight="bold"),
                                        fg_color=SUCCESS, hover_color="#16a34a",
                                        height=42, corner_radius=10,
                                        command=self._start_camera)
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(0,4))
        self.stop_btn = ctk.CTkButton(btn_f, text="■  Stop",
                                       font=ctk.CTkFont(size=12, weight="bold"),
                                       fg_color=BG_CARD2, hover_color=DANGER,
                                       height=42, corner_radius=10, state="disabled",
                                       command=self._stop_camera)
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(4,0))

        # Auto-capture card
        auto = ctk.CTkFrame(right, fg_color=BG_CARD, corner_radius=14)
        auto.grid(row=1, column=0, sticky="ew", pady=(0,8))

        ah = ctk.CTkFrame(auto, fg_color="transparent")
        ah.pack(fill="x", padx=14, pady=(12,4))
        ctk.CTkLabel(ah, text="Auto-Capture",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=TEXT_PRIMARY).pack(side="left")
        self.auto_switch = ctk.CTkSwitch(
            ah, text="", onvalue=True, offvalue=False,
            command=self._toggle_auto,
            fg_color=BG_CARD2, progress_color=ACCENT, width=44, height=22)
        self.auto_switch.pack(side="right")
        self.auto_switch.select()

        self.auto_desc = ctk.CTkLabel(
            auto,
            text=f"Hold gesture for {AUTO_HOLD_SEC:.1f}s to add automatically",
            font=ctk.CTkFont(size=11), text_color=TEXT_MUTED)
        self.auto_desc.pack(anchor="w", padx=14, pady=(0,4))

        sf = ctk.CTkFrame(auto, fg_color="transparent")
        sf.pack(fill="x", padx=14, pady=(0,12))
        ctk.CTkLabel(sf, text="Hold:",
                     font=ctk.CTkFont(size=11), text_color=TEXT_MUTED).pack(side="left")
        self.hold_val = ctk.CTkLabel(sf, text="1.5s",
                                      font=ctk.CTkFont(size=11, weight="bold"),
                                      text_color=ACCENT)
        self.hold_val.pack(side="right")
        self.hold_slider = ctk.CTkSlider(
            sf, from_=0.5, to=3.0, number_of_steps=25,
            command=self._on_hold_slider,
            fg_color=BG_CARD2, progress_color=ACCENT, height=14)
        self.hold_slider.set(AUTO_HOLD_SEC)
        self.hold_slider.pack(side="left", expand=True, fill="x", padx=8)

        # Text Output card — expands
        txt = ctk.CTkFrame(right, fg_color=BG_CARD, corner_radius=14)
        txt.grid(row=2, column=0, sticky="nsew")
        txt.grid_rowconfigure(1, weight=1)
        txt.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(txt, text="Text Output",
                     font=ctk.CTkFont(size=13, weight="bold"),
                     text_color=TEXT_PRIMARY).grid(
            row=0, column=0, sticky="w", padx=14, pady=(12,4))

        self.text_display = ctk.CTkTextbox(
            txt,
            font=ctk.CTkFont(family="Consolas", size=26, weight="bold"),
            fg_color=BG_CARD2, text_color=TEXT_PRIMARY,
            corner_radius=10, wrap="word")
        self.text_display.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0,6))
        self.text_display.configure(state="disabled")

        # ── Word suggestion bar ───────────────────────────────────────────────
        sug_frame = ctk.CTkFrame(txt, fg_color=BG_CARD2, corner_radius=10, height=44)
        sug_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(0,6))
        sug_frame.pack_propagate(False)
        sug_frame.grid_propagate(False)

        # Label on left
        ctk.CTkLabel(sug_frame, text="💡",
                     font=ctk.CTkFont(size=14),
                     text_color=WARNING).pack(side="left", padx=(10,4), pady=8)

        # 3 suggestion buttons
        self._sug_btns = []
        for i in range(NUM_SUGGEST):
            btn = ctk.CTkButton(
                sug_frame,
                text="",
                font=ctk.CTkFont(size=12, weight="bold"),
                fg_color=BG_CARD, hover_color=ACCENT3,
                text_color=TEXT_PRIMARY,
                corner_radius=8, height=30,
                state="disabled",
                command=lambda i=i: self._apply_suggestion(i)
            )
            btn.pack(side="left", padx=4, pady=7, expand=True, fill="x")
            self._sug_btns.append(btn)

        # Action buttons
        act = ctk.CTkFrame(txt, fg_color="transparent")
        act.grid(row=3, column=0, sticky="ew", padx=10, pady=(0,6))
        bc = {"height": 38, "corner_radius": 8,
              "font": ctk.CTkFont(size=12, weight="bold")}
        ctk.CTkButton(act, text="+ Add Letter", fg_color=ACCENT,
                      hover_color="#2563eb", command=self._add_letter,
                      **bc).pack(side="left", expand=True, fill="x", padx=2)
        ctk.CTkButton(act, text="Space", fg_color=BG_CARD2,
                      hover_color="#374151", command=self._add_space,
                      **bc).pack(side="left", expand=True, fill="x", padx=2)
        ctk.CTkButton(act, text="⌫", fg_color=BG_CARD2,
                      hover_color="#374151", command=self._backspace,
                      **bc).pack(side="left", expand=True, fill="x", padx=2)
        ctk.CTkButton(act, text="🗑 Clear", fg_color=BG_CARD2,
                      hover_color=DANGER, command=self._clear_text,
                      **bc).pack(side="left", expand=True, fill="x", padx=2)

        speak_f = ctk.CTkFrame(txt, fg_color="transparent")
        speak_f.grid(row=4, column=0, sticky="ew", padx=10, pady=(0,12))
        ctk.CTkButton(speak_f, text="🔊  Speak Text",
                      font=ctk.CTkFont(size=13, weight="bold"),
                      fg_color=ACCENT2, hover_color="#5b21b6",
                      height=44, corner_radius=10,
                      command=self._speak_text).pack(fill="x")

    # ══════════════════════════════════════════════════════════════════════════
    # WORD SUGGESTIONS
    # ══════════════════════════════════════════════════════════════════════════

    def _current_word(self) -> str:
        """Return the last incomplete word being typed."""
        parts = self.current_text.rstrip().split(" ")
        return parts[-1] if parts else ""

    def _update_suggestions(self):
        """Refresh suggestion buttons based on current word prefix."""
        prefix = self._current_word()
        suggestions = self.predictor.suggest(prefix, NUM_SUGGEST)

        for i, btn in enumerate(self._sug_btns):
            if i < len(suggestions):
                btn.configure(text=suggestions[i], state="normal",
                              fg_color=BG_CARD, text_color=TEXT_PRIMARY)
            else:
                btn.configure(text="", state="disabled", fg_color=BG_CARD2)

        # Store for apply
        self._current_suggestions = suggestions

    def _apply_suggestion(self, idx: int):
        """Replace current incomplete word with selected suggestion."""
        if not hasattr(self, '_current_suggestions'):
            return
        if idx >= len(self._current_suggestions):
            return

        word = self._current_suggestions[idx]
        # Remove current incomplete word
        parts = self.current_text.rstrip().split(" ")
        if parts:
            parts[-1] = word
        self.current_text = " ".join(parts) + " "
        self._refresh_text()
        self._update_suggestions()

    # ── Camera selector ───────────────────────────────────────────────────────

    def _on_cam_select(self, value: str):
        idx = int(value.split("—")[0].strip())
        self.cam_index = idx
        labels = {0: "Camera: 0 (Laptop)", 1: "Camera: 1 (External/Phone)",
                  2: "Camera: 2 (Other)"}
        self.cam_status.configure(text=labels.get(idx, f"Camera: {idx}"))

    # ── Auto-capture ──────────────────────────────────────────────────────────

    def _toggle_auto(self):
        self.auto_mode = self.auto_switch.get()
        if self.auto_mode:
            self.autocap_status.configure(text="Auto-capture: ON", text_color=SUCCESS)
            self.auto_desc.configure(
                text=f"Hold gesture for {self.hold_slider.get():.1f}s to add automatically")
        else:
            self.autocap_status.configure(text="Auto-capture: OFF", text_color=TEXT_MUTED)
            self.auto_desc.configure(text="Manual mode — click [Add Letter] to capture")
        self._hold_letter   = ""
        self._hold_progress = 0.0

    def _on_hold_slider(self, val):
        self.hold_val.configure(text=f"{val:.1f}s")
        if self.auto_mode:
            self.auto_desc.configure(
                text=f"Hold gesture for {val:.1f}s to add automatically")

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self):
        def load():
            try:
                if not _TF_AVAILABLE:
                    raise RuntimeError("TensorFlow is not installed.")
                if os.path.exists(TFLITE_PATH):
                    interp = tf.lite.Interpreter(model_path=TFLITE_PATH, num_threads=4)
                    interp.allocate_tensors()
                    self.interpreter = interp
                    self.input_idx   = interp.get_input_details()[0]['index']
                    self.output_idx  = interp.get_output_details()[0]['index']
                    dummy = np.zeros([1,IMG_SIZE,IMG_SIZE,3], dtype=np.float32)
                    interp.set_tensor(self.input_idx, dummy)
                    interp.invoke()
                    out = interp.get_tensor(self.output_idx)[0]
                    s   = float(np.sum(out))
                    self.tflite_is_logits = not (0.99 < s < 1.01)
                    self.use_tflite = True
                    backend = "Inference: TFLite ⚡"
                else:
                    # Load the correct EfficientNetV2B3 Keras model
                    model = tf.keras.models.load_model(KERAS_PATH)
                    dummy = tf.zeros([1,IMG_SIZE,IMG_SIZE,3])
                    self.predict_fn = tf.function(
                        model,
                        input_signature=[tf.TensorSpec(
                            shape=[1,IMG_SIZE,IMG_SIZE,3], dtype=tf.float32)]
                    )
                    _ = self.predict_fn(dummy)
                    self.use_tflite = False
                    backend = "Inference: Keras (EfficientNetV2B3) 🧠"
                with open(LABEL_MAP) as f:
                    self.idx2label = {int(k): v for k, v in json.load(f).items()}
                self.model_loaded = True
                self.after(0, lambda: self.status_dot.configure(
                    text="⬤  Model Ready", text_color=SUCCESS))
                self.after(0, lambda: self.infer_label.configure(text=backend))
            except Exception as e:
                self.after(0, lambda: self.status_dot.configure(
                    text=f"⬤  Error: {e}", text_color=DANGER))
        threading.Thread(target=load, daemon=True).start()

    # ── Inference ─────────────────────────────────────────────────────────────

    def _infer(self, inp: np.ndarray) -> np.ndarray:
        """Run model inference. TF imported once at module level — no per-call overhead."""
        if self.use_tflite:
            self.interpreter.set_tensor(self.input_idx, inp)
            self.interpreter.invoke()
            out = self.interpreter.get_tensor(self.output_idx)[0]
            if self.tflite_is_logits:
                out = tf.nn.softmax(out).numpy()
            return out
        else:
            logits = self.predict_fn(tf.constant(inp))
            return logits[0].numpy()

    # ── Camera ────────────────────────────────────────────────────────────────

    def _start_camera(self):
        if not self.model_loaded:
            self.status_dot.configure(text="⬤  Model not ready yet", text_color=WARNING)
            return
        self.cap = cv2.VideoCapture(self.cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            self.status_dot.configure(
                text=f"⬤  Camera {self.cam_index} not found",
                text_color=DANGER)
            return
        self.camera_running = True
        self._frame_n       = 0
        self._last_result   = None
        self._last_probs    = None
        self._last_bbox     = None
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.cam_selector.configure(state="disabled")
        self.status_dot.configure(text="⬤  Camera Running", text_color=SUCCESS)
        threading.Thread(target=self._capture_loop,   daemon=True).start()
        threading.Thread(target=self._inference_loop, daemon=True).start()

    def _stop_camera(self):
        self.camera_running = False
        time.sleep(0.25)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.cam_selector.configure(state="normal")
        self.status_dot.configure(text="⬤  Camera Stopped", text_color=TEXT_MUTED)
        self._show_placeholder()
        self.pred_buffer.clear()
        self.pred_label.configure(text="—", text_color=TEXT_MUTED)
        self.conf_label.configure(text="0%", text_color=SUCCESS)
        self.conf_bar.set(0)
        self.smooth_label.configure(text="—", text_color=TEXT_MUTED)
        self.fps_label.configure(text="FPS: —")
        self._ui_update_pending = False
        self._hold_letter       = ""
        self._hold_progress     = 0.0

    def _capture_loop(self):
        while self.camera_running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            if self.cam_index == 0:
                frame = cv2.flip(frame, 1)
            if not self.frame_queue.full():
                self.frame_queue.put(frame.copy())

    def _inference_loop(self):
        while self.camera_running:
            try:
                frame = self.frame_queue.get(timeout=0.05)
                while not self.frame_queue.empty():
                    frame = self.frame_queue.get_nowait()
            except queue.Empty:
                continue

            self._frame_n += 1
            n = self._frame_n
            h, w = frame.shape[:2]
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if n % MP_EVERY_N == 0:
                self._last_result = self.hands.process(rgb)
            result = self._last_result

            pred_label = ""
            confidence = 0.0
            now = time.time()

            if result and result.multi_hand_landmarks:
                # ── Draw landmarks for ALL detected hands ──────────────────
                if n % DRAW_EVERY_N == 0:
                    for hl in result.multi_hand_landmarks:
                        self.mp_draw.draw_landmarks(
                            frame, hl, self.mp_hands.HAND_CONNECTIONS,
                            self.mp_draw.DrawingSpec(
                                color=(79,156,249), thickness=2, circle_radius=3),
                            self.mp_draw.DrawingSpec(
                                color=(124,58,237), thickness=2))

                # ── Compute UNION bounding box across all detected hands ───
                # This lets the model see both hands for two-handed signs
                if n % MP_EVERY_N == 0:
                    all_xs, all_ys = [], []
                    for hl in result.multi_hand_landmarks:
                        all_xs.extend([lm.x for lm in hl.landmark])
                        all_ys.extend([lm.y for lm in hl.landmark])
                    x1 = max(0, int((min(all_xs) - ROI_PAD) * w))
                    y1 = max(0, int((min(all_ys) - ROI_PAD) * h))
                    x2 = min(w, int((max(all_xs) + ROI_PAD) * w))
                    y2 = min(h, int((max(all_ys) + ROI_PAD) * h))
                    self._last_bbox = (x1, y1, x2, y2)
                else:
                    if self._last_bbox is None:
                        # skip until we have a bbox
                        self.current_pred  = pred_label
                        self.current_conf  = confidence
                        self.smoothed_pred = self._get_smoothed()
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pre = Image.fromarray(frame_rgb).resize(
                            (DISP_W, DISP_H), Image.NEAREST)
                        if not self._ui_update_pending:
                            self._ui_update_pending = True
                            self.after(0, self._do_ui_update, pre)
                        continue
                    x1, y1, x2, y2 = self._last_bbox

                num_hands = len(result.multi_hand_landmarks)
                hand_label = f"{num_hands} hand{'s' if num_hands > 1 else ''}"

                if x2 > x1 and y2 > y1:
                    roi = rgb[y1:y2, x1:x2]
                    self._inp_buf[0] = _roi_to_input(roi)

                    if n % INFER_EVERY_N == 0 or self._last_probs is None:
                        probs = self._infer(self._inp_buf)
                        self._last_probs = probs
                    else:
                        probs = self._last_probs

                    idx        = int(np.argmax(probs))
                    confidence = float(probs[idx])

                    if confidence >= CONF_THRESH:
                        pred_label = self.idx2label[idx]
                        self.pred_buffer.append(pred_label)

                    bc = (79,156,249) if confidence >= CONF_THRESH else (80,80,100)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), bc, 2)
                    cv2.rectangle(frame, (x1,y1-28), (x2,y1), bc, -1)
                    cv2.putText(frame,
                                f"{pred_label}  {confidence*100:.0f}%  [{hand_label}]",
                                (x1+4, y1-7), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (255,255,255), 2)

                smoothed    = self._get_smoothed()
                in_cooldown = (now - self._last_capture_time) < AUTO_COOLDOWN

                if self.auto_mode and smoothed and not in_cooldown:
                    if smoothed == self._hold_letter:
                        elapsed  = now - self._hold_start
                        hold_dur = self.hold_slider.get()
                        self._hold_progress = min(elapsed/hold_dur, 1.0)
                        if self._hold_progress >= 1.0:
                            self._last_capture_time = now
                            self._hold_letter       = ""
                            self._hold_start        = 0.0
                            self._hold_progress     = 0.0
                            self._just_captured     = True
                            cap_letter = smoothed
                            self.after(0, lambda l=cap_letter: self._auto_add(l))
                        else:
                            arc_cx = (x1+x2)//2
                            arc_cy = max(40, y1-45)
                            _draw_arc(frame, arc_cx, arc_cy, 28,
                                      self._hold_progress, smoothed)
                    else:
                        self._hold_letter   = smoothed
                        self._hold_start    = now
                        self._hold_progress = 0.0
                else:
                    self._hold_letter   = ""
                    self._hold_progress = 0.0

                if in_cooldown and self.auto_mode:
                    rem = AUTO_COOLDOWN - (now - self._last_capture_time)
                    cv2.putText(frame, f"next in {rem:.1f}s",
                                (8, h-10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (100,200,100), 1)

                if self._just_captured:
                    cv2.rectangle(frame, (0,0), (w-1,h-1), (34,197,94), 5)
                    self._just_captured = False

            else:
                self.pred_buffer.clear()
                self._hold_letter   = ""
                self._hold_progress = 0.0
                self._last_probs    = None
                self._last_bbox     = None

            self.current_pred  = pred_label
            self.current_conf  = confidence
            self.smoothed_pred = self._get_smoothed()

            self.frame_count += 1
            elapsed = now - self.fps_time
            if elapsed >= 1.0:
                fps = self.frame_count / elapsed
                self.frame_count = 0
                self.fps_time    = time.time()
                self.after(0, lambda f=fps: self.fps_label.configure(
                    text=f"FPS: {f:.0f}"))

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pre = Image.fromarray(frame_rgb).resize(
                (DISP_W, DISP_H), Image.NEAREST)

            if not self._ui_update_pending:
                self._ui_update_pending = True
                self.after(0, self._do_ui_update, pre)

    def _get_smoothed(self) -> str:
        if len(self.pred_buffer) >= SMOOTH_FRAMES // 2:
            counts = Counter(self.pred_buffer)
            top, cnt = counts.most_common(1)[0]
            if cnt >= SMOOTH_FRAMES // 2:
                return top
        return ""

    # ── UI update ─────────────────────────────────────────────────────────────

    def _do_ui_update(self, pre: Image.Image):
        try:
            ctk_img = ImageTk.PhotoImage(pre)
            self.cam_label.configure(image=ctk_img, text="")
            self.cam_label.image = ctk_img
        except Exception:
            pass

        if self.current_pred:
            self.pred_label.configure(text=self.current_pred, text_color=ACCENT)
        else:
            self.pred_label.configure(text="—", text_color=TEXT_MUTED)

        conf_pct = self.current_conf * 100
        self.conf_label.configure(text=f"{conf_pct:.0f}%")
        self.conf_bar.set(min(self.current_conf, 1.0))
        color = SUCCESS if conf_pct >= 80 else WARNING if conf_pct >= 60 else DANGER
        self.conf_label.configure(text_color=color)
        self.conf_bar.configure(progress_color=color)

        if self.smoothed_pred:
            self.smooth_label.configure(text=self.smoothed_pred, text_color=ACCENT2)
        else:
            self.smooth_label.configure(text="—", text_color=TEXT_MUTED)

        self._ui_update_pending = False

    # ── Text actions ──────────────────────────────────────────────────────────

    def _auto_add(self, letter: str):
        self.current_text += letter
        self._refresh_text()
        self._add_to_history(letter)
        self._update_suggestions()

    def _add_letter(self):
        letter = self.smoothed_pred or self.current_pred
        if not letter:
            return
        self.current_text += letter
        self._refresh_text()
        self._add_to_history(letter)
        self._update_suggestions()

    def _add_space(self):
        self.current_text += " "
        self._refresh_text()
        self._update_suggestions()

    def _backspace(self):
        if self.current_text:
            self.current_text = self.current_text[:-1]
            self._refresh_text()
            self._update_suggestions()

    def _clear_text(self):
        self.current_text = ""
        self._refresh_text()
        self._update_suggestions()

    def _refresh_text(self):
        self.text_display.configure(state="normal")
        self.text_display.delete("1.0", "end")
        self.text_display.insert("1.0", self.current_text)
        self.text_display.configure(state="disabled")

    def _speak_text(self):
        text = self.current_text.strip()
        if not text:
            return
        threading.Thread(target=_speak_in_thread, args=(text,), daemon=True).start()

    # ── History ───────────────────────────────────────────────────────────────

    def _add_to_history(self, letter: str):
        self.history.append(letter)
        if len(self.history) > HISTORY_MAX:
            self.history.pop(0)
        self._render_history()

    def _render_history(self):
        for w in self.history_frame.winfo_children():
            w.destroy()
        if not self.history:
            ctk.CTkLabel(self.history_frame, text="No gestures yet",
                         font=ctk.CTkFont(size=11),
                         text_color=TEXT_MUTED).pack(side="left")
            return
        for i, letter in enumerate(self.history):
            color = ACCENT if i == len(self.history)-1 else TEXT_MUTED
            f = ctk.CTkFrame(self.history_frame, fg_color=BG_CARD2,
                              corner_radius=8, width=36, height=36)
            f.pack(side="left", padx=2)
            f.pack_propagate(False)
            ctk.CTkLabel(f, text=letter,
                         font=ctk.CTkFont(size=14, weight="bold"),
                         text_color=color).pack(expand=True)
            if i < len(self.history)-1:
                ctk.CTkLabel(self.history_frame, text="→",
                             font=ctk.CTkFont(size=10),
                             text_color=TEXT_DIM).pack(side="left")

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def on_closing(self):
        self.camera_running = False
        time.sleep(0.2)
        if self.cap:
            self.cap.release()
        self.hands.close()
        self.destroy()


if __name__ == "__main__":
    app = GestureApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()