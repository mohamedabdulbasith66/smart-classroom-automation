import sys
import os
import math
import time

import cv2
import numpy as np
from ultralytics import YOLO

from PySide6.QtCore import Qt, QTimer, QThread, Signal, QPointF, QRectF
from PySide6.QtGui import (
    QImage, QPixmap, QPainter, QColor, QPen, QBrush,
    QRadialGradient, QLinearGradient
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QFrame, QPushButton,
    QSlider, QVBoxLayout, QHBoxLayout, QSizePolicy, QFileDialog, QMessageBox
)

# ==========================================
# CONFIGURATION  (change these values)
# ==========================================
MODEL_PATH = "best.pt"      # your model file, keep it in the same folder as this script
CAMERA_INDEX = 0            # 0 = default webcam
DEFAULT_CONF = 40           # starting confidence in %, adjustable with the slider
INFERENCE_SIZE = 640        # same size the model was trained with

# Which class ids count as a student.
# None = EVERY class the model detects counts as a student (recommended).
# Example: [0, 2] = only class ids 0 and 2 count.
COUNT_CLASS_IDS = None

# The class names stored inside class.pt are broken (they contain text copied
# from a Roboflow README, not real names). So by default every box is shown as
# "Student". If you learn the real meaning of the ids, write them here:
#   CLASS_LABELS = {0: "Writing", 1: "Reading", 2: "Hand raising"}
CLASS_LABELS = {}

# Live camera: switching rules (stops the fan/light from flickering)
ON_FRAMES = 3               # detections in a row needed to switch ON
OFF_DELAY_SEC = 5           # seconds with nobody detected before switching OFF
                            # (if a student comes back within this time, it keeps running)

IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.webp)"


def control_hardware(fan_on: bool, light_on: bool):
    """Hook for real hardware (Arduino / ESP32 relay). Empty for now.
    Example with pyserial:  ser.write(b"1" if fan_on else b"0")
    """
    pass


# ==========================================
# COLORS
# ==========================================
BG = "#0B1120"
CARD = "#131C2E"
BORDER = "#25324A"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
GREEN = "#22C55E"
RED = "#F87171"
AMBER = "#F59E0B"
YELLOW = "#FACC15"
BLUE = "#2563EB"


# ==========================================
# LABEL HANDLING  (reads the names saved inside the .pt file)
# ==========================================
def looks_like_real_name(name: str) -> bool:
    """A real class name is short, e.g. 'person' or 'hand-raising'.
    Long sentences, a lone '-' or README text are NOT real names."""
    n = name.strip()
    if not n or n == "-":
        return False
    if len(n) > 24 or n.count(" ") > 2:
        return False
    if "roboflow" in n.lower() or "http" in n.lower():
        return False
    return True


def build_labels(names: dict) -> dict:
    """Return {class_id: text to show on the box}."""
    labels = {}
    for cid, raw in names.items():
        if cid in CLASS_LABELS:
            labels[cid] = CLASS_LABELS[cid]
        elif looks_like_real_name(str(raw)):
            labels[cid] = str(raw).strip()
        else:
            labels[cid] = "Student"
    return labels


def names_are_broken(names: dict) -> bool:
    return any(not looks_like_real_name(str(n)) for n in names.values())


# ==========================================
# DETECTION HELPERS
# ==========================================
def detect_and_draw(model, img_bgr, conf, labels):
    """Run the model on one image. Returns (annotated_image, count, avg_conf%)."""
    results = model.predict(
        source=img_bgr, conf=conf, imgsz=INFERENCE_SIZE,
        classes=COUNT_CLASS_IDS, verbose=False
    )
    boxes = results[0].boxes
    out = img_bgr.copy()
    h, w = out.shape[:2]
    thickness = max(2, round(min(h, w) / 350))
    font_scale = max(0.5, min(h, w) / 1100)

    confs = []
    for b in boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        c = float(b.conf[0])
        cid = int(b.cls[0])
        confs.append(c)
        cv2.rectangle(out, (x1, y1), (x2, y2), (94, 197, 34), thickness)
        text = f"{labels.get(cid, 'Student')} {c * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        top = max(0, y1 - th - 10)
        cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + 10), (94, 197, 34), -1)
        cv2.putText(out, text, (x1 + 4, top + th + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)

    avg = float(np.mean(confs)) * 100 if confs else 0.0
    return out, len(boxes), avg


def bgr_to_qimage(img_bgr) -> QImage:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


# ==========================================
# CAMERA WORKER (background thread, keeps the window smooth)
# ==========================================
class CameraWorker(QThread):
    frame_ready = Signal(QImage, int, float, float)   # image, count, avg_conf, fps
    error = Signal(str)

    def __init__(self, model, labels, conf):
        super().__init__()
        self.model = model
        self.labels = labels
        self.conf = conf
        self._running = True

    def stop(self):
        self._running = False
        self.wait(3000)

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            self.error.emit("Cannot open webcam")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # always use the newest frame (no old, delayed frames)

        last = time.time()
        fps = 0.0
        while self._running:
            ok, frame = cap.read()
            if not ok:
                self.error.emit("Camera disconnected")
                time.sleep(0.5)
                continue

            out, count, avg = detect_and_draw(self.model, frame, self.conf, self.labels)

            now = time.time()
            dt = now - last
            last = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            self.frame_ready.emit(bgr_to_qimage(out), count, avg, fps)

        cap.release()


# ==========================================
# FAN WIDGET
# ==========================================
class FanWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.angle = 0.0
        self.speed = 0.0
        self.is_on = False
        self.setFixedSize(170, 170)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    def set_on(self, on: bool):
        self.is_on = on

    def _tick(self):
        target = 16.0 if self.is_on else 0.0
        self.speed += (target - self.speed) * 0.06
        if abs(self.speed) < 0.05:
            self.speed = 0.0
        self.angle = (self.angle + self.speed) % 360
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(self.width() / 2, self.height() / 2)

        accent = QColor(GREEN) if self.is_on else QColor("#64748B")

        p.setPen(QPen(QColor(BORDER), 4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0, 0), 80, 80)

        if self.is_on:
            g = QRadialGradient(0, 0, 80)
            g.setColorAt(0.0, QColor(34, 197, 94, 50))
            g.setColorAt(1.0, QColor(34, 197, 94, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawEllipse(QPointF(0, 0), 80, 80)

        p.save()
        p.rotate(self.angle)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(4):
            p.save()
            p.rotate(i * 90)
            grad = QLinearGradient(0, 0, 0, -68)
            grad.setColorAt(0.0, accent.darker(130))
            grad.setColorAt(1.0, accent)
            p.setBrush(QBrush(grad))
            p.drawRoundedRect(QRectF(-14, -68, 28, 62), 14, 14)
            p.restore()
        p.restore()

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#E2E8F0")))
        p.drawEllipse(QPointF(0, 0), 13, 13)
        p.setBrush(QBrush(QColor("#475569")))
        p.drawEllipse(QPointF(0, 0), 5, 5)
        p.end()


# ==========================================
# LIGHT WIDGET
# ==========================================
class LightWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.is_on = False
        self.setFixedSize(170, 170)

    def set_on(self, on: bool):
        self.is_on = on
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx = self.width() / 2

        p.setPen(QPen(QColor("#475569"), 3))
        p.drawLine(QPointF(cx, 0), QPointF(cx, 34))

        bulb_center = QPointF(cx, 92)

        if self.is_on:
            g = QRadialGradient(bulb_center, 85)
            g.setColorAt(0.0, QColor(250, 204, 21, 140))
            g.setColorAt(0.5, QColor(250, 204, 21, 45))
            g.setColorAt(1.0, QColor(250, 204, 21, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawEllipse(bulb_center, 85, 85)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor("#64748B")))
        p.drawRoundedRect(QRectF(cx - 15, 32, 30, 22), 4, 4)
        p.setBrush(QBrush(QColor("#475569")))
        p.drawRect(QRectF(cx - 15, 44, 30, 3))

        bulb = QRadialGradient(QPointF(cx - 8, 76), 48)
        if self.is_on:
            bulb.setColorAt(0.0, QColor("#FEF9C3"))
            bulb.setColorAt(1.0, QColor(YELLOW))
            outline = QColor("#FDE68A")
        else:
            bulb.setColorAt(0.0, QColor("#475569"))
            bulb.setColorAt(1.0, QColor("#334155"))
            outline = QColor("#475569")
        p.setPen(QPen(outline, 2))
        p.setBrush(QBrush(bulb))
        p.drawEllipse(bulb_center, 36, 38)

        p.setPen(QPen(QColor("#F59E0B") if self.is_on else QColor("#64748B"), 2))
        p.drawLine(QPointF(cx - 8, 98), QPointF(cx - 4, 84))
        p.drawLine(QPointF(cx - 4, 84), QPointF(cx + 4, 98))
        p.drawLine(QPointF(cx + 4, 98), QPointF(cx + 8, 84))
        p.end()


# ==========================================
# APPLIANCE CARD
# ==========================================
class ApplianceCard(QFrame):
    def __init__(self, title: str, visual: QWidget):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(6)

        t = QLabel(title)
        t.setObjectName("cardTitle")
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)
        lay.addWidget(visual, alignment=Qt.AlignmentFlag.AlignCenter)

        self.status = QLabel()
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status)

        self.desc = QLabel()
        self.desc.setObjectName("muted")
        self.desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.desc)

        self.set_state(False, "OFF", "Waiting for input")

    def set_state(self, on: bool, status: str, desc: str):
        color = GREEN if on else MUTED
        self.status.setText(status)
        self.status.setStyleSheet(
            f"color:{color}; font-size:22px; font-weight:800; letter-spacing:1px;"
        )
        self.desc.setText(desc)


# ==========================================
# MAIN WINDOW
# ==========================================
class SmartClassroom(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Smart Classroom | AI Automation")
        self.setMinimumSize(1200, 720)
        self.setAcceptDrops(True)

        self.model = None
        self.labels = {}
        self.worker = None

        self.original = None          # loaded photo (BGR)
        self.current_path = ""
        self.last_qimage = None       # what is shown right now

        self.appliances_on = None         # None = nothing decided yet
        self.consecutive = 0
        self.last_seen = 0.0              # last moment a student was seen
        self.last_count = 0

        # Checks the "nobody for 5 seconds" rule 5 times a second,
        # even if the camera stops sending frames.
        self.watchdog = QTimer(self)
        self.watchdog.setInterval(200)
        self.watchdog.timeout.connect(self._check_timeout)

        self._build_ui()
        self._load_model()

    # ---------- model ----------
    def _load_model(self):
        try:
            self.model = YOLO(MODEL_PATH)
        except Exception as e:
            self.system_status.setText("● MODEL ERROR")
            self._set_pill(RED, "#2A1414")
            QMessageBox.critical(
                self, "Model error",
                f"Could not load '{MODEL_PATH}'.\n"
                f"Put the .pt file in the same folder as this script.\n\n{e}"
            )
            return

        names = self.model.names
        self.labels = build_labels(names)

        print("Classes stored inside the model file:")
        for cid, n in names.items():
            print(f"  {cid}: {n!r}  ->  shown as '{self.labels[cid]}'")
        if names_are_broken(names):
            print("NOTE: some class names look broken, so they are shown as 'Student'.")

        self.system_status.setText("● SYSTEM ONLINE")
        self._set_pill(GREEN, "#10281D")
        self.chip_model.setText(
            f"Model: {os.path.basename(MODEL_PATH)}  ({len(names)} classes)"
        )
        self.btn_open.setEnabled(True)
        self.btn_cam.setEnabled(True)

    # ---------- UI ----------
    def _build_ui(self):
        self.setStyleSheet(f"""
            QMainWindow {{ background:{BG}; }}
            QLabel {{ color:{TEXT}; font-family:'Segoe UI','Inter',Arial; }}
            QFrame#card {{
                background:{CARD}; border:1px solid {BORDER}; border-radius:18px;
            }}
            QLabel#cardTitle {{
                color:{MUTED}; font-size:12px; font-weight:700; letter-spacing:2px;
            }}
            QLabel#muted {{ color:{MUTED}; font-size:12px; }}
            QLabel#chip {{
                background:{CARD}; border:1px solid {BORDER}; border-radius:10px;
                padding:8px 14px; font-size:13px; font-weight:600;
            }}
            QPushButton {{
                background:{BLUE}; color:white; border:none; border-radius:10px;
                padding:11px 20px; font-size:14px; font-weight:700;
            }}
            QPushButton:hover {{ background:#1D4ED8; }}
            QPushButton:disabled {{ background:#1E293B; color:#64748B; }}
            QPushButton#secondary {{
                background:{CARD}; border:1px solid {BORDER}; color:{TEXT};
            }}
            QPushButton#secondary:hover {{ background:#1B2740; }}
            QSlider::groove:horizontal {{
                height:6px; background:{BORDER}; border-radius:3px;
            }}
            QSlider::sub-page:horizontal {{ background:{BLUE}; border-radius:3px; }}
            QSlider::handle:horizontal {{
                background:#F1F5F9; width:16px; height:16px;
                margin:-5px 0; border-radius:8px;
            }}
        """)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(26, 20, 26, 16)
        root.setSpacing(16)

        # header
        header = QHBoxLayout()
        tl = QVBoxLayout()
        tl.setSpacing(2)
        title = QLabel("SMART CLASSROOM")
        title.setStyleSheet("font-size:26px; font-weight:800; letter-spacing:1px;")
        sub = QLabel("AI-POWERED STUDENT DETECTION & AUTOMATION")
        sub.setStyleSheet(f"color:{MUTED}; font-size:12px; letter-spacing:2px;")
        tl.addWidget(title)
        tl.addWidget(sub)
        header.addLayout(tl)
        header.addStretch()

        self.system_status = QLabel("● LOADING MODEL...")
        self._set_pill(AMBER, "#2A2110")
        header.addWidget(self.system_status)
        root.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(20)

        # ----- LEFT: occupancy + fan + light -----
        left = QVBoxLayout()
        left.setSpacing(16)

        occ = QFrame()
        occ.setObjectName("card")
        ol = QVBoxLayout(occ)
        ol.setContentsMargins(20, 16, 20, 18)
        ol.setSpacing(4)
        ot = QLabel("CLASSROOM OCCUPANCY")
        ot.setObjectName("cardTitle")
        ol.addWidget(ot)

        row = QHBoxLayout()
        self.count_big = QLabel("0")
        self.count_big.setStyleSheet("font-size:64px; font-weight:800;")
        row.addWidget(self.count_big)
        side = QVBoxLayout()
        side.addStretch()
        self.occ_status = QLabel("NO INPUT")
        self.occ_status.setStyleSheet(f"color:{AMBER}; font-size:20px; font-weight:800;")
        self.occ_sub = QLabel("Open a photo or start the camera")
        self.occ_sub.setObjectName("muted")
        side.addWidget(self.occ_status)
        side.addWidget(self.occ_sub)
        side.addStretch()
        row.addLayout(side)
        row.addStretch()
        ol.addLayout(row)
        left.addWidget(occ)

        cards = QHBoxLayout()
        cards.setSpacing(16)
        self.fan_widget = FanWidget()
        self.light_widget = LightWidget()
        self.fan_card = ApplianceCard("FAN", self.fan_widget)
        self.light_card = ApplianceCard("LIGHT", self.light_widget)
        cards.addWidget(self.fan_card)
        cards.addWidget(self.light_card)
        left.addLayout(cards, 1)

        mode = QLabel("AUTO MODE  ·  Fan and light switch ON when a student is detected")
        mode.setObjectName("muted")
        mode.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(mode)

        # ----- RIGHT: detection view -----
        right = QVBoxLayout()
        right.setSpacing(12)

        rh = QHBoxLayout()
        rt = QLabel("DETECTION VIEW")
        rt.setStyleSheet("font-size:17px; font-weight:800; letter-spacing:2px;")
        rh.addWidget(rt)
        rh.addStretch()

        self.btn_open = QPushButton("📂  Open Photo")
        self.btn_open.clicked.connect(self.open_photo)
        self.btn_open.setEnabled(False)

        self.btn_cam = QPushButton("📷  Start Camera")
        self.btn_cam.clicked.connect(self.toggle_camera)
        self.btn_cam.setEnabled(False)

        self.btn_save = QPushButton("💾  Save")
        self.btn_save.setObjectName("secondary")
        self.btn_save.clicked.connect(self.save_result)
        self.btn_save.setEnabled(False)

        rh.addWidget(self.btn_open)
        rh.addWidget(self.btn_cam)
        rh.addWidget(self.btn_save)
        right.addLayout(rh)

        self.image_label = QLabel(
            "Click 'Open Photo' (or drag & drop an image)\nor click 'Start Camera'"
        )
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self.image_label.setMinimumSize(640, 400)
        self._style_image_label(placeholder=True)
        right.addWidget(self.image_label, 1)

        # confidence slider
        sl = QHBoxLayout()
        sl_label = QLabel("Sensitivity (confidence):")
        sl_label.setObjectName("muted")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(10, 90)
        self.slider.setValue(DEFAULT_CONF)
        self.slider.valueChanged.connect(self._on_slider)
        self.slider_value = QLabel(f"{DEFAULT_CONF}%")
        self.slider_value.setStyleSheet("font-weight:700;")
        sl.addWidget(sl_label)
        sl.addWidget(self.slider, 1)
        sl.addWidget(self.slider_value)
        right.addLayout(sl)

        chips = QHBoxLayout()
        chips.setSpacing(10)
        self.chip_people = QLabel("Students: 0")
        self.chip_conf = QLabel("Avg confidence: --")
        self.chip_src = QLabel("Source: --")
        self.chip_model = QLabel("Model: --")
        for c in (self.chip_people, self.chip_conf, self.chip_src, self.chip_model):
            c.setObjectName("chip")
            chips.addWidget(c)
        chips.addStretch()
        right.addLayout(chips)

        content.addLayout(left, 4)
        content.addLayout(right, 7)
        root.addLayout(content, 1)

        footer = QLabel("SMART CLASSROOM AUTOMATION  |  YOLO + PYTHON + OPENCV")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet("color:#64748B; font-size:11px;")
        root.addWidget(footer)

    def _style_image_label(self, placeholder: bool):
        border = f"2px dashed {BORDER}" if placeholder else f"2px solid {BORDER}"
        self.image_label.setStyleSheet(
            f"background:#020617; border:{border}; border-radius:18px;"
            f"color:{MUTED}; font-size:18px;"
        )

    def _set_pill(self, fg, bg):
        self.system_status.setStyleSheet(
            f"color:{fg}; background:{bg}; font-size:14px; font-weight:800;"
            "padding:10px 18px; border-radius:10px;"
        )

    # ---------- image display ----------
    def _show_qimage(self, img: QImage):
        self.last_qimage = img
        self.btn_save.setEnabled(True)
        self._style_image_label(placeholder=False)
        self._rescale()

    def _rescale(self):
        if self.last_qimage is None:
            return
        pix = QPixmap.fromImage(self.last_qimage).scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(pix)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    # ---------- slider ----------
    def _on_slider(self, value):
        self.slider_value.setText(f"{value}%")
        if self.worker is not None:
            self.worker.conf = value / 100.0          # live camera updates instantly
        elif self.original is not None:
            self.run_photo_detection()                # re-run on the loaded photo

    # ---------- PHOTO MODE ----------
    def open_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select classroom photo", "", IMAGE_FILTER
        )
        if path:
            self.load_photo(path)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and self.model is not None:
            self.load_photo(urls[0].toLocalFile())

    def load_photo(self, path: str):
        self.stop_camera()
        try:
            data = np.fromfile(path, dtype=np.uint8)      # works with any file path
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is None:
            QMessageBox.warning(self, "Invalid image", "Could not read this image file.")
            return
        self.original = img
        self.current_path = path
        self.run_photo_detection()

    def run_photo_detection(self):
        if self.original is None or self.model is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out, count, avg = detect_and_draw(
                self.model, self.original, self.slider.value() / 100.0, self.labels
            )
        finally:
            QApplication.restoreOverrideCursor()

        h, w = self.original.shape[:2]
        self._show_qimage(bgr_to_qimage(out))
        self.chip_people.setText(f"Students: {count}")
        self.chip_conf.setText(f"Avg confidence: {avg:.1f}%" if count else "Avg confidence: --")
        self.chip_src.setText(f"Photo: {w}x{h}")

        # a photo is a single snapshot, so decide immediately
        self._set_appliances(count > 0)
        self._update_occupancy(count)

    # ---------- CAMERA MODE ----------
    def toggle_camera(self):
        if self.worker is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self):
        if self.worker is not None or self.model is None:
            return
        self.original = None
        self.consecutive = 0
        self.last_count = 0
        self.last_seen = time.monotonic()
        self.worker = CameraWorker(
            self.model, self.labels, self.slider.value() / 100.0
        )
        self.worker.frame_ready.connect(self.on_camera_frame)
        self.worker.error.connect(self.on_camera_error)
        self.worker.start()
        self.watchdog.start()
        self.btn_cam.setText("⏹  Stop Camera")
        self.btn_cam.setStyleSheet("background:#DC2626;")
        self.btn_open.setEnabled(True)
        self.chip_src.setText("Source: Live camera")

    def stop_camera(self):
        if self.worker is None:
            return
        self.worker.stop()
        self.worker = None
        self.watchdog.stop()
        self.btn_cam.setText("📷  Start Camera")
        self.btn_cam.setStyleSheet("")
        # nobody is being watched any more, so never leave the fan/light running
        self._set_appliances(False)
        self.chip_src.setText("Camera stopped")
        self._update_occupancy(0)

    def on_camera_error(self, msg):
        self.system_status.setText(f"● {msg.upper()}")
        self._set_pill(RED, "#2A1414")

    def on_camera_frame(self, image: QImage, count: int, avg: float, fps: float):
        self._show_qimage(image)
        self.chip_people.setText(f"Students: {count}")
        self.chip_conf.setText(f"Avg confidence: {avg:.1f}%" if count else "Avg confidence: --")
        self.chip_src.setText(f"Live camera  ·  {fps:.0f} FPS")

        self.last_count = count
        if count > 0:
            # student visible: keep (or start) running and restart the 5 second timer
            self.consecutive += 1
            self.last_seen = time.monotonic()
            if not self.appliances_on and self.consecutive >= ON_FRAMES:
                self._set_appliances(True)
        else:
            self.consecutive = 0

        self._update_occupancy(count, self._countdown() if count == 0 else None)

    def _countdown(self):
        """Seconds left before switching OFF (None if the fan/light are not running)."""
        if self.appliances_on is not True:
            return None
        elapsed = time.monotonic() - self.last_seen
        return max(0, math.ceil(OFF_DELAY_SEC - elapsed))

    def _check_timeout(self):
        """Runs every 0.2 s while the camera is on: switch OFF after OFF_DELAY_SEC
        seconds without any student."""
        if self.worker is None or self.appliances_on is not True:
            return
        if time.monotonic() - self.last_seen >= OFF_DELAY_SEC:
            self._set_appliances(False)
            self._update_occupancy(0)
        elif self.last_count == 0:
            self._update_occupancy(0, self._countdown())   # live countdown on screen

    # ---------- fan & light ----------
    def _set_appliances(self, on: bool):
        if on == self.appliances_on:      # nothing changed
            return
        self.appliances_on = on
        self.fan_widget.set_on(on)
        self.light_widget.set_on(on)
        if on:
            self.fan_card.set_state(True, "FAN ON", "Student detected")
            self.light_card.set_state(True, "LIGHT ON", "Student detected")
        else:
            self.fan_card.set_state(False, "FAN OFF", "No student in class")
            self.light_card.set_state(False, "LIGHT OFF", "No student in class")
        control_hardware(fan_on=on, light_on=on)

    def _update_occupancy(self, count: int, countdown=None):
        self.count_big.setText(str(count))
        if count > 0:
            self.occ_status.setText("CLASS OCCUPIED")
            self.occ_status.setStyleSheet(f"color:{GREEN}; font-size:20px; font-weight:800;")
            self.occ_sub.setText(f"{count} student(s) detected")
        elif countdown is not None:
            self.occ_status.setText("CHECKING...")
            self.occ_status.setStyleSheet(f"color:{AMBER}; font-size:20px; font-weight:800;")
            self.occ_sub.setText(f"No one seen - switching OFF in {countdown}s")
        else:
            self.occ_status.setText("CLASS EMPTY")
            self.occ_status.setStyleSheet(f"color:{RED}; font-size:20px; font-weight:800;")
            self.occ_sub.setText("No students detected")

    # ---------- save ----------
    def save_result(self):
        if self.last_qimage is None:
            return
        base = os.path.splitext(os.path.basename(self.current_path))[0] or "result"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save result", f"{base}_detected.jpg", "JPEG (*.jpg);;PNG (*.png)"
        )
        if path:
            self.last_qimage.save(path)

    def closeEvent(self, event):
        self.stop_camera()
        self.fan_widget.timer.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SmartClassroom()
    win.showMaximized()
    sys.exit(app.exec())