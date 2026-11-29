"""Generate the logo and SYNTHETIC sample vehicle illustrations for demo mode.

The sample images are drawn programmatically (no third-party photos), so they
are free to redistribute. Each one has hand-placed damage marks, and their box
positions are written to assets/sample_images/demo_annotations.json so DEMO
MODE shows boxes on the drawn damage. These are NOT model predictions.

Usage:  python scripts/generate_sample_assets.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PATHS  # noqa: E402

W, H = 1280, 800
BODY = (156, 98, 40)        # BGR: steel blue
BODY_DARK = (120, 72, 26)
GLASS = (92, 72, 52)
GLASS_HI = (150, 128, 108)
TYRE = (38, 38, 40)
RIM = (180, 182, 186)


def background(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    top, bottom = np.array([246, 240, 232], float), np.array([206, 200, 194], float)
    t = np.linspace(0, 1, H)[:, None, None]
    img = (top * (1 - t) + bottom * t).repeat(W, axis=1).astype(np.float32)
    img[int(H * 0.78):] = img[int(H * 0.78):] * 0.92  # floor
    img += rng.normal(0, 2.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def shadow(img, center, axes):
    overlay = img.copy()
    cv2.ellipse(overlay, center, axes, 0, 0, 360, (90, 90, 90), -1)
    overlay = cv2.GaussianBlur(overlay, (0, 0), 18)
    return cv2.addWeighted(overlay, 0.55, img, 0.45, 0)


def wheel(img, c, r):
    cv2.circle(img, c, r, TYRE, -1, cv2.LINE_AA)
    cv2.circle(img, c, int(r * 0.55), RIM, -1, cv2.LINE_AA)
    for a in range(0, 360, 72):
        x = int(c[0] + np.cos(np.radians(a)) * r * 0.5)
        y = int(c[1] + np.sin(np.radians(a)) * r * 0.5)
        cv2.line(img, c, (x, y), (140, 142, 146), 6, cv2.LINE_AA)
    cv2.circle(img, c, int(r * 0.15), (90, 90, 95), -1, cv2.LINE_AA)


def label(img, text="SYNTHETIC ILLUSTRATION - SAMPLE IMAGE"):
    cv2.putText(img, text, (24, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 110, 110), 1, cv2.LINE_AA)


# ----------------------------------------------------------------- damage marks
def scratch(img, box, rng, color=(225, 228, 232)):
    x1, y1, x2, y2 = box
    for _ in range(7):
        pts = []
        x, y = x1 + rng.uniform(0, 0.2) * (x2 - x1), rng.uniform(y1, y2)
        while x < x2:
            pts.append((int(x), int(np.clip(y, y1, y2))))
            x += rng.uniform(15, 40)
            y += rng.uniform(-6, 6)
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, int(rng.integers(1, 3)), cv2.LINE_AA)


def dent(img, box):
    x1, y1, x2, y2 = box
    c = ((x1 + x2) // 2, (y1 + y2) // 2)
    ax = ((x2 - x1) // 2, (y2 - y1) // 2)
    mask = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(mask, c, ax, 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(ax) / 3)[..., None]
    img[:] = np.clip(img * (1 - 0.45 * mask), 0, 255).astype(np.uint8)
    cv2.ellipse(img, (c[0] - ax[0] // 4, c[1] - ax[1] // 4), (ax[0] // 3, ax[1] // 5), -20, 180, 330, (210, 190, 170), 2, cv2.LINE_AA)


def cracks(img, center, radius, rng, color=(235, 235, 235), rings=True):
    for a in np.linspace(0, 2 * np.pi, 11, endpoint=False) + rng.uniform(0, 0.3):
        r = radius * rng.uniform(0.6, 1.0)
        pts = [center]
        for k in range(1, 5):
            rr = r * k / 4
            pts.append((int(center[0] + np.cos(a + rng.uniform(-.12, .12)) * rr), int(center[1] + np.sin(a + rng.uniform(-.12, .12)) * rr)))
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2, cv2.LINE_AA)
    if rings:
        for rr in (radius * 0.35, radius * 0.7):
            cv2.circle(img, center, int(rr), color, 1, cv2.LINE_AA)
    cv2.circle(img, center, 6, (60, 60, 60), -1, cv2.LINE_AA)


def paint_damage(img, box, rng):
    x1, y1, x2, y2 = box
    for _ in range(9):
        c = (int(rng.uniform(x1 + 10, x2 - 10)), int(rng.uniform(y1 + 8, y2 - 8)))
        ax = (int(rng.uniform(8, (x2 - x1) / 4)), int(rng.uniform(5, (y2 - y1) / 4)))
        cv2.ellipse(img, c, ax, rng.uniform(0, 180), 0, 360, (186, 190, 196), -1, cv2.LINE_AA)


def bumper_damage(img, box, rng):
    x1, y1, x2, y2 = box
    pts = np.array([(x1, y1 + 10), (x1 + (x2 - x1) * .3, y1), ((x1 + x2) // 2, y1 + (y2 - y1) * .45),
                    (x2 - (x2 - x1) * .25, y1 + 6), (x2, y1 + 18), (x2 - 10, y2), (x1 + 12, y2 - 4)], np.int32)
    cv2.fillPoly(img, [pts], (70, 66, 64), cv2.LINE_AA)
    scratch(img, (x1 + 5, y1 + 5, x2 - 5, y2 - 5), rng, (150, 150, 155))
    cv2.polylines(img, [pts], True, (30, 30, 30), 2, cv2.LINE_AA)


# ----------------------------------------------------------------- vehicles
def side_view(seed: int, glass_damage: bool, undamaged: bool = False) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    img = shadow(background(seed), (640, 668), (520, 40))
    body = np.array([(150, 470), (170, 440), (330, 425), (455, 300), (820, 296), (965, 420), (1100, 440), (1135, 480),
                     (1130, 610), (150, 610)], np.int32)
    cv2.fillPoly(img, [body], BODY, cv2.LINE_AA)
    cv2.line(img, (155, 520), (1130, 520), BODY_DARK, 3, cv2.LINE_AA)
    win1 = np.array([(370, 425), (470, 318), (630, 316), (630, 425)], np.int32)
    win2 = np.array([(650, 425), (650, 316), (805, 316), (920, 425)], np.int32)
    for win in (win1, win2):
        cv2.fillPoly(img, [win], GLASS, cv2.LINE_AA)
    cv2.line(img, (490, 330), (560, 330), GLASS_HI, 3, cv2.LINE_AA)
    for x in (640, 935):
        cv2.line(img, (x, 425), (x, 605), BODY_DARK, 2, cv2.LINE_AA)
    cv2.line(img, (360, 425), (360, 605), BODY_DARK, 2, cv2.LINE_AA)
    for x in (560, 850):
        cv2.rectangle(img, (x, 455), (x + 50, 465), (200, 200, 205), -1, cv2.LINE_AA)
    cv2.ellipse(img, (1110, 465), (22, 16), 0, 0, 360, (150, 230, 250), -1, cv2.LINE_AA)
    cv2.rectangle(img, (150, 455), (172, 490), (40, 40, 200), -1)
    for cx in (330, 960):
        cv2.circle(img, (cx, 610), 98, (60, 60, 64), -1, cv2.LINE_AA)  # arch
        wheel(img, (cx, 615), 84)
    anns = []
    if undamaged:
        pass
    elif glass_damage:
        cracks(img, (720, 370), 80, rng)
        anns.append(("Broken Glass", (650, 316, 805, 425)))
        dent(img, (980, 450, 1090, 560))
        anns.append(("Dent", (975, 445, 1095, 565)))
    else:
        scratch(img, (420, 470, 760, 540), rng)
        anns.append(("Scratch", (410, 462, 770, 548)))
        dent(img, (690, 520, 830, 600))
        anns.append(("Dent", (685, 515, 835, 603)))
        paint_damage(img, (190, 450, 320, 520), rng)
        anns.append(("Paint Damage", (185, 445, 325, 525)))
    label(img)
    return img, [{"class_name": c, "bbox_norm": [b[0] / W, b[1] / H, b[2] / W, b[3] / H]} for c, b in anns]


def front_or_rear(seed: int, rear: bool) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(seed)
    img = shadow(background(seed), (640, 668), (420, 36))
    for x in (330, 950):
        cv2.rectangle(img, (x - 45, 560), (x + 45, 670), TYRE, -1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([(290, 400), (330, 370), (950, 370), (990, 400), (990, 600), (290, 600)], np.int32)], BODY, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([(380, 370), (460, 230), (820, 230), (900, 370)], np.int32)], BODY_DARK, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([(405, 362), (478, 245), (802, 245), (875, 362)], np.int32)], GLASS, cv2.LINE_AA)
    cv2.line(img, (500, 262), (600, 262), GLASS_HI, 3, cv2.LINE_AA)
    lamp = (60, 60, 210) if rear else (160, 232, 250)
    lamps = [(380, 445), (900, 445)]
    for c in lamps:
        cv2.ellipse(img, c, (70, 28), 0, 0, 360, lamp, -1, cv2.LINE_AA)
        cv2.ellipse(img, c, (70, 28), 0, 0, 360, (40, 40, 40), 2, cv2.LINE_AA)
    if rear:
        cv2.rectangle(img, (560, 430), (720, 470), (200, 200, 200), -1)
        cv2.putText(img, "SAMPLE", (585, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (520, 420), (760, 490), (45, 45, 48), -1, cv2.LINE_AA)
        for y in range(430, 490, 12):
            cv2.line(img, (528, y), (752, y), (90, 90, 95), 2)
    cv2.rectangle(img, (280, 540), (1000, 625), (64, 64, 68), -1, cv2.LINE_AA)
    cv2.rectangle(img, (280, 540), (1000, 625), (30, 30, 30), 2, cv2.LINE_AA)
    anns = []
    if rear:
        bumper_damage(img, (700, 545, 960, 622), rng)
        anns.append(("Bumper Damage", (695, 540, 965, 627)))
        scratch(img, (330, 490, 560, 535), rng)
        anns.append(("Scratch", (325, 485, 565, 540)))
    else:
        cracks(img, (900, 445), 60, rng, (250, 250, 250), rings=False)
        anns.append(("Broken Headlight", (825, 412, 975, 478)))
        bumper_damage(img, (300, 545, 560, 622), rng)
        anns.append(("Bumper Damage", (295, 540, 565, 627)))
        cracks(img, (560, 300), 45, rng)
        anns.append(("Crack", (510, 252, 610, 348)))
    label(img)
    return img, [{"class_name": c, "bbox_norm": [b[0] / W, b[1] / H, b[2] / W, b[3] / H]} for c, b in anns]


def make_logo(path: Path, size: int = 256) -> None:
    img = np.zeros((size, size, 4), np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 2 - 4, (69, 37, 11, 255), -1, cv2.LINE_AA)
    s = size / 256
    shield = np.array([(128, 46), (196, 72), (190, 150), (128, 212), (66, 150), (60, 72)]) * s
    cv2.fillPoly(img, [shield.astype(np.int32)], (216, 111, 29, 255), cv2.LINE_AA)
    car = np.array([(84, 150), (92, 128), (108, 124), (122, 106), (150, 106), (166, 124), (178, 128), (176, 150)]) * s
    cv2.fillPoly(img, [car.astype(np.int32)], (255, 255, 255, 255), cv2.LINE_AA)
    for cx in (104, 156):
        cv2.circle(img, (int(cx * s), int(152 * s)), int(11 * s), (69, 37, 11, 255), -1, cv2.LINE_AA)
    cv2.polylines(img, [(np.array([(100, 92), (118, 80)]) * s).astype(np.int32)], False, (255, 255, 255, 255), max(2, int(5 * s)), cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def main() -> None:
    PATHS.sample_images.mkdir(parents=True, exist_ok=True)
    make_logo(PATHS.logo)
    make_logo(PATHS.logo.parent / "favicon.png", 64)
    samples = {
        "sample_side_scratch_dent.jpg": side_view(11, glass_damage=False),
        "sample_side_glass_dent.jpg": side_view(23, glass_damage=True),
        "sample_front_headlight_bumper.jpg": front_or_rear(37, rear=False),
        "sample_rear_bumper_scratch.jpg": front_or_rear(41, rear=True),
        "sample_side_no_damage.jpg": side_view(53, glass_damage=False, undamaged=True),
    }
    annotations = {}
    for name, (img, anns) in samples.items():
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        data = buf.tobytes()
        (PATHS.sample_images / name).write_bytes(data)
        annotations[hashlib.sha256(data).hexdigest()] = anns
        print(f"wrote {name} ({len(anns)} demo damage marks)")
    (PATHS.sample_images / "demo_annotations.json").write_text(json.dumps(annotations, indent=2), encoding="utf-8")
    print("wrote demo_annotations.json and logo")


if __name__ == "__main__":
    main()
