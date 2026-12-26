"""Малює тестову картинку romashky.jpg (прямокутну, 1600 x 1200)."""
import math

from PIL import Image, ImageDraw

S = 2  # малюємо вдвічі більше, потім зменшуємо, щоб краї були гладкі
W, H = 1600, 1200
img = Image.new("RGB", (W * S, H * S), (120, 185, 225))
d = ImageDraw.Draw(img)

GREEN, LEAF = (60, 130, 70), (125, 175, 75)
WHITE, YELLOW, ORANGE = (250, 247, 235), (245, 190, 40), (215, 125, 35)


def oval(cx, cy, length, width, angle, color):
    """Овал, повернутий на кут angle (у градусах)."""
    a = math.radians(angle)
    pts = []
    for i in range(120):
        t = 2 * math.pi * i / 120
        x, y = length / 2 * math.cos(t), width / 2 * math.sin(t)
        pts.append(((cx + x * math.cos(a) - y * math.sin(a)) * S,
                    (cy + x * math.sin(a) + y * math.cos(a)) * S))
    d.polygon(pts, fill=color)


def circle(cx, cy, r, color):
    d.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill=color)


def daisy(cx, cy, r, petals=10):
    for i in range(petals):
        angle = 360 * i / petals
        a = math.radians(angle)
        oval(cx + 0.62 * r * math.cos(a), cy + 0.62 * r * math.sin(a),
             0.76 * r, 0.32 * r, angle, WHITE)
    circle(cx, cy, 0.30 * r, ORANGE)
    circle(cx, cy, 0.22 * r, YELLOW)


d.rectangle([0, 1040 * S, W * S, H * S], fill=GREEN)
for x, y in ((590, 420), (1010, 520), (760, 850)):
    d.line([x * S, y * S, (x + 20) * S, H * S], fill=GREEN, width=30 * S)
for x, y, a in ((500, 900, 35), (1130, 880, -35), (1000, 1000, 30), (210, 960, -40), (1420, 960, 40)):
    oval(x, y, 240, 85, a, LEAF)
daisy(590, 360, 250)
daisy(1030, 480, 220)
daisy(760, 830, 190)

img.resize((W, H), Image.LANCZOS).save("romashky.jpg", quality=95)
print("Готово: romashky.jpg", (W, H))
