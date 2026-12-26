"""Перевірка етапу 1: чи працюють бібліотеки."""
import io

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Малюємо квадрат і перевіряємо, що OpenCV знаходить його контур
img = Image.new("RGB", (200, 200), "white")
ImageDraw.Draw(img).rectangle((50, 50, 150, 150), fill="orange")
gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
mask = (gray < 250).astype(np.uint8)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
assert len(contours) == 1, "OpenCV не знайшов контур"

# Перевіряємо, що Pillow вміє зберігати PDF
pdf = io.BytesIO()
img.save(pdf, "PDF", resolution=200)
assert pdf.getvalue().startswith(b"%PDF"), "Pillow не зберіг PDF"

print("Pillow", Image.__version__, "- працює")
print("OpenCV", cv2.__version__, "- працює")
print("Усе готово до етапу 2")
