"""Етап 5: розрізає малюнок на аркуші A4 з нахлестом для склеювання."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from full_size import DPI, dots, draw_area

A4 = (21.0, 29.7)        # см
SIDE, TOP, BOTTOM = 1.0, 1.4, 1.0   # поля: принтер не друкує до самого краю
OVERLAP = 1.0            # нахлест, см
SQUARE = 5.0             # контрольний квадрат, см
MARK = (230, 0, 120)     # яскравий колір службових ліній: не сплутати зі швами
FONTS = ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf")


def font(size_cm):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, dots(size_cm))
        except OSError:
            pass
    raise SystemExit("Не знайшов шрифт із українськими літерами (DejaVu Sans або Arial).")


def plan(width, height):
    """Вибирає, як покласти папір, щоб аркушів було найменше."""
    options = []
    for paper in (A4, A4[::-1]):
        area = (paper[0] - 2 * SIDE, paper[1] - TOP - BOTTOM)
        # 0.01 см запасу, щоб через округлення не з'явився порожній аркуш
        cols, rows = (max(1, math.ceil((full - OVERLAP - 0.01) / (part - OVERLAP)))
                      for full, part in zip((width, height), area))
        options.append((cols * rows, paper, area, cols, rows))
    return min(options, key=lambda o: o[0])[1:]


def position_name(row, col, rows, cols):
    """Ліво-верх, центр-низ... Якщо аркушів багато - ще й точний номер ряду."""
    def word(i, n, first, middle, last):
        return "" if n == 1 else first if i == 0 else last if i == n - 1 else middle
    words = [word(col, cols, "ліво", "центр", "право"), word(row, rows, "верх", "середина", "низ")]
    name = "-".join(w for w in words if w)
    return f"{name}  (ряд {row + 1}, стовпчик {col + 1})" if name else "увесь малюнок"


def dashed(draw, start, end, color, width=3, dash=0.25):
    (x0, y0), (x1, y1) = start, end
    length = max(abs(x1 - x0), abs(y1 - y0))
    step = dots(dash)
    for a in range(0, length, 2 * step):
        b = min(a + step, length)
        draw.line([(x0 + (x1 - x0) * a / length, y0 + (y1 - y0) * a / length),
                   (x0 + (x1 - x0) * b / length, y0 + (y1 - y0) * b / length)], fill=color, width=width)


def control_square(draw, x, y, solid):
    """Квадрат 50 x 50 мм рівно по зовнішньому краю лінії."""
    side = dots(SQUARE)
    if not solid:   # поверх малюнка: біла підкладка, щоб було видно і на чорному
        draw.rectangle([x, y, x + side - 1, y + side - 1], outline="white", width=5)
    draw.rectangle([x, y, x + side - 1, y + side - 1], outline=MARK, width=3)
    text, f = "50 × 50 мм", font(0.32)
    box = draw.textbbox((x + dots(0.2), y + dots(0.2)), text, font=f)
    draw.rectangle([box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6], fill="white")
    draw.text((x + dots(0.2), y + dots(0.2)), text, font=f, fill=MARK)


def make_sheets(figures, width, height):
    """По черзі видає (номер, усього, назва місця, картинка аркуша)."""
    paper, area, cols, rows = plan(width, height)
    left, top = dots(SIDE), dots(TOP)
    for index in range(rows * cols):
        row, col = divmod(index, cols)
        x, y = col * (area[0] - OVERLAP), row * (area[1] - OVERLAP)
        w, h = min(area[0], width - x), min(area[1], height - y)
        page = Image.new("RGB", (dots(paper[0]), dots(paper[1])), "white")
        page.paste(Image.fromarray(draw_area(figures, x, y, w, h)), (left, top))
        draw = ImageDraw.Draw(page)
        right, bottom = left + dots(w), top + dots(h)

        # Лінії нахлесту: сюди кладеться край наступного аркуша
        note = font(0.28)
        if col < cols - 1:
            line = left + dots(area[0] - OVERLAP)
            draw.line([(line, top), (line, bottom)], fill="white", width=5)
            dashed(draw, (line, top), (line, bottom), MARK)
        if row < rows - 1:
            line = top + dots(area[1] - OVERLAP)
            draw.line([(left, line), (right, line)], fill="white", width=5)
            dashed(draw, (left, line), (right, line), MARK)
        hints = []
        if col < cols - 1:
            hints.append(f"праворуч - аркуш {index + 2}")
        if row < rows - 1:
            hints.append(f"знизу - аркуш {index + 1 + cols}")
        if hints:
            draw.text((left, page.height - dots(0.8)),
                      "По рожевому пунктиру приклеїти:  " + ",  ".join(hints), font=note, fill=MARK)

        name = position_name(row, col, rows, cols)
        draw.text((left, dots(0.65)), f"Аркуш {index + 1} з {rows * cols}:  {name}",
                  font=font(0.42), fill="black")

        # Маленька карта: де цей аркуш у цілому малюнку
        cell = min(dots(0.7) / rows, dots(4) / cols)
        mx, my = page.width - left - cell * cols, dots(0.5)
        for r in range(rows):
            for c in range(cols):
                draw.rectangle([mx + c * cell, my + r * cell, mx + (c + 1) * cell, my + (r + 1) * cell],
                               outline="black", fill=MARK if (r, c) == (row, col) else "white")

        # Контрольний квадрат: на чистому папері, якщо є місце, інакше поверх малюнка
        room = dots(SQUARE + 0.4)
        if page.width - left - right >= room:
            control_square(draw, right + dots(0.4), top + dots(0.4), True)
        elif page.height - dots(BOTTOM) - bottom >= room:
            control_square(draw, left, bottom + dots(0.4), True)
        else:
            control_square(draw, left + dots(0.5), top + dots(0.5), False)
        yield index + 1, rows * cols, name, page
