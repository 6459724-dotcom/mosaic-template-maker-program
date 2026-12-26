"""Сторінка «Заготовки»: скільки яких шматків наколоти наперед, зі зразками в натуральну величину."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from full_size import DOTS_PER_CM, dots
from sheets import A4, font

SPARE = 0.10         # запас шматків на невдалий скол
SAME_SIZE = 1.5      # в одній купці найдовший шматок не більш як у стільки разів довший за найкоротший
MAX_SAMPLE = 17      # довший зразок (см) не вміщається на аркуш, тому малюємо його меншим


def lay_flat(shapes):
    """Повертає зразок довгим боком уздовж аркуша. Видає (контури, довжина, ширина) у см."""
    points = np.concatenate(shapes)
    box = cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
    sides = [box[1] - box[0], box[2] - box[1]]
    along = max(sides, key=np.linalg.norm)
    along = along / max(np.linalg.norm(along), 1e-6)
    turned = [s @ np.array([[along[0], -along[1]], [along[1], along[0]]]) for s in shapes]
    corner = np.concatenate(turned).min(0)
    turned = [s - corner for s in turned]
    length, width = np.concatenate(turned).max(0)
    return turned, float(length), float(width)


def evenness(shapes):
    """1 - форма без виїмок, менше - з виїмками."""
    line = max(shapes, key=len).astype(np.float32)
    return cv2.contourArea(line) / max(cv2.contourArea(cv2.convexHull(line)), 1e-6)


def make_piles(rows, figures, numbers, kinds):
    """Для кожного кольору - купки шматків одного виду й близького розміру."""
    flat = {i: lay_flat(shapes) for i, (shapes, _) in zip(numbers, figures)}
    result = []
    for row in rows:
        piles, members = [], [i for i in row["members"] if i in flat]
        for kind in dict.fromkeys(kinds[i] if kinds else "Шматки" for i in members):
            same = sorted((i for i in members if not kinds or kinds[i] == kind), key=lambda i: flat[i][1])
            pile = []
            for i in same + [None]:
                if pile and (i is None or flat[i][1] > SAME_SIZE * flat[pile[0]][1]):
                    # зразок - найрівніший шматок із середини купки
                    n = len(pile)
                    best = max(pile[n // 4: n - n // 4], key=lambda k: evenness(flat[k][0]))
                    piles.append({"kind": kind, "count": len(pile), "sample": flat[best][0],
                                  "long": [flat[k][1] for k in pile], "wide": [flat[k][2] for k in pile]})
                    pile = []
                if i is not None:
                    pile.append(i)
        piles.sort(key=lambda p: (p["kind"], -max(p["long"])))
        result.append((row, piles))
    return result


def span(values):
    low, high = f"{min(values):.1f}", f"{max(values):.1f}"
    return (low if low == high else f"{low}–{high}").replace(".", ",")


def blanks_pages(groups):
    """Видає сторінки A4: під кожним кольором зразки з кількістю й розміром."""
    left, right, bottom = 1.5, A4[0] - 1.5, A4[1] - 1.3
    text, bold = font(.34), font(.46)
    page = draw = None
    y = bottom

    def new_page(first):
        nonlocal page, draw, y
        page = Image.new("RGB", (dots(A4[0]), dots(A4[1])), "white")
        draw = ImageDraw.Draw(page)
        y = 1.4
        draw.text((dots(left), dots(y)), "Заготовки" if first else "Заготовки, далі", font=font(.9), fill="black")
        y += 1.6
        if first:
            for note in ("Наколи ці шматки наперед і розклади по коробках за кольорами. Зразки в натуральну величину.",
                         "Точно повторювати контур не треба: досить схожої форми й розміру, решту підколеш на місці.",
                         "Після «+» - запас на невдалий скол. Розмір: довжина × ширина."):
                draw.text((dots(left), dots(y)), note, font=text, fill="black")
                y += .55
            y += .25

    new_page(True)
    for row, piles in groups:
        # розкладаємо зразки рядами
        lines, line, used = [], [], 0
        for pile in piles:
            points = np.concatenate(pile["sample"]).max(0)
            zoom = min(1, MAX_SAMPLE / points[0])
            info = [pile["kind"], f"{pile['count']} шт + {math.ceil(pile['count'] * SPARE)}",
                    f"{span(pile['long'])} × {span(pile['wide'])} см"] + (["зразок зменшено"] if zoom < 1 else [])
            wide = max(points[0] * zoom, *(draw.textlength(t, font=text) / DOTS_PER_CM for t in info)) + .7
            if line and used + wide > right - left:
                lines.append(line)
                line, used = [], 0
            line.append((pile["sample"], zoom, points[1] * zoom, info, used))
            used += wide
        lines.append(line)
        for n, line in enumerate(lines):
            tall = max(c[2] for c in line)
            words = max(len(c[3]) for c in line) * .48
            title = f"{row['name']}, разом {row['pieces']} шт" if n == 0 else ""
            if y + (1.0 if title else 0) + tall + words + .5 > bottom:
                yield page
                new_page(False)
                title = title or f"{row['name']}, далі"
            if title:
                draw.rectangle([dots(left), dots(y), dots(left + .9), dots(y + .6)], fill=row["color"], outline="black")
                draw.text((dots(left + 1.2), dots(y)), title, font=bold, fill="black")
                y += 1.0
            for sample, zoom, high, info, x in line:
                canvas = np.array(page)
                shapes = [np.round(((s * zoom + (left + x, y + tall - high)) * DOTS_PER_CM) * 16).astype(np.int32)
                          for s in sample]
                cv2.fillPoly(canvas, shapes, row["color"], cv2.LINE_AA, shift=4)
                cv2.polylines(canvas, shapes, True, (0, 0, 0), 3, cv2.LINE_AA, shift=4)
                page.paste(Image.fromarray(canvas))
                for k, words_line in enumerate(info):
                    draw.text((dots(left + x), dots(y + tall + .15 + k * .48)), words_line, font=text, fill="black")
            y += tall + words + .5
        y += .2
    yield page
