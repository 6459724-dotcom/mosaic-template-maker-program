"""Етап 7: які кольори плитки купити і скільки."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from figures import TILE_CM
from full_size import dots
from sheets import A4, font

MAX_COLORS = 8       # для зображень: не більше стількох кольорів
SAME_COLOR = 12      # ближчі відтінки вважаємо однією плиткою
RESERVE = 0.20       # запас на бій і обрізки

NAMES = {
    "білий": (245, 245, 243), "світло-сірий": (200, 202, 204), "сірий": (135, 137, 140),
    "темно-сірий": (75, 77, 80), "чорний": (20, 20, 20), "бежевий": (222, 203, 175),
    "коричневий": (125, 85, 55), "жовтий": (243, 200, 60), "вохра": (205, 150, 75),
    "помаранчевий": (238, 160, 85), "червоний": (190, 45, 40), "бордовий": (110, 30, 45),
    "рожевий": (235, 200, 195), "яскраво-рожевий": (225, 100, 145), "фіолетовий": (120, 80, 150),
    "лавандовий": (205, 200, 230), "блакитний": (130, 185, 225), "сіро-блакитний": (170, 193, 203),
    "синій": (50, 95, 150), "темно-синій": (30, 45, 85), "бірюзовий": (70, 165, 165),
    "темно-бірюзовий": (40, 90, 95), "м'ятний": (160, 198, 182), "зелений": (65, 135, 75),
    "світло-зелений": (130, 180, 80), "темно-зелений": (35, 75, 50), "оливковий": (120, 120, 60),
    "лайм": (215, 220, 125), "світлий лайм": (226, 222, 170), "блідо-рожевий": (234, 216, 215),
    "персиковий": (215, 168, 140), "світло-жовтий": (240, 206, 142), "холодний білий": (216, 218, 228),
    "сталево-синій": (98, 126, 144),
}


def to_lab(colors):
    rgb = np.array(colors, np.float32).reshape(1, -1, 3) / 255
    # відтінок важливіший за яскравість: тінь на фото не повинна міняти колір плитки
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0].astype(float) * (0.6, 2, 2)


def group_similar(colors, areas):
    """Об'єднує схожі відтінки. Повертає номер групи для кожної фігури."""
    lab, weight = to_lab(colors), np.array(areas, float)
    group = np.arange(len(lab))
    alive = list(range(len(lab)))
    while len(alive) > 1:
        points, w = lab[alive], weight[alive]
        distance = np.linalg.norm(points[:, None] - points[None], axis=2)
        # дрібні плями приєднуємо охочіше, ніж великі
        cost = distance ** 2 * (w[:, None] * w[None] / (w[:, None] + w[None]))
        if len(alive) <= MAX_COLORS:
            cost[distance > SAME_COLOR] = np.inf
        np.fill_diagonal(cost, np.inf)
        a, b = divmod(int(np.argmin(cost)), len(alive))
        if not np.isfinite(cost[a, b]):
            break
        a, b = alive[a], alive[b]
        lab[a] = (lab[a] * weight[a] + lab[b] * weight[b]) / (weight[a] + weight[b])
        weight[a] += weight[b]
        group[group == b] = a
        alive.remove(b)
    return group


def nearest_name(color):
    return min(NAMES, key=lambda n: np.linalg.norm(to_lab([NAMES[n]]) - to_lab([color])))


def count_colors(figure_map, palette, names, scale):
    """Рядки таблиці від найбільшої площі: колір, назва, шматків, см2, із запасом, плиток."""
    dots_in = np.bincount(figure_map.ravel(), minlength=len(palette)) / scale ** 2
    figures = [i for i in range(1, len(palette)) if dots_in[i] > 0]
    if not figures:
        return [], dots_in[0]
    if names:       # малюнок за описом: кольори вже названі
        groups = np.array([names[i] for i in figures])
    else:
        groups = group_similar([palette[i] for i in figures], [dots_in[i] for i in figures])
    rows = []
    for g in np.unique(groups):
        members = [i for i, own in zip(figures, groups) if own == g]
        area = sum(dots_in[i] for i in members)
        color = np.average([palette[i] for i in members], axis=0, weights=[dots_in[i] for i in members])
        color = tuple(int(round(c)) for c in color)
        need = area * (1 + RESERVE)
        rows.append({"color": color, "name": str(g) if names else nearest_name(color),
                     "pieces": len(members), "members": members, "area": area, "need": need,
                     "tiles": math.ceil(need / TILE_CM ** 2)})
    rows.sort(key=lambda r: -r["area"])
    for r in rows:   # два схожі відтінки не повинні мати однакову назву
        same = [q for q in rows if q["name"] == r["name"]]
        if len(same) > 1:
            for n, q in enumerate(same, 1):
                q["name"] += f" {n}"
    return rows, dots_in[0]


def shopping_page(rows, grout):
    page = Image.new("RGB", (dots(A4[0]), dots(A4[1])), "white")
    draw = ImageDraw.Draw(page)
    left, right, y = dots(1.5), page.width - dots(1.5), dots(1.4)
    draw.text((left, y), "Що купити", font=font(0.9), fill="black")
    y += dots(1.8)
    text = font(0.4)
    ends = [dots(c) for c in (10.4, 13.2, 16.6, 19.5)]     # праві краї стовпчиків

    def line(values, f, color="black"):
        for x, value in zip(ends, values):
            draw.text((x, y), value, font=f, fill=color, anchor="ra")

    head = font(0.34)
    draw.text((left, y), "Колір", font=head, fill="black")
    line(["Шматків", "Площа, см²", "Із запасом, см²", f"Плиток {TILE_CM:g}×{TILE_CM:g}"], head)
    y += dots(0.65)
    draw.line([(left, y), (right, y)], fill="black", width=3)
    y += dots(0.25)
    for r in rows:
        draw.rectangle([left, y, left + dots(1.4), y + dots(0.95)], fill=r["color"], outline="black")
        y += dots(0.25)
        draw.text((left + dots(1.8), y), r["name"], font=text, fill="black")
        line([str(r["pieces"]), f"{r['area']:.0f}", f"{r['need']:.0f}", str(r["tiles"])], text)
        y += dots(0.95)
    draw.line([(left, y), (right, y)], fill="black", width=3)
    y += dots(0.3)
    draw.text((left, y), "Разом", font=text, fill="black")
    line([str(sum(r["pieces"] for r in rows)), f"{sum(r['area'] for r in rows):.0f}",
          f"{sum(r['need'] for r in rows):.0f}", str(sum(r["tiles"] for r in rows))], text)
    y += dots(1.2)
    for note in (f"Чорна затирка: площа швів і проміжків приблизно {grout:.0f} см².",
                 f"Запас {RESERVE:.0%} - на бій і обрізки. Площа приблизна.",
                 "Кольори на папері й екрані відрізняються від справжньої плитки:",
                 "у магазині звіряй за назвою і зразком, а не лише за цією сторінкою."):
        draw.text((left, y), note, font=font(0.38), fill="black")
        y += dots(0.65)
    return page
