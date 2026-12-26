"""Шлях 2: складає малюнок за описом - файлом .json зі списком квітів, гілок і ягід.

x, y - місце від 0 до 1 (0 = ліво/верх, 1 = право/низ).
Розміри - частка від коротшої сторони, тому малюнок підлаштовується під ділянку.
Що стоїть у списку раніше, те лежить "зверху".
"""
import json
import math

import cv2
import numpy as np

from figures import GROUT_CM

COLORS = {
    "білий": (243, 241, 236), "жовтий": (240, 200, 70), "вохра": (222, 170, 95),
    "рожевий": (236, 208, 198), "помаранчевий": (238, 168, 95), "лайм": (218, 222, 120),
    "м'ятний": (150, 190, 175), "зелений": (110, 155, 130), "сіро-блакитний": (170, 195, 202),
    "блакитний": (140, 180, 205), "синій": (55, 105, 135), "темно-зелений": (45, 95, 95),
}


def turn(points, x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([(x + px * c - py * s, y + px * s + py * c) for px, py in points])


def leaf(x, y, length, width, angle):
    """Листок із прямими краями: починається в точці x, y."""
    outline = [(0, 0), (.28, .40), (.55, .5), (.8, .3), (1, 0), (.8, -.3), (.55, -.5), (.28, -.40)]
    return turn([(a * length, b * width) for a, b in outline], x, y, angle)


def pebble(x, y, r, rng, sides=7):
    start = rng.uniform(0, 6.28)
    return np.array([(x + r * math.cos(start + 6.283 * i / sides) * rng.uniform(.92, 1),
                      y + r * math.sin(start + 6.283 * i / sides) * rng.uniform(.92, 1))
                     for i in range(sides)])


def flower(item, x, y, size, gap, rng):
    """Серединка і пелюстки, кожна - окремий шматок."""
    r, n = item["size"] * size / 2, item.get("petals", 12)
    heart = r * item.get("heart", .26)
    color, middle = item.get("color", "білий"), item.get("center", "жовтий")
    small = heart * .36
    if small * 2 > 5 * gap:       # велика серединка складається з камінців
        yield pebble(x, y, small - gap / 2, rng), middle
        for i in range(6):
            a = 6.283 * i / 6
            yield pebble(x + 2 * small * math.cos(a) * .92, y + 2 * small * math.sin(a) * .92,
                         small - gap / 2, rng), middle
    else:
        yield pebble(x, y, heart, rng, 8), middle
    step = 6.283 / n
    turn_by = math.radians(item.get("angle", 0))
    for i in range(n):
        length = r * rng.uniform(.93, 1)
        start = heart + gap
        # ширина біля серединки і в найширшому місці, з відступом на шов
        a = max(1, 2 * start * math.tan(step / 2) - gap)
        b = max(1, 2 * r * .78 * math.tan(step / 2) - gap)
        b = min(b, r * .42)
        outline = [(start, a / 2), (r * .74, b / 2), (length * .92, b * .3), (length, 0),
                   (length * .92, -b * .3), (r * .74, -b / 2), (start, -a / 2)]
        yield turn(outline, x, y, turn_by + i * step), color


def branch(item, x, y, size, gap, rng):
    """Гілка: листки попарно вздовж лінії і один на кінці."""
    length, pairs = item["size"] * size, item.get("pairs", 5)
    direction, bend = math.radians(item.get("angle", 0)), math.radians(item.get("bend", 0))
    color = item.get("color", "зелений")
    step = length / (pairs + 1)
    for i in range(pairs):
        long = step * 1.9 * (1 - .35 * i / pairs)
        for side in (1, -1):
            a = direction + side * .62
            ox, oy = -math.sin(direction) * side * gap * .6, math.cos(direction) * side * gap * .6
            yield leaf(x + ox, y + oy, long, step * .78, a), color
        x, y = x + step * math.cos(direction), y + step * math.sin(direction)
        direction += bend / pairs
    yield leaf(x, y, step * 1.7, step * .75, direction), color


def berries(item, x, y, size, gap, rng):
    """Купка круглих камінців."""
    r, color = item.get("size", .03) * size / 2, item.get("color", "білий")
    for i in range(item.get("count", 7)):
        a, d = i * 2.4, (2 * r + gap) * .62 * math.sqrt(i)
        yield pebble(x + d * math.cos(a), y + d * math.sin(a), r, rng), color


KINDS = {"flower": flower, "branch": branch, "berries": berries}


def figures_from_description(path, width, height, scale):
    """Повертає карту фігур і палітру."""
    with open(path, encoding="utf-8") as f:
        scene = json.load(f)
    rng = np.random.default_rng(scene.get("seed", 1))
    size, gap = min(width, height), max(3, GROUT_CM * scale)
    result, palette = np.zeros((height, width), np.int32), [(0, 0, 0)]
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(gap) + 1,) * 2)
    busy = np.zeros((height, width), np.uint8)      # фігури разом зі швом навколо

    def put(points, color, keep):
        """Кладе фігуру; якщо від неї лишається замало місця - пропускає."""
        flat = np.zeros((height, width), np.uint8)
        cv2.fillPoly(flat, [np.round(points).astype(np.int32)], 1)
        full = cv2.contourArea(points.astype(np.float32))
        flat[busy > 0] = 0
        # прибираємо тоненькі хвостики і беремо найбільший шматок
        flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((round(gap),) * 2, np.uint8))
        n, marks, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
        if n < 2:
            return False
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] < keep * full:
            return False
        mask = (marks == best).astype(np.uint8)
        result[mask > 0] = len(palette)
        tone = rng.uniform(-7, 7)                   # плитка трохи різна за відтінком
        palette.append(tuple(np.clip(np.array(COLORS[color]) + tone, 0, 255)))
        busy[cv2.dilate(mask, brush) > 0] = 1
        return True

    for item in scene["items"]:
        shapes = KINDS[item["type"]](item, item["x"] * width, item["y"] * height, size, gap, rng)
        for points, color in shapes:
            put(points, color, keep=.45)

    # Порожні місця заповнюємо листочками, а найменші - камінцями
    fill = scene.get("fill", {})
    leaves = fill.get("leaves", ["м'ятний", "сіро-блакитний"])
    stones = fill.get("stones", ["білий"])
    smallest = max(gap * 1.6, .37 * scale)
    space = np.pad(1 - busy, 1)
    for _ in range(3000):
        depth = cv2.distanceTransform(space, cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, r, _, (x, y) = cv2.minMaxLoc(depth)
        if r < smallest:
            break
        best, best_area = None, 0
        for angle in np.arange(0, math.pi, math.pi / 12):
            half = min(r * 2.6, size * .09)
            wide = min(r * 1.9, size * .07)
            points = leaf(x - half * math.cos(angle), y - half * math.sin(angle), 2 * half, wide, angle)
            flat = np.zeros((height, width), np.uint8)
            cv2.fillPoly(flat, [np.round(points).astype(np.int32)], 1)
            area = np.count_nonzero(flat & (1 - busy)) / max(1, np.count_nonzero(flat))
            if area > best_area:
                best, best_area = points, area
        placed = r > smallest * 1.5 and best_area > .8 and put(best, rng.choice(leaves), .7)
        if not placed:
            put(pebble(x, y, min(r, size * .03), rng), rng.choice(stones), .3)
        busy[y, x] = 1
        space = np.pad(1 - busy, 1)
    return result, palette
