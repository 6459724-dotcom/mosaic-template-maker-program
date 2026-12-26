"""Шлях 2: складає малюнок за описом - файлом .json зі списком рослин і будь-яких предметів.

x, y - місце від 0 до 1 (0 = ліво/верх, 1 = право/низ).
Розміри - частка від коротшої сторони, тому малюнок підлаштовується під ділянку.
Що стоїть у списку раніше, те лежить "зверху".
"""
import json
import math

import cv2
import numpy as np

from figures import GROUT_CM, LONG_SIDE, fit_together
from patterns import outline, split_area
from pieces import fill_gaps

COLORS = {
    "білий": (243, 241, 236), "жовтий": (240, 200, 70), "вохра": (222, 170, 95),
    "рожевий": (236, 208, 198), "помаранчевий": (238, 168, 95), "лайм": (218, 222, 120),
    "м'ятний": (150, 190, 175), "зелений": (110, 155, 130), "сіро-блакитний": (170, 195, 202),
    "блакитний": (140, 180, 205), "синій": (55, 105, 135), "темно-зелений": (45, 95, 95),
    "темно-синій": (32, 52, 88), "бірюзовий": (85, 165, 170), "світло-блакитний": (190, 215, 225),
    "червоний": (190, 65, 50), "теракотовий": (200, 115, 80), "коричневий": (120, 82, 60),
    "бежевий": (225, 208, 180), "кремовий": (238, 229, 212), "бузковий": (188, 168, 205),
    "світло-жовтий": (245, 226, 130), "темно-рожевий": (205, 145, 150), "сірий": (150, 152, 155), "бордовий": (128, 48, 42), "вохра світла": (226, 194, 146), "сизий": (104, 124, 142), "чорний": (30, 30, 32),
}


def turn(points, x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([(x + px * c - py * s, y + px * s + py * c) for px, py in points])


def leaf(x, y, length, width, angle):
    """Листок із прямими краями: починається в точці x, y."""
    outline = [(0, 0), (.28, .40), (.55, .5), (.8, .3), (1, 0), (.8, -.3), (.55, -.5), (.28, -.40)]
    return turn([(a * length, b * width) for a, b in outline], x, y, angle)


def lance(x, y, length, width, angle, rng=None):
    """Гострий листок, як відколотий кусачками: шість-вісім прямих країв."""
    outline = np.array([(0, 0), (.22, .33), (.46, .5), (.74, .33), (1, 0), (.76, -.30), (.48, -.5), (.2, -.33)])
    if rng is not None:
        outline = outline + rng.uniform(-.025, .025, outline.shape)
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
    if "seeds" in item:           # серединка соняшника: багато камінців, seeds - їхній розмір
        grain = item["seeds"] * size / 2
        cell, tones = 2 * grain + gap, middle if isinstance(middle, list) else [middle]
        spots = [((i + (j % 2) / 2) * cell, j * cell * .87) for i in range(-9, 10) for j in range(-9, 10)]
        for px, py in sorted(spots, key=lambda q: math.hypot(*q)):
            if math.hypot(px, py) < heart - grain * .3:
                yield pebble(x + px, y + py, grain, rng), str(rng.choice(tones)), "Камінці серединки"
    elif small * 2 > 5 * gap:       # велика серединка складається з камінців
        yield pebble(x, y, small - gap / 2, rng), middle, "Камінці серединки"
        for i in range(6):
            a = 6.283 * i / 6
            yield pebble(x + 2 * small * math.cos(a) * .92, y + 2 * small * math.sin(a) * .92,
                         small - gap / 2, rng), middle, "Камінці серединки"
    else:
        yield pebble(x, y, heart, rng, 8), middle, "Серединка"
    step = 6.283 / n
    turn_by = math.radians(item.get("angle", 0))
    for i in range(n):
        length = r * rng.uniform(.93, 1)
        if item.get("petal") == "lance":     # вузька гостра пелюстка, кінчики не торкаються
            wide = min(2 * r * .60 * math.tan(step / 2) - gap, r * .34)
            start, tail = heart + gap, max(gap, wide * .36)
            outline = [(start, tail / 2), (r * .60, wide / 2), (r * .84, wide * .36), (length, wide * .06),
                       (r * .86, -wide * .32), (r * .62, -wide / 2), (start, -tail / 2)]
            yield turn(outline, x, y, turn_by + i * step), \
                color[i % len(color)] if isinstance(color, list) else color
            continue
        start = heart + gap
        # ширина біля серединки і в найширшому місці, з відступом на шов
        a = max(1, 2 * start * math.tan(step / 2) - gap)
        b = max(1, 2 * r * .78 * math.tan(step / 2) - gap)
        b = min(b, r * .42)
        outline = [(start, a / 2), (r * .7, b / 2), (length * .9, b * .27), (length, 0),
                   (length * .9, -b * .27), (r * .7, -b / 2), (start, -a / 2)]
        yield turn(outline, x, y, turn_by + i * step), color


def cone(item, x, y, size, gap, rng):
    """Квітка збоку: серединка куполом, пелюстки віялом донизу. x, y - середина низу купола."""
    wide, n = item["size"] * size, item.get("petals", 7)
    turn_by, r = math.radians(item.get("angle", 0)), wide / 2
    dome = r * item.get("heart", .44)
    hat = [(dome * math.cos(a), -dome * .85 * math.sin(a)) for a in np.linspace(0, math.pi, 7)]
    yield turn(hat, x, y, turn_by), item.get("center", "вохра"), "Серединка"
    spread = math.radians(item.get("spread", 150))
    step = spread / (n - 1)
    for i in range(n):
        a = math.pi / 2 - spread / 2 + i * step
        # пелюстки виходять з низу купола, а не з однієї точки
        px, py = dome * .80 * math.cos(a), gap + dome * .22 * math.sin(a)
        long = (r - dome * .5) * (1 + .22 * math.sin(a)) * rng.uniform(.95, 1.04)
        fat = min(2 * (long * .62 + dome * .5) * math.tan(step / 2) - gap, long * .42)
        petal = [(0, fat * .22), (long * .55, fat * .5), (long * .88, fat * .38), (long, 0),
                 (long * .88, -fat * .38), (long * .55, -fat * .5), (0, -fat * .22)]
        yield turn(turn(petal, px, py, a), x, y, turn_by), item.get("color", "білий")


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
    back = item.get("tip", 0) * step        # наскільки верхній листок присунути до гілки
    yield leaf(x - back * math.cos(direction), y - back * math.sin(direction),
               step * 1.7, step * .75, direction), color


def berries(item, x, y, size, gap, rng):
    """Щільна купка камінців, витягнута вздовж кута angle. Лише там, де вона є в описі."""
    r, color = item.get("size", .04) * size / 2, item.get("color", "білий")
    step = 2 * r + gap
    spots = [((i + (j % 2) / 2) * step, j * step * .87) for i in range(-6, 7) for j in range(-6, 7)]
    spots.sort(key=lambda p: math.hypot(p[0] / 1.7, p[1]))
    for px, py in turn(spots[:item.get("count", 7)], x, y, math.radians(item.get("angle", 0))):
        yield pebble(px, py, r, rng), color


def plumes(item):
    """Віяло довгих пер, стебел чи пасом. Видає (точки, номер кольору) в координатах предмета."""
    a, b = np.array(item["from"], float), np.array(item["to"], float)
    n, split, bend = item["count"], item.get("split", 1), np.atleast_1d(item.get("bend", 0)).astype(float)
    order = range(n) if not item.get("reverse") else range(n - 1, -1, -1)
    for i in order:
        k = i / (n - 1) if n > 1 else .5
        spots = np.linspace(0, 1, len(a)), np.linspace(0, 1, len(b))
        start = np.array([np.interp(k, spots[0], a[:, c]) for c in (0, 1)])
        end = np.array([np.interp(k, spots[1], b[:, c]) for c in (0, 1)])
        side = np.array([-(end - start)[1], (end - start)[0]])
        middle = (start + end) / 2 + side * np.interp(k, np.linspace(0, 1, len(bend)), bend)
        t = np.linspace(0, 1, 61)[:, None]
        line = (1 - t) ** 2 * start + 2 * t * (1 - t) * middle + t ** 2 * end
        way = np.gradient(line, axis=0)
        normal = np.column_stack([-way[:, 1], way[:, 0]]) / np.linalg.norm(way, axis=1)[:, None]
        q = t[:, 0]
        root = item.get("root", .45)
        half = item["width"] / 2 * np.where(q < .62, root + (1 - root) * np.sin(q / .62 * math.pi / 2),
                                            np.maximum(0, np.cos((q - .62) / .38 * math.pi / 2)) ** .8)
        if item.get("blunt"):            # стебло: однакова ширина, прямі зрізи
            half = np.full(61, item["width"] / 2)
        # cuts - де розрізати перо (частки довжини); без них частини однакові
        cuts = np.round(np.array([0, *item["cuts"], 1]) * 60).astype(int) if "cuts" in item \
            else np.linspace(0, 60, split + 1).astype(int)
        for part in range(split):
            lo, hi = cuts[part], cuts[part + 1]
            left = line[lo:hi + 1] + normal[lo:hi + 1] * half[lo:hi + 1, None]
            right = line[lo:hi + 1] - normal[lo:hi + 1] * half[lo:hi + 1, None]
            if part < split - 1 and not item.get("blunt") and not item.get("flat"):        # кінець шматка гострий, як у листка
                tip = line[min(60, hi + 4)][None]
                yield np.concatenate([left, tip, right[::-1]]), (i, part)
            else:
                yield np.concatenate([left, right[::-1]]), (i, part)


def sprig(item, x, y, size, gap, rng):
    """Гілочка: щільні пари гострих листків, від великих біля основи до малих на кінці."""
    length, pairs = item["size"] * size, item.get("pairs", 3)
    direction, bend = math.radians(item.get("angle", 0)), math.radians(item.get("bend", 0))
    color, spread = item.get("color", "м'ятний"), math.radians(item.get("spread", 27))
    weights = np.linspace(1.25, .75, pairs + 1)
    steps = weights / weights.sum() * length * .78
    for i in range(pairs):
        step = steps[i]
        for side in (1, -1):
            ahead = step * (.28 if side < 0 else 0)      # листки трохи зсунуті, а не дзеркальні
            ox = ahead * math.cos(direction) - math.sin(direction) * side * gap * .55
            oy = ahead * math.sin(direction) + math.cos(direction) * side * gap * .55
            long = step * item.get("long", 2.0) * rng.uniform(.93, 1.07)
            yield lance(x + ox, y + oy, long, long * item.get("wide", .40), direction + side * spread, rng), color
        x, y = x + step * math.cos(direction), y + step * math.sin(direction)
        direction += bend / pairs
    yield lance(x, y, steps[-1] * 2.1, steps[-1] * .85, direction, rng), color


def spike(item, x, y, size, gap, rng):
    """Колосок люпину: верхівка в точці x, y, донизу ряди дзвіночків стають ширші."""
    length, rows = item["size"] * size, item.get("rows", 6)
    down = math.radians(item.get("angle", 90))
    colors = item["color"] if isinstance(item["color"], list) else [item["color"]]
    step = length / (rows + .6)
    for i in range(rows):
        count = min(1 + i, item.get("across", 4))
        cx, cy = x + i * step * math.cos(down), y + i * step * math.sin(down)
        long = step * (1.5 if i else 1.25)
        for k in range(count):
            place = k - (count - 1) / 2
            a = down - place * math.radians(27)
            side = place * step * .20
            wide = step * .82
            bell = [(0, wide * .16), (long * .55, wide * .30), (long * .92, wide * .5), (long, 0),
                    (long * .92, -wide * .5), (long * .55, -wide * .30), (0, -wide * .16)]
            yield turn(bell, cx + side * math.sin(down), cy - side * math.cos(down), a), colors[(i + k) % len(colors)]


def single(item, x, y, size, gap, rng):
    """Один довгий листок від точки x, y."""
    long = item["size"] * size
    yield lance(x, y, long, long * item.get("wide", .27), math.radians(item.get("angle", 0)), rng), item["color"]


KINDS = {"cone": cone, "spike": spike, "leaf": single, "sprig": sprig, "flower": flower, "branch": branch, "berries": berries}


PIECES = {"flower": "Пелюстки", "cone": "Пелюстки", "berries": "Ягоди", "spike": "Дзвіночки"}


def figures_from_description(path, width, height, scale):
    """Повертає карту фігур, палітру, назви кольорів і види шматків."""
    with open(path, encoding="utf-8") as f:
        scene = json.load(f)
    rng = np.random.default_rng(scene.get("seed", 1))
    size, gap = min(width, height), max(3, GROUT_CM * scale)
    result, palette, names = np.zeros((height, width), np.int32), [(0, 0, 0)], ["затирка"]
    kinds = ["затирка"]                             # вид кожного шматка, для сторінки «Заготовки»
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(gap) + 1,) * 2)
    busy = np.zeros((height, width), np.uint8)      # фігури разом зі швом навколо

    def put(points, color, keep, kind="Листки"):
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
        names.append(str(color))
        kinds.append(kind)
        busy[cv2.dilate(mask, brush) > 0] = 1
        return True

    def take(mask, color, kind="Шматки"):
        """Записує готовий шматок без відступу: шов потім виріже fit_together."""
        result[mask] = len(palette)
        tone = rng.uniform(-7, 7)
        palette.append(tuple(np.clip(np.array(COLORS[color]) + tone, 0, 255)))
        names.append(str(color))
        kinds.append(kind)
        busy[cv2.dilate(mask.astype(np.uint8), brush) > 0] = 1

    def place(item, x, y, unit, angle, flip):
        """Предмет, заданий контуром: shape - один шматок, area - поділений на шматки,
        plumes - віяло довгих пер."""
        if item["type"] == "plumes":
            colors = item["color"]
            for points, (number, part) in plumes(item):
                color = colors[part % len(colors)] if isinstance(colors, list) else colors
                if isinstance(color, list):
                    color = color[number % len(color)]
                put(turn(points * (-1 if flip else 1, 1) * unit, x, y, angle), color, item.get("keep", .3),
                    "Стебла" if item.get("blunt") else "Смужки")
            return
        points = outline(item) * (-1 if flip else 1, 1)
        flat = np.zeros((height, width), np.uint8)
        cv2.fillPoly(flat, [np.round(turn(points * unit, x, y, angle)).astype(np.int32)], 1)
        mask = (flat > 0) & (result == 0)
        colors = item["color"] if isinstance(item["color"], list) else [item["color"]]
        if item["type"] == "shape":
            if mask.any():
                take(mask, colors[0])
            return
        piece = max(item.get("piece", .06) * size, 1.0 * scale)     # не дрібніше 1 см
        for part, tone in split_area(mask, item, x, y, unit, angle, flip, piece):
            color = colors[tone % len(colors)]
            for spot, chance in item.get("spots", []):       # випадкові цятки іншого кольору
                if rng.random() < chance:
                    color = spot
            take(part, color)

    parts = scene.get("parts", {})
    for item in scene["items"]:
        x, y = item["x"] * width, item["y"] * height
        if item["type"] in KINDS:
            for points, color, *kind in KINDS[item["type"]](item, x, y, size, gap, rng):
                put(points, color, .45, kind[0] if kind else PIECES.get(item["type"], "Листки"))
            continue
        # part - предмет із кількох деталей, описаних у "parts"
        details = parts[item["name"]] if item["type"] == "part" else [item]
        for detail in details:
            detail = {**detail, **item.get("change", {}).get(detail.get("id"), {})}
            if item["type"] == "part" and "piece" in detail:
                detail["piece"] = detail["piece"] * item["size"]
            place(detail, x, y, item["size"] * size, math.radians(item.get("angle", 0)), item.get("flip", False))

    # Порожні місця заповнюємо тільки листками. Колір - як у найближчої гілки,
    # щоб листки збиралися в групи, а не рябіли.
    def leafage(colors, smallest, below=0, upright=False):
        """below - від якої висоти (0..1) класти листки, upright - лише сторч, як трава."""
        flow = scene.get("flow")
        blade = lance if scene.get("leaf") == "lance" else leaf
        leafy = [(i["x"] * width, i["y"] * height, i["color"]) for i in scene["items"]
                 if i["type"] in ("branch", "sprig") and i.get("color") in colors]
        for _ in range(3000):
            depth = cv2.distanceTransform(np.pad(1 - busy, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            depth[:int(below * height)] = 0
            _, r, _, (x, y) = cv2.minMaxLoc(depth)
            if r < smallest:
                break
            best, best_score = None, 0
            for stretch in (4.2, 3.2, 2.4):
                half, wide = min(r * stretch, size * .11), min(r * 2, size * .075)
                for angle in np.arange(0, math.pi, math.pi / 12):
                    points = blade(x - half * math.cos(angle), y - half * math.sin(angle),
                                  2 * half, wide, angle)
                    # рахуємо лише у віконці навколо листка - так набагато швидше
                    corner = np.maximum(np.round(points).astype(np.int32), 0)
                    x0, y0 = corner.min(0)
                    x1, y1 = np.minimum(corner.max(0) + 1, (width, height))
                    flat = np.zeros((y1 - y0, x1 - x0), np.uint8)
                    cv2.fillPoly(flat, [np.round(points).astype(np.int32)], 1, offset=(-int(x0), -int(y0)))
                    total = np.count_nonzero(flat)
                    free = np.count_nonzero(flat & (1 - busy[y0:y1, x0:x1]))
                    # хочемо якнайбільший листок, але щоб він майже весь поміщався
                    score = free * (free / total) ** 3
                    if upright:
                        score *= .1 + .9 * math.sin(angle) ** 4
                    if flow:        # листки охочіше лягають уздовж спільного руху
                        cx, cy = flow["center"][0] * width, flow["center"][1] * height
                        course = math.atan2(y - cy, x - cx) + math.radians(flow.get("angle", 90))
                        score *= .35 + .65 * math.cos(angle - course) ** 2
                    if free > .8 * total and score > best_score:
                        best, best_score = points, score
            if best is not None:
                near = min(leafy, key=lambda p: math.hypot(p[0] - x, p[1] - y))[2] if leafy else \
                    rng.choice(colors) if upright else colors[0]
                put(best, near if rng.random() < .7 else rng.choice(colors), .6)
            cv2.circle(busy, (x, y), max(1, int(r * .5)), 1, -1)

    # Тло візерунком: хвилі, ряди, неправильні шматки
    fill = scene.get("fill", ["м'ятний", "сіро-блакитний", "зелений"])
    if isinstance(fill, dict):
        piece = max(fill.get("piece", .07) * size, 1.0 * scale)
        ground = fill.get("leaves")   # лужок під небом: нижче лінії below - листя, вище - візерунок
        if ground:
            leafage(ground["color"], max(gap, ground.get("min", .4) * scale), ground["below"], True)
        free = result == 0
        if "around" in fill:     # around (см): тло не лізе у вузькі щілини між пелюстками
            space = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
            grown = fill_gaps(result, result > 0)
            result = np.where(space <= .25 * scale, grown, result).astype(np.int32)
            wide = 2 * round(fill["around"] * scale / 2) + 1
            tool = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide, wide))
            free = cv2.morphologyEx((result == 0).astype(np.uint8), cv2.MORPH_OPEN, tool) > 0
        if ground:
            free[int(ground["below"] * height):] = False
        for part, tone in split_area(free, fill, 0, 0, size, 0, False, piece):
            if "around" in fill and part.sum() < 1.3 * scale ** 2:
                continue             # крихти тла лишаємо під затирку
            if ground and cv2.distanceTransform(np.pad(part.astype(np.uint8), 1), cv2.DIST_L2, 5).max() < .55 * scale:
                continue             # надто вузьке, щоб відколоти
            take(part, fill["color"][tone % len(fill["color"])], "Шматки тла")
        result, old = fit_together(result, reach=gap, gap=round(gap),
                                   min_area=(.5 * scale) ** 2, tolerance=LONG_SIDE * .0016,
                                   keep_parts="around" in fill)
        return result, [palette[i] for i in old], [names[i] for i in old], [kinds[i] for i in old]

    # fill_min - найменший проміжок (см), який ще варто закривати листком
    leafage(fill, max(gap, scene.get("fill_min", .33) * scale))

    # Підганяємо фігури одна до одної, щоб лишився тільки вузький шов
    result, old = fit_together(result, reach=max(gap * 1.5, size * scene.get("reach", .008)), gap=round(gap),
                               min_area=(.5 * scale) ** 2, tolerance=LONG_SIDE * .0022)
    return result, [palette[i] for i in old], [names[i] for i in old], [kinds[i] for i in old]
