"""Плавний стиль: округлі шматки, що течуть рядами вздовж форм, а тло - хвилями навколо малюнка.

Опис - JSON зі "style": "flow". Розміри й координати в сантиметрах для ділянки "size" (наприклад, 30 x 30);
якщо замовити іншу ділянку, малюнок пропорційно збільшиться. Перший предмет у списку лежить зверху.
"""
import json
import math

import cv2
import numpy as np

from patterns import smooth
from pieces import fill_gaps, nearest

GROUT = (72, 72, 75)  # темно-сіра затирка
COLORS = {"темно-синій": (38, 58, 98), "цегляний": (168, 74, 50),
          "теплий жовтий": (230, 176, 74), "кремовий": (241, 231, 212)}
SEAM = .25           # шов, см
SHORT, LONG = 1.5, 4.0   # найменша й найбільша довжина шматка, см


def leaf_shape(x, y, length, width, angle):
    """Листочок із м'якими кінцями."""
    t = np.linspace(0, 1, 40)
    half = width / 2 * np.sin(math.pi * t ** .85) ** .62
    a = math.radians(angle)
    line = np.concatenate([np.column_stack([t * length, half]), np.column_stack([t * length, -half])[::-1]])
    return line @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + (x, y)


def oval_shape(x, y, wide, high, angle=0):
    a, t = math.radians(angle), np.linspace(0, 2 * math.pi, 60, endpoint=False)
    line = np.column_stack([wide / 2 * np.cos(t), high / 2 * np.sin(t)])
    return line @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) + (x, y)


def curve(points):
    """Плавна незамкнена лінія через точки."""
    p = np.array(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, 30)[:, None]
    parts = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.vstack(parts)


def walk(line, step, shift, closed):
    """Точки вздовж лінії приблизно через step. shift зсуває їх, щоб шви сусідніх рядів не збігалися."""
    if closed:
        line = np.vstack([line, line[:1]])
    passed = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    n = max(1, round(passed[-1] / step))
    at = (np.arange(n) + (shift if closed else .5)) / n * passed[-1]
    return np.column_stack([np.interp(at, passed, line[:, k]) for k in (0, 1)])


def nearest_seed(mask, seeds):
    ys, xs = np.nonzero(mask)
    label = nearest(np.column_stack([xs, ys]).astype(np.float32), np.array(seeds, np.float32))
    return ys, xs, np.asarray(label).ravel()


def shrink(mask, r):
    """Стискає пляму на r точок (край картинки - не межа)."""
    return cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1, constant_values=1), cv2.DIST_L2, 5)[1:-1, 1:-1] > r


def opened(mask, r):
    """Прибирає все, вужче за коло радіуса r, і заокруглює кути."""
    inner = shrink(mask, r)
    return ~shrink(~inner, r) if inner.any() else inner


def split_rows(area, depth, wide, step, pad=0):
    """Ділить пляму на ряди завширшки wide за відстанню depth і кожен ряд - на шматки завдовжки step.
    Видає (рядки, стовпці, номер ряду)."""
    last = float(depth[area].max()) if area.any() else 0
    rows = max(1, round(last / wide))
    if not pad:                 # усередині форми ряди рівно вміщаємо
        wide = last / rows + 1e-6
    else:
        rows = math.ceil(last / wide)
    for k in range(rows):
        band = area & (depth >= k * wide if k else True) & (depth < (k + 1) * wide)
        level = (depth < (k + .5) * wide).astype(np.uint8) if pad else (depth > (k + .5) * wide).astype(np.uint8)
        lines, _ = cv2.findContours(level, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        seeds = [walk(line[:, 0].astype(float), step, (k % 2) * .5, True) for line in lines if len(line) > step * .8]
        if not seeds:
            yield *np.nonzero(band), k
            continue
        ys, xs, label = nearest_seed(band, np.vstack(seeds))
        for i in np.unique(label):
            yield ys[label == i], xs[label == i], k


def length_of(mask):
    points = np.column_stack(np.nonzero(mask)[::-1]).astype(np.int32)
    return max(cv2.minAreaRect(points)[1]) if len(points) else 0


def evenness(mask):
    """1 - шматок без виїмок."""
    points = np.column_stack(np.nonzero(mask)[::-1]).astype(np.int32)
    return len(points) / max(cv2.contourArea(cv2.convexHull(points)), 1)


def window(label, ids, extra=3):
    found = label == ids[0]
    for k in ids[1:]:
        found |= label == k
    ys, xs = np.nonzero(found.any(1))[0], np.nonzero(found.any(0))[0]
    return np.s_[max(ys.min() - extra, 0):ys.max() + extra + 1, max(xs.min() - extra, 0):xs.max() + extra + 1]


def width_of(mask):
    points = np.column_stack(np.nonzero(mask)[::-1]).astype(np.int32)
    return min(cv2.minAreaRect(points)[1]) if len(points) else 0


def merge_small(label, names, first, small, short, longest, thin=0):
    """Крихти (номери від first) приєднує до того сусіда свого кольору, з яким вийде найрівніша форма."""
    kernel, stuck = np.ones((3, 3), np.uint8), set()
    while True:
        count = np.bincount(label.ravel(), minlength=len(names))
        todo = [i for i in range(first, len(names)) if i not in stuck and 0 < count[i] and
                (count[i] < small or length_of(label[window(label, [i])] == i) < short
                 or width_of(label[window(label, [i])] == i) < thin)]
        if not todo:
            return
        i = min(todo, key=lambda k: count[k])
        box = label[window(label, [i])]
        mask = box == i
        near = box[(cv2.dilate(mask.astype(np.uint8), kernel) > 0) & ~mask]
        best, best_score = None, 0
        for k in np.unique(near):
            if k < first or names[k] != names[i] or (near == k).sum() < 8:
                continue
            both = np.isin(label[window(label, [i, k])], [i, k])
            score = evenness(both)
            if length_of(both) <= longest and score > best_score:
                best, best_score = k, score
        if best is None or best_score < .84:
            stuck.add(i)
        else:
            box[mask] = best


def split_long(label, names, kinds, first, longest):
    """Задовгий шматок ділить навпіл упоперек."""
    for i in range(first, len(names)):
        ys, xs = np.nonzero(label == i)
        if len(xs) < 9 or length_of(label[window(label, [i])] == i) <= longest:
            continue
        points = np.column_stack([xs, ys]).astype(float)
        points -= points.mean(0)
        axis = np.linalg.eigh(points.T @ points)[1][:, 1]
        far = points @ axis > 0
        label[ys[far], xs[far]] = len(names)
        names.append(names[i])
        kinds.append(kinds[i])


def soften(mask, seam, roundness):
    """Відступ на пів шва і круглі кути."""
    room = 40
    inner = np.pad(shrink(mask, seam / 2), room, mode="edge")
    deep = cv2.distanceTransform(inner.astype(np.uint8), cv2.DIST_L2, 5).max()
    for share in (roundness, roundness * .7, roundness * .45):
        done = opened(inner, deep * share)
        if done.sum() > .86 * inner.sum():
            break
    done = (cv2.GaussianBlur(done.astype(np.uint8) * 255, (0, 0), max(1, deep * .2)) > 127).astype(np.uint8)
    n, marks, stats, _ = cv2.connectedComponentsWithStats(done, connectivity=4)
    if n > 1:
        done = marks == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return done[room:-room, room:-room] > 0


def flow_figures(scene, width, height, scale):
    """Те саме, що figures_from_description: карта, палітра, назви кольорів, види шматків."""
    full, zoom = (width, height), 2          # рахуємо на вдвічі меншій карті, а краї згладжуємо на повній
    width, height, scale = round(width / zoom), round(height / zoom), scale / zoom
    if isinstance(scene, (str, bytes)):
        scene = json.loads(scene)
    rng = np.random.default_rng(scene.get("seed", 1))
    w0, h0 = scene["size"]
    s = min(width / w0, height / h0)                    # точок в одному см опису
    move = np.array([(width - w0 * s) / 2, (height - h0 * s) / 2])
    label, names, kinds = np.zeros((height, width), np.int32), [""], [""]

    def paint(points):
        flat = np.zeros((height, width), np.uint8)
        cv2.fillPoly(flat, [np.round(np.array(points) * s + move).astype(np.int32)], 1)
        return flat > 0

    def add(mask, color, kind):
        mask = mask & (label == 0)
        if mask.sum() > .25 * s * s:
            label[mask] = len(names)
            names.append(color)
            kinds.append(kind)

    for item in scene["items"]:
        kind = item.get("kind", "Шматки")
        tint = item["color"] if isinstance(item["color"], list) else [item["color"]]
        if item["type"] == "leaf":
            x, y, length, wide, angle = item["at"]
            mask, parts = paint(leaf_shape(x, y, length, wide, angle)), item.get("parts", 1)
            ys, xs = np.nonzero(mask)
            a = math.radians(angle)
            along = (((xs - move[0]) / s - x) * math.cos(a) + ((ys - move[1]) / s - y) * math.sin(a)) / length
            for k in range(parts):
                part = np.zeros_like(mask)
                pick = (along * parts >= k if k else True) & (along * parts < k + 1 if k < parts - 1 else True)
                part[ys[pick], xs[pick]] = True
                add(part, tint[k % len(tint)], kind)
        elif item["type"] == "oval":
            add(paint(oval_shape(*item["at"])), tint[0], kind)
        elif item["type"] == "ring":
            x, y, small, big = item["at"]
            mask = paint(oval_shape(x, y, 2 * big, 2 * big)) & ~paint(oval_shape(x, y, 2 * small, 2 * small))
            ys, xs = np.nonzero(mask)
            turn = np.arctan2(ys - y * s - move[1], xs - x * s - move[0]) - math.radians(item.get("turn", 0))
            part_no = (turn % (2 * math.pi) / (2 * math.pi) * item["count"]).astype(int)
            for k in range(item["count"]):
                part = np.zeros_like(mask)
                part[ys[part_no == k], xs[part_no == k]] = True
                add(part, tint[k % len(tint)], kind)
        elif item["type"] == "fan":           # віяло: хвіст, квітка збоку. at: x, y, від, до (радіуси)
            x, y, small, big = item["at"]
            ys, xs = np.mgrid[:height, :width]
            dx, dy = (xs - move[0]) / s - x, (ys - move[1]) / s - y
            far, start, end = np.hypot(dx, dy), item["angles"][0], item["angles"][1]
            u = (np.degrees(np.arctan2(dy, dx)) - start) % 360 / (end - start) * item["count"]
            edge = big * (1 - .16 * (2 * (u % 1) - 1) ** 2)
            cuts = [small, *item.get("cuts", []), None]
            for k in range(item["count"]):
                for j in range(len(cuts) - 1):
                    colors = tint[j % len(tint)]
                    colors = colors if isinstance(colors, list) else [colors]
                    top = edge if cuts[j + 1] is None else cuts[j + 1]
                    add((u >= k) & (u < k + 1) & (far >= cuts[j]) & (far < top), colors[k % len(colors)], kind)
        elif item["type"] == "path":          # ряд шматків уздовж лінії: стебло, край крила, стрижень
            line = curve(item["points"]) * s + move
            flat = np.zeros((height, width), np.uint8)
            cv2.polylines(flat, [np.round(line).astype(np.int32)], False, 1, round(item["wide"] * s))
            ys, xs, near = nearest_seed(flat > 0, walk(line, item["long"] * s, 0, False))
            for k in np.unique(near):
                part = np.zeros((height, width), bool)
                part[ys[near == k], xs[near == k]] = True
                add(part, tint[k % len(tint)], kind)
        elif item["type"] == "rows":          # форма, викладена рядами вздовж її контуру
            mask = paint(smooth(item["points"])) & (label == 0)     # лише видима частина
            depth = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            for ys, xs, k in split_rows(mask, depth, item["wide"] * s, item["long"] * s):
                part = np.zeros_like(mask)
                part[ys, xs] = True
                add(part, tint[min(k, len(tint) - 1)], kind)

    # Щілини між фігурами віддаємо сусідам, щоб шви були однакові
    figure = (label > 0).astype(np.uint8)
    free = figure == 0
    roomy = opened(free, scene.get("notch", 1.3) * s / 2)
    away = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5)
    grown = fill_gaps(label, label > 0)
    tight = free & ~roomy & (away < .7 * s)
    label[tight] = grown[tight]
    merge_small(label, names, 1, 1.3 * s * s, 0, LONG * s)

    # Тло хвилями: перший ряд повторює контур малюнка, далі наступні
    ground = scene["ground"]
    pad = round(5 * s)
    whole = np.pad(label > 0, pad)
    whole = (~opened(~whole, .8 * s)).astype(np.uint8)
    depth = cv2.distanceTransform(1 - whole, cv2.DIST_L2, 5)
    # біля фігури ряд точно повторює контур, а що далі - то плавніша хвиля
    near, far = cv2.GaussianBlur(depth, (0, 0), .25 * s), cv2.GaussianBlur(depth, (0, 0), 1.3 * s)
    mix = np.clip((depth / s - ground["wide"] * .8) / ground["wide"], 0, 1)
    depth = near * (1 - mix) + far * mix
    area = np.pad(label == 0, pad, constant_values=True)
    first = len(names)
    for ys, xs, k in split_rows(area, depth, ground["wide"] * s, ground["long"] * s, pad):
        inside = (ys >= pad) & (ys < pad + height) & (xs >= pad) & (xs < pad + width)
        ys, xs = ys[inside] - pad, xs[inside] - pad
        if not len(ys):
            continue
        part = np.zeros((np.ptp(ys) + 1, np.ptp(xs) + 1), np.uint8)
        part[ys - ys.min(), xs - xs.min()] = 1
        count, marks = cv2.connectedComponents(part, connectivity=4)
        for i in range(1, count):
            y, x = np.nonzero(marks == i)
            label[y + ys.min(), x + xs.min()] = len(names)
            names.append(ground["color"])
            kinds.append("Тло")
    merge_small(label, names, first, ground.get("small", 2.4) * s * s, (SHORT + SEAM) * s, (LONG + SEAM) * s, 1.2 * s)
    split_long(label, names, kinds, first, (LONG + SEAM + .2) * s)
    count = np.bincount(label.ravel(), minlength=len(names))
    crumbs = (label == 0) | np.isin(label, [i for i in range(first, len(names)) if count[i] and (
        count[i] < 1.5 * s * s or width_of(label[window(label, [i])] == i) < 1.05 * s)])
    grown = fill_gaps(np.where(crumbs, 0, label), ~crumbs)
    label[crumbs] = grown[crumbs]

    # Округлюємо шматки, даємо їм знову дорости одне до одного і лише тоді вирізаємо шов:
    # так він усюди однаковий, а краї лишаються плавними
    for _ in range(scene.get("settle", 2)):
        soft = np.zeros_like(label)
        for i in np.unique(label[label > 0]):
            box = window(label, [i])
            soft[box][soften(label[box] == i, SEAM * scale, scene.get("round", .6))] = i
        away = cv2.distanceTransform((soft == 0).astype(np.uint8), cv2.DIST_L2, 5)
        label = fill_gaps(soft, soft > 0)
        label[away > scene.get("reach", .3) * s] = 0
    result, palette, used = np.zeros(full[::-1], np.int32), [(0, 0, 0)], [0]
    for i in np.unique(label[label > 0]):
        box = window(label, [i])
        mask = soften(label[box] == i, SEAM * scale, .6)
        if mask.sum() < .5 * s * s:
            continue
        edge = cv2.copyMakeBorder(mask.astype(np.uint8) * 255, 9, 9, 9, 9, cv2.BORDER_REPLICATE)
        edge = cv2.GaussianBlur(cv2.resize(edge, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR), (0, 0), 3)
        edge = edge[9 * zoom:-9 * zoom, 9 * zoom:-9 * zoom] > 127
        top, left = box[0].start * zoom, box[1].start * zoom
        view = result[top:top + edge.shape[0], left:left + edge.shape[1]]
        view[edge[:view.shape[0], :view.shape[1]]] = len(palette)
        palette.append(tuple(np.clip(np.array(COLORS[names[i]]) + rng.uniform(-6, 6), 0, 255)))
        used.append(int(i))
    return result, palette, ["затирка"] + [names[i] for i in used[1:]], ["затирка"] + [kinds[i] for i in used[1:]]
