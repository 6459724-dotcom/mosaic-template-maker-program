"""Будь-які предмети: контур за точками і способи поділити його на шматки.

Координати точок предмета: (0, 0) - його центр, 1 - його розмір; y росте вниз.
"""
import math

import cv2
import numpy as np

from pieces import cluster, fill_gaps, nearest


def smooth(points, steps=12):
    """Плавна замкнена лінія через задані точки."""
    p = np.array(points, float)
    before, after, later = np.roll(p, 1, 0), np.roll(p, -1, 0), np.roll(p, -2, 0)
    t = np.linspace(0, 1, steps, endpoint=False)[:, None, None]
    curve = 0.5 * (2 * p + (after - before) * t + (2 * before - 5 * p + 4 * after - later) * t ** 2
                   + (3 * p - before - 3 * after + later) * t ** 3)
    return curve.transpose(1, 0, 2).reshape(-1, 2)


def outline(item):
    """Контур предмета: коло radius або точки points (sharp - без заокруглень)."""
    if "radius" in item:
        cx, cy = item.get("center_at", (0, 0))
        a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        return np.column_stack([cx + item["radius"] * np.cos(a), cy + item["radius"] * np.sin(a)])
    points = np.array(item["points"], float)
    return points if item.get("sharp") else smooth(points)


def cells(u, v, piece, item):
    """Шматки неправильної форми."""
    points = np.column_stack([u, v]).astype(np.float32)
    count = max(1, round(len(u) * item["_dot"] ** 2 / piece ** 2))
    if len(points) <= count:
        return np.zeros(len(u), int), np.zeros(len(u), int)
    label = nearest(points, cluster(points, count))
    return label, label


def rays(u, v, piece, item):
    """Промені з точки origin: плавці, крила, сонце, пелюстки."""
    ox, oy = item.get("origin", (0, 0))
    angle = np.arctan2(v - oy, u - ox)
    middle = math.atan2(np.sin(angle).mean(), np.cos(angle).mean())
    angle = (angle - middle + math.pi) % (2 * math.pi)
    label = ((angle - angle.min()) / (np.ptp(angle) + 1e-6) * item.get("count", 5)).astype(int)
    return label, label


def scales(u, v, piece, item):
    """Луска або пір'я: ряди півкіл, що накривають одне одного в бік -u."""
    label, column = np.full(len(u), -1), np.zeros(len(u), int)
    step, r = piece * .62, piece * .62
    first, last = math.floor(u.min() / step) - 1, math.ceil(u.max() / step) + 2
    low, high = math.floor(v.min() / piece) - 1, math.ceil(v.max() / piece) + 2
    for i in range(first, last):                 # ближчі до голови лягають зверху
        for j in range(low, high):
            cu, cv = i * step, (j + (i % 2) / 2) * piece
            inside = (((u - cu) / 1.15) ** 2 + (v - cv) ** 2 < r * r) | \
                     ((u > cu) & (u < cu + step) & (abs(v - cv) < piece / 2))
            label[inside], column[inside] = (i - first) * 1000 + (j - low), i - first
    return label, column


def waves(u, v, piece, item):
    """Хвилясті смуги, поділені на довгі шматки."""
    bend, length = item.get("bend", .06), item.get("length", piece * 2.6)
    turns = u * 2 * math.pi / item.get("period", .8)
    # хвиля поступово зсувається донизу, тому смуги то ширші, то вужчі
    line = v + bend * np.sin(turns + v * 5) + bend * .4 * np.sin(turns * 1.7 + 1 - v * 4)
    band = np.floor(line / piece).astype(int)
    # шви навскоси і зсунуті між смугами, щоб не було схоже на цеглу
    slant = item.get("slant", 0) * (line - band * piece) * np.where(band % 2, 1, -1)
    along = np.floor((u + slant) / length + band * .43 + .25 * np.sin(band * 2.4)).astype(int)
    return (band - band.min()) * 1000 + along - along.min(), band - band.min()


def stripes(u, v, piece, item):
    """Рівні ряди: стіна, дах, дошки, небо."""
    return waves(u, v, piece, {**item, "bend": 0, "slant": 0})


def feathers(u, v, piece, item):
    """Видовжені шматки, що течуть уздовж лінії spine: груди птаха, шерсть, вода навколо предмета."""
    spine = np.array(item["spine"], float)
    ends = np.linspace(0, len(spine) - 1, 160)
    line = np.column_stack([np.interp(ends, range(len(spine)), spine[:, k]) for k in (0, 1)])
    for _ in range(12):      # округлюємо злами лінії
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
    way = np.gradient(line, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    passed = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    near = nearest(np.column_stack([u, v]).astype(np.float32), line.astype(np.float32))
    du, dv = u - line[near, 0], v - line[near, 1]
    along = passed[near] + du * way[near, 0] + dv * way[near, 1]
    across = -du * way[near, 1] + dv * way[near, 0]
    # центри шматків у шаховому порядку, трохи зсунуті, щоб не було механічно
    long = piece * item.get("stretch", 2.0)
    rng = np.random.default_rng(item.get("seed", 2))
    rows = np.arange(math.floor(along.min() / (long / 2)) - 1, math.ceil(along.max() / (long / 2)) + 2)
    cols = np.arange(math.floor(across.min() / piece) - 1, math.ceil(across.max() / piece) + 2)
    seeds = np.array([(i * long / 2, (j + (i % 2) / 2) * piece) for i in rows for j in cols])
    seeds += rng.uniform(-1, 1, seeds.shape) * (long * .05, piece * .06)
    ratio = piece / long * 1.12
    label = nearest(np.column_stack([along * ratio, across]).astype(np.float32),
                    (seeds * (ratio, 1)).astype(np.float32))
    return label, label // len(cols)


PATTERNS = {"feathers": feathers, "cells": cells, "rays": rays, "scales": scales, "waves": waves, "stripes": stripes}


def split_area(mask, item, x, y, size, angle, flip, piece_dots):
    """Ділить пляму на шматки. Видає (маска шматка, номер кольору)."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return
    c, s = math.cos(angle), math.sin(angle)
    dx, dy = (xs + .5 - x) / size, (ys + .5 - y) / size
    u, v = (dx * c + dy * s) * (-1 if flip else 1), -dx * s + dy * c
    label, tone = PATTERNS[item.get("pattern", "cells")](
        u, v, piece_dots / size, {**item, "_dot": 1 / size})
    top, left = ys.min(), xs.min()
    box = np.zeros((np.ptp(ys) + 1, np.ptp(xs) + 1), np.int32)
    tones = box.copy()
    box[ys - top, xs - left] = label + 1
    tones[ys - top, xs - left] = tone

    # Крихти, що утворилися по краях, приєднуємо до сусіднього шматка
    parts, number = np.zeros_like(box), 0
    smallest = item.get("smallest", .22) * piece_dots ** 2
    for value in np.unique(box[box > 0]):
        count, marks, stats, _ = cv2.connectedComponentsWithStats((box == value).astype(np.uint8), connectivity=4)
        for k in range(1, count):
            if stats[k, cv2.CC_STAT_AREA] >= smallest:
                number += 1
                parts[marks == k] = number
    if number == 0:
        parts[box > 0] = 1
    parts = fill_gaps(parts, parts > 0)
    parts[box == 0] = 0
    for k in np.unique(parts[parts > 0]):
        small = parts == k
        full = np.zeros(mask.shape, bool)
        full[top:top + box.shape[0], left:left + box.shape[1]] = small
        yield full, int(np.bincount(tones[small]).argmax())
