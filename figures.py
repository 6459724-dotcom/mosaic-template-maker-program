"""Спільне для обох шляхів: фігури плитки, шви під затирку, малювання.

Карта фігур - це таблиця чисел: 0 = шов (затирка), 1, 2, 3... = номер фігури.
"""
import cv2
import numpy as np

from pieces import fill_gaps

LONG_SIDE = 1600       # довша сторона робочого малюнка, у точках
GROUT_CM = 0.2         # ширина шва, см
GROUT_COLOR = (0, 0, 0)
TILE_CM = 15           # сторона цілої плитки: довшу фігуру з неї не вирізати
SMALL_CM = 0.6         # вужче за це важко відколоти кусачками


def canvas(width_cm, height_cm):
    """Розмір робочого малюнка і скільки точок в одному сантиметрі."""
    scale = LONG_SIDE / max(width_cm, height_cm)
    return round(width_cm * scale), round(height_cm * scale), scale


def straighten(mask, tolerance):
    """Рівний многокутник навколо плями: такі краї легше різати."""
    soft = cv2.GaussianBlur(np.pad(mask.astype(np.uint8) * 255, 6), (0, 0), 2)
    lines, _ = cv2.findContours((soft > 127).astype(np.uint8),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not lines:
        return None
    shape = cv2.approxPolyDP(max(lines, key=cv2.contourArea), tolerance, True)
    return shape - 6 if len(shape) >= 3 else None


def fit_together(found, reach, gap, min_area, tolerance, keep_parts=False):
    """Щільна укладка: фігури ростуть назустріч одна одній (не далі reach),
    між ними лишається рівний шов gap, краї стають прямими.
    keep_parts: якщо шов розрізав фігуру на частини, кожна стає окремим шматком.
    Повертає нову карту і список старих номерів: old[новий номер] = старий."""
    away = cv2.distanceTransform((found == 0).astype(np.uint8), cv2.DIST_L2, 5)
    grown = fill_gaps(found, found > 0)
    grown[away > reach] = 0

    edge = np.zeros(grown.shape, np.uint8)
    edge[:, 1:] |= (grown[:, 1:] != grown[:, :-1])
    edge[1:, :] |= (grown[1:, :] != grown[:-1, :])
    grown[cv2.dilate(edge, np.ones((gap, gap), np.uint8)) > 0] = 0

    result, old = np.zeros(grown.shape, np.int32), [0]
    pieces = []
    for i in np.unique(grown)[np.unique(grown) > 0]:
        mask = grown == i
        if keep_parts:
            count, marks, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
            pieces += [(i, marks == k) for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= min_area]
        elif mask.sum() >= min_area:
            pieces.append((i, mask))
    for i, mask in pieces:
        shape = straighten(mask, tolerance)
        if shape is None:
            continue
        flat = np.zeros(grown.shape, np.uint8)
        cv2.fillPoly(flat, [shape], 1)
        flat[(grown != i) & (grown != 0)] = 0   # не залазимо на сусідів
        flat[result > 0] = 0
        result[flat > 0] = len(old)
        old.append(int(i))
    return result, old


def measure(figure_map, scale):
    """Для кожної фігури: (номер, довжина см, ширина см)."""
    result = []
    for i in np.unique(figure_map):
        if i:
            ys, xs = np.nonzero(figure_map == i)
            points = np.column_stack([xs, ys]).astype(np.int32)
            sides = cv2.minAreaRect(points)[1]
            result.append((int(i), max(sides) / scale, min(sides) / scale))
    return result


def draw(figure_map, palette):
    """Кольорові фігури на чорній затирці. palette[i] - колір фігури i."""
    colors = np.array(palette, np.uint8)
    colors[0] = GROUT_COLOR
    return colors[figure_map]
