"""Спільне для обох шляхів: фігури плитки, шви під затирку, малювання.

Карта фігур - це таблиця чисел: 0 = шов (затирка), 1, 2, 3... = номер фігури.
"""
import cv2
import numpy as np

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
