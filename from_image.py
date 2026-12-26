"""Шлях 1: знаходить фігури на зображенні за швами, контурами й кольором."""
import cv2
import numpy as np

from figures import GROUT_CM, straighten
from pieces import fill_gaps


def find_seams(rgb):
    """Точки, де проходить шов: темна лінія або різка зміна кольору."""
    smooth = cv2.bilateralFilter(rgb, 9, 30, 6)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    light = lab[..., 0]
    size = int(max(rgb.shape) * 0.02) | 1
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    around = cv2.morphologyEx(light, cv2.MORPH_CLOSE, brush)
    # порівнюємо з яскравістю поруч, щоб бачити шви і між темними фігурами
    seams = (around - light) > np.maximum(3.5, 0.11 * around)
    slope = np.zeros(light.shape, np.float32)
    for c in range(3):
        slope = np.maximum(slope, np.hypot(cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0),
                                           cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1)))
    seams |= slope > 26
    # темно-коричнева основа, що видно між плитками
    hue, sat, val = cv2.split(cv2.cvtColor(smooth, cv2.COLOR_RGB2HSV))
    seams |= ((hue < 14) | (hue > 168)) & (sat > 60) & (val < 175)
    return seams | (light < 12)


def separate(free, min_area):
    """Розділяє плями; якщо дві фігури злиплися вузьким місцем - розрізає там."""
    result = np.zeros(free.shape, np.int32)
    next_id = 1
    count, marks, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        box = np.s_[y:y + h, x:x + w]
        blob = marks[box] == i
        depth = cv2.distanceTransform(np.pad(blob.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        n, cores, core_stats, _ = cv2.connectedComponentsWithStats(
            (depth > 0.5 * depth.max()).astype(np.uint8))
        for j in range(1, n):
            if core_stats[j, cv2.CC_STAT_AREA] < min_area * 0.15:
                cores[cores == j] = 0
        local = fill_gaps(cores, cores > 0)
        for j in np.unique(local[blob]):
            part = blob & (local == j)
            if part.sum() >= min_area:
                result[box][part] = next_id
                next_id += 1
    return result


def figures_from_image(rgb, scale):
    """rgb вже робочого розміру. Повертає карту фігур і палітру."""
    min_area = rgb.shape[0] * rgb.shape[1] * 0.00006
    found = separate(~find_seams(rgb), min_area)

    # Повертаємо фігурам краї, які забрав шов, але не далі кількох точок
    reach = max(rgb.shape) * 0.004
    away = cv2.distanceTransform((found == 0).astype(np.uint8), cv2.DIST_L2, 5)
    grown = fill_gaps(found, found > 0)
    grown[away > reach] = 0

    # Вирізаємо між сусідами рівний шов потрібної ширини
    edge = np.zeros(grown.shape, np.uint8)
    edge[:, 1:] |= (grown[:, 1:] != grown[:, :-1])
    edge[1:, :] |= (grown[1:, :] != grown[:-1, :])
    gap = max(3, round(GROUT_CM * scale))
    # на дрібному зображенні широкий шов з'їв би фігури
    gap = min(gap, round(max(rgb.shape) * 0.004))
    grown[cv2.dilate(edge, np.ones((gap, gap), np.uint8)) > 0] = 0

    result, palette = np.zeros(grown.shape, np.int32), [(0, 0, 0)]
    for i in np.unique(grown)[1:]:
        mask = grown == i
        if mask.sum() < min_area * 0.6:
            continue
        shape = straighten(mask, tolerance=max(rgb.shape) * 0.0016)
        if shape is None:
            continue
        flat = np.zeros(grown.shape, np.uint8)
        cv2.fillPoly(flat, [shape], 1)
        flat[(grown != i) & (grown != 0)] = 0   # не залазимо на сусідів
        flat[result > 0] = 0
        result[flat > 0] = len(palette)
        palette.append(tuple(np.median(rgb[mask], axis=0)))
    return result, palette
