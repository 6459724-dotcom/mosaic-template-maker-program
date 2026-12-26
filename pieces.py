"""Етап 3: ділить малюнок на шматки плитки й малює чорні шви."""
import cv2
import numpy as np

WORK_SIZE = 1200      # усі розрахунки робимо на квадраті такого розміру, у точках
TILES_ACROSS = 20     # скільки шматків в одному ряду (для 30 см це шматок ~1,5 см)
MAX_COLORS = 8        # не більше стількох кольорів плитки
SAME_COLOR = 14       # кольори, ближчі за це число, вважаємо одним
SEAM = 3              # товщина чорної лінії, у точках


def nearest(points, centers):
    """Для кожної точки - номер найближчого центру."""
    result = np.empty(len(points), np.int32)
    norms = (centers ** 2).sum(1)
    for i in range(0, len(points), 50_000):
        part = points[i:i + 50_000]
        result[i:i + 50_000] = np.argmin(norms - 2 * part @ centers.T, axis=1)
    return result


def cluster(points, count, sample=20_000):
    """Знаходить count центрів, рівномірно розкладених по точках."""
    if len(points) > sample:
        points = points[np.random.default_rng(1).choice(len(points), sample, replace=False)]
    cv2.setRNGSeed(1)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.1)
    return cv2.kmeans(points, count, None, stop, 2, cv2.KMEANS_PP_CENTERS)[2]


def fill_gaps(labels, known):
    """Точки, де known == False, отримують значення найближчої відомої точки."""
    if known.all() or not known.any():
        return labels
    _, index = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(index.max() + 1, labels.dtype)
    lookup[index[known]] = labels[known]
    return lookup[index]


def components(mask):
    """Окремі суцільні ділянки маски: (маска ділянки, площа)."""
    count, marks, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=4)
    for i in range(1, count):
        yield marks == i, stats[i, cv2.CC_STAT_AREA]


def reduce_colors(rgb, min_area):
    """Повертає карту кольорів (номер для кожної точки) і палітру RGB."""
    smooth = cv2.bilateralFilter(rgb, 9, 40, 9)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    centers = list(cluster(lab, MAX_COLORS))
    kept = []
    for c in centers:
        if all(np.linalg.norm(c - k) >= SAME_COLOR for k in kept):
            kept.append(c)
    colors = nearest(lab, np.array(kept)).reshape(rgb.shape[:2])

    # Прибираємо тоненькі смужки на межах і дрібні крихти
    known = np.zeros(colors.shape, bool)
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for i in range(len(kept)):
        mask = cv2.morphologyEx((colors == i).astype(np.uint8), cv2.MORPH_OPEN, brush)
        for part, area in components(mask):
            if area >= min_area:
                known |= part
    colors = fill_gaps(colors, known)

    used = np.unique(colors)
    palette = np.array([np.median(rgb[colors == i], axis=0) for i in used], np.uint8)
    return np.searchsorted(used, colors), palette


def split_pieces(colors, tile):
    """Ділить кожну кольорову ділянку на шматки розміром приблизно tile."""
    pieces = np.zeros(colors.shape, np.int32)
    next_id = 1
    for color in np.unique(colors):
        for region, area in components(colors == color):
            padded = np.pad(region.astype(np.uint8), 1)
            width = 2 * cv2.distanceTransform(padded, cv2.DIST_L2, 5).max()
            count = max(1, round(area / (tile * min(tile, width))))
            ys, xs = np.nonzero(region)
            points = np.column_stack([xs, ys]).astype(np.float32)
            local = np.zeros(colors.shape, np.int32)
            local[ys, xs] = nearest(points, cluster(points, count)) + 1

            # Якщо шматок розірвався, малі уламки віддаємо сусідам
            known = np.zeros(colors.shape, bool)
            final = np.zeros(colors.shape, np.int32)
            for i in range(1, count + 1):
                parts = sorted(components(local == i), key=lambda p: -p[1])
                for n, (part, size) in enumerate(parts):
                    if n == 0 or size >= tile * tile * 0.25:
                        final[part] = next_id
                        known |= part
                        next_id += 1
            # сусід завжди з цієї ж ділянки, тому кольори не змішуються
            inside = fill_gaps(final, known)
            pieces[region] = inside[region]
    return pieces


def draw(pieces, colors, palette):
    """Кольоровий малюнок із чорними швами."""
    edge = np.zeros(pieces.shape, np.uint8)
    edge[:, 1:] |= pieces[:, 1:] != pieces[:, :-1]
    edge[1:, :] |= pieces[1:, :] != pieces[:-1, :]
    edge = cv2.dilate(edge, np.ones((SEAM, SEAM), np.uint8))
    edge[:SEAM] = edge[-SEAM:] = 1
    edge[:, :SEAM] = edge[:, -SEAM:] = 1
    picture = palette[colors]
    picture[edge > 0] = 0
    return picture


def make_pieces(square):
    """Головна функція етапу: квадрат RGB -> (шматки, кольори, палітра)."""
    shrink = square.shape[0] > WORK_SIZE
    rgb = cv2.resize(square, (WORK_SIZE, WORK_SIZE),
                     interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    tile = WORK_SIZE / TILES_ACROSS
    colors, palette = reduce_colors(rgb, min_area=tile * tile * 0.12)
    return split_pieces(colors, tile), colors, palette
