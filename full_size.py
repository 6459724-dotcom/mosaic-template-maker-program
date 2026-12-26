"""Етап 4: малюнок у натуральну величину, 200 точок на дюйм.

Картинку не розтягуємо (краї стали б розмиті), а запам'ятовуємо контур кожної
фігури в сантиметрах і малюємо її заново. Так само потім малюватимемо аркуші A4.
"""
import cv2
import numpy as np

from figures import GROUT_COLOR

DPI = 200
DOTS_PER_CM = DPI / 2.54
MAX_DOTS = 100_000_000   # більший малюнок одним файлом не зберігаємо: забракне пам'яті


def outlines(figure_map, palette, scale, rough=2.0):
    """Список фігур: (контури в сантиметрах, колір)."""
    zoom, result = 4, []
    for i in np.unique(figure_map):
        if i == 0:
            continue
        ys, xs = np.nonzero(figure_map == i)
        x, y = xs.min(), ys.min()
        mask = np.zeros((ys.max() - y + 1, xs.max() - x + 1), np.uint8)
        mask[ys - y, xs - x] = 1
        mask = cv2.resize(mask, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        # RETR_CCOMP знаходить і отвори, якщо фігура оточує інші
        lines, _ = cv2.findContours(np.pad(mask, 1), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        shapes = []
        for line in lines:
            line = cv2.approxPolyDP(line, zoom * rough, True)[:, 0]   # згладжує сходинки
            if len(line) >= 3:
                shapes.append(((line - 0.5) / zoom + (x, y)) / scale)
        if shapes:
            result.append((shapes, tuple(int(round(float(c))) for c in palette[i])))
    return result


def dots(cm):
    return round(cm * DOTS_PER_CM)


def draw_area(figures, left, top, width, height, grout=GROUT_COLOR):
    """Малює прямокутник ділянки (усе в сантиметрах) у натуральну величину."""
    picture = np.empty((dots(height), dots(width), 3), np.uint8)
    picture[:] = grout
    for shapes, color in figures:
        points = np.concatenate(shapes)
        if (points.max(0) < (left, top)).any() or (points.min(0) > (left + width, top + height)).any():
            continue
        # множимо на 16, щоб OpenCV врахував частки точки
        lines = [np.round(((s - (left, top)) * DOTS_PER_CM - 0.5) * 16).astype(np.int32) for s in shapes]
        cv2.fillPoly(picture, lines, color, cv2.LINE_AA, shift=4)
    return picture
