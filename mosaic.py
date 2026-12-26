"""Шаблон мозаїки. Готові етапи 2 (квадрат) і 3 (контури шматків).

Запуск: python mosaic.py romashky.jpg
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from pieces import draw, make_pieces

OUTPUT_DIR = Path("output")


def open_image(path):
    """Відкриває JPG або PNG. Прозорий фон стає білим."""
    with Image.open(path, formats=["JPEG", "PNG"]) as src:
        img = ImageOps.exif_transpose(src)  # фото з телефона не ляже набік
        img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(background, img).convert("RGB")


def crop_to_square(img):
    """Вирізає найбільший квадрат із середини."""
    side = min(img.size)
    left = (img.width - side) // 2
    top = (img.height - side) // 2
    return img.crop((left, top, left + side, top + side))


def main():
    if len(sys.argv) != 2:
        sys.exit("Напиши так: python mosaic.py romashky.jpg")
    path = Path(sys.argv[1])
    if not path.is_file():
        sys.exit(f"Не знайшов файл: {path}")
    try:
        img = open_image(path)
    except OSError:
        sys.exit(f"Не вдалося відкрити {path}. Потрібна картинка JPG або PNG.")

    square = crop_to_square(img)
    OUTPUT_DIR.mkdir(exist_ok=True)
    result = OUTPUT_DIR / "2_square.png"
    square.save(result)
    print(f"Було:  {img.width} x {img.height} точок")
    print(f"Стало: {square.width} x {square.height} точок")
    print(f"Збережено: {result}")

    pieces, colors, palette = make_pieces(np.array(square))
    result = OUTPUT_DIR / "3_contours.png"
    Image.fromarray(draw(pieces, colors, palette)).save(result)
    print(f"Шматків: {len(np.unique(pieces))}, кольорів: {len(palette)}")
    print(f"Збережено: {result}")


if __name__ == "__main__":
    main()
