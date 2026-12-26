"""Шаблон мозаїки. Готові етапи 2 (обрізання), 3 (фігури та шви),
4 (натуральна величина), 5 (аркуші A4), 6 (один PDF), 7 (що купити) і сторінка «Заготовки».

Із зображення:  python mosaic.py romashky.jpg 30        (30 x 30 см)
За описом:      python mosaic.py opys_kvity.json 60 40  (ширина 60, висота 40 см)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from blanks import blanks_pages, make_piles
from figures import SMALL_CM, TILE_CM, canvas, draw, measure
from flow import GROUT, flow_figures
from from_description import figures_from_description
from from_image import figures_from_image
from full_size import DPI, MAX_DOTS, dots, draw_area, outlines
from make_pdf import first_page, save_pdf
from sheets import make_sheets, plan
from shopping import count_colors, shopping_page

OUTPUT_DIR = Path("output")


def open_image(path):
    """Відкриває JPG або PNG. Прозорий фон стає білим."""
    with Image.open(path, formats=["JPEG", "PNG"]) as src:
        img = ImageOps.exif_transpose(src)  # фото з телефона не ляже набік
        img = img.convert("RGBA")
    background = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(background, img).convert("RGB")


def crop_to_shape(img, width, height):
    """Вирізає із середини найбільший шматок із пропорціями ділянки."""
    w = min(img.width, round(img.height * width / height))
    h = min(img.height, round(img.width * height / width))
    left, top = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def read_size(words):
    try:
        sizes = [float(w.replace(",", ".")) for w in words]
    except ValueError:
        sizes = []
    if len(sizes) not in (1, 2) or not all(5 <= s <= 500 for s in sizes):
        sys.exit("Напиши так: python mosaic.py romashky.jpg 30  або  python mosaic.py romashky.jpg 60 40\n"
                 "Розмір - у сантиметрах, від 5 до 500.")
    return sizes[0], sizes[-1]


def main():
    width_cm, height_cm = read_size(sys.argv[2:])
    path = Path(sys.argv[1])
    if not path.is_file():
        sys.exit(f"Не знайшов файл: {path}")
    width, height, scale = canvas(width_cm, height_cm)
    OUTPUT_DIR.mkdir(exist_ok=True)

    flowing = False
    if path.suffix.lower() == ".json":
        try:
            scene = json.loads(path.read_text(encoding="utf-8"))
            flowing = scene.get("style") == "flow"
            if flowing:
                figure_map, palette, names, kinds = flow_figures(scene, width, height, scale)
            else:
                figure_map, palette, names, kinds = figures_from_description(path, width, height, scale)
        except (ValueError, KeyError) as error:
            sys.exit(f"Помилка в описі {path}: {error}")
    else:
        try:
            img = open_image(path)
        except OSError:
            sys.exit(f"Не вдалося відкрити {path}. Потрібна картинка JPG або PNG.")
        img = crop_to_shape(img, width_cm, height_cm)
        img.save(OUTPUT_DIR / "2_crop.png")
        smaller = img.width > width
        rgb = cv2.resize(np.array(img), (width, height),
                         interpolation=cv2.INTER_AREA if smaller else cv2.INTER_CUBIC)
        figure_map, palette = figures_from_image(rgb, scale)
        names = kinds = None

    result = OUTPUT_DIR / "3_figures.png"
    Image.fromarray(draw(figure_map, palette)).save(result)
    sizes = measure(figure_map, scale)
    big = [s for s in sizes if s[1] > TILE_CM]
    small = [s for s in sizes if s[2] < SMALL_CM]
    print(f"Ділянка: {width_cm:g} x {height_cm:g} см, фігур: {len(sizes)}")
    print(f"Більші за плитку {TILE_CM} см: {len(big)}")
    print(f"Дуже дрібні, вужчі за {SMALL_CM} см: {len(small)}")
    print(f"Збережено: {result}")

    figures = outlines(figure_map, palette, scale, .6 if flowing else 2.0)
    if flowing and dots(width_cm) * dots(height_cm) <= MAX_DOTS:     # два файли: кольоровий і контурний
        white = [(shapes, (255, 255, 255)) for shapes, _ in figures]
        for word, shown, grout_color in (("kolir", figures, GROUT), ("kontur", white, (0, 0, 0))):
            result = OUTPUT_DIR / f"{path.stem}_{word}_{width_cm:g}x{height_cm:g}.png"
            Image.fromarray(draw_area(shown, 0, 0, width_cm, height_cm, grout_color)).save(result, dpi=(DPI, DPI))
            print(f"Збережено: {result}")
    wide, high = dots(width_cm), dots(height_cm)
    print(f"Натуральна величина: {wide} x {high} точок, {DPI} на дюйм")
    result = OUTPUT_DIR / "4_full_size.png"
    if wide * high > MAX_DOTS:
        print("Для одного файлу завелика, тому малюю одразу аркушами")
        result.unlink(missing_ok=True)   # щоб не лишився файл від іншого розміру
    else:
        Image.fromarray(draw_area(figures, 0, 0, width_cm, height_cm)).save(result, dpi=(DPI, DPI))
        print(f"Збережено: {result}")

    _, _, cols, rows = plan(width_cm, height_cm)

    colors, grout = count_colors(figure_map, palette, names, scale)

    def pages():
        preview = Image.fromarray(draw(figure_map, palette))
        yield first_page(preview, width_cm, height_cm, len(sizes), cols * rows)
        for _, _, _, page in make_sheets(figures, width_cm, height_cm):
            yield page
        yield shopping_page(colors, grout)
        yield from blanks_pages(make_piles(colors, figures, [s[0] for s in sizes], kinds))

    result = OUTPUT_DIR / f"shablon_{path.stem}_{width_cm:g}x{height_cm:g}.pdf"
    try:
        count = save_pdf(result, pages())
    except PermissionError:
        sys.exit(f"Не можу записати {result}. Закрий цей файл в інших програмах і спробуй ще раз.")
    print(f"Аркушів A4: {cols * rows}")
    print(f"Кольорів плитки: {len(colors)}")
    print(f"Готовий PDF: {result}, сторінок: {count}")


if __name__ == "__main__":
    main()
