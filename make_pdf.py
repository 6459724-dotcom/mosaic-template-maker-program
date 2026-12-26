"""Етап 6: перша сторінка і збирання всіх сторінок в один PDF."""
from PIL import Image, ImageDraw

from full_size import DPI, dots
from sheets import A4, MARK, font


def first_page(preview, width_cm, height_cm, pieces, sheets):
    """Кольоровий малюнок, розмір і коротка інструкція."""
    page = Image.new("RGB", (dots(A4[0]), dots(A4[1])), "white")
    draw = ImageDraw.Draw(page)
    left, y = dots(1.5), dots(1.4)
    draw.text((left, y), "Шаблон мозаїки", font=font(0.9), fill="black")
    y += dots(1.5)
    draw.text((left, y), f"Ширина {width_cm:g} см,  висота {height_cm:g} см", font=font(0.55), fill="black")
    y += dots(0.9)
    draw.text((left, y), f"Шматків плитки: {pieces}     Аркушів A4 з малюнком: {sheets}",
              font=font(0.42), fill="black")
    y += dots(1.0)

    small = preview.copy()
    small.thumbnail((page.width - 2 * left, dots(13)), Image.LANCZOS)
    page.paste(small, ((page.width - small.width) // 2, y))
    y += small.height + dots(0.8)

    draw.text((left, y), "Як користуватися", font=font(0.5), fill="black")
    y += dots(0.95)
    steps = [
        ("Друкуй у масштабі 100% («Фактичний розмір»),", "не «Вмістити на сторінку»."),
        ("Спершу надрукуй один аркуш і виміряй лінійкою рожевий квадрат:", "має бути рівно 50 × 50 мм."),
    ]
    if sheets > 1:
        steps.append(("Розклади аркуші за номерами. Зайве біле поле зліва і зверху відріж",
                      "і поклади край на рожевий пунктир сусіднього аркуша. Склей."))
    steps += [
        ("Наколи шматки за сторінкою «Заготовки» і розклади їх на шаблоні.",),
        ("Приклей плитку до основи, а чорні проміжки заповни затиркою.",),
    ]
    for number, lines in enumerate(steps, 1):
        draw.text((left, y), f"{number}.", font=font(0.4), fill=MARK)
        for line in lines:
            draw.text((left + dots(0.8), y), line, font=font(0.4), fill="black")
            y += dots(0.6)
        y += dots(0.12)
    return page


def save_pdf(path, pages):
    """Дописує сторінки по одній, щоб великий шаблон не забрав усю пам'ять."""
    count = 0
    for page in pages:
        page.save(path, "PDF", resolution=DPI, append=count > 0, quality=93, subsampling=0,
                  title="Шаблон мозаїки")
        count += 1
    return count
