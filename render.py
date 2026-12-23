"""Draws a round as an animated WebP: both decision fields while they train."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT = str(Path(__file__).parent / "fonts" / "HankenGrotesk-SemiBold.ttf")
BG, INK, DIM = (5, 4, 12), (244, 241, 255), (167, 159, 208)
WINNER = {"quantum": (64, 222, 255), "classical": (247, 77, 204), "tie": (90, 80, 140)}
W, H, SIDE, GRID, TOP = 1200, 720, 410, 120, 198
LEFT = {"quantum": 56, "classical": 496}


def font(size):
    return ImageFont.truetype(FONT, size)


def field(logits):
    """Red for one class, blue for the other, a bright seam where the model is undecided."""
    p = 1 / (1 + np.exp(-np.clip(logits, -12, 12)))[..., None]
    a, b = np.array([255, 59, 79.0]), np.array([61, 128, 255.0])
    sure = np.abs(2 * p - 1)
    base = (a * (1 - p) + b * p) * (0.10 + 0.42 * sure**1.3)
    gy, gx = np.gradient(logits)
    seam = np.exp(-((logits / (np.hypot(gx, gy) + 1e-6)) / 0.9) ** 2)[..., None]
    return np.clip(base + seam * np.array([235, 228, 255.0]), 0, 255).astype(np.uint8)


def score(draw, history):
    x, wins = 948, {k: sum(r["winner"] == k for r in history) for k in WINNER}
    for y, key, label in ((250, "quantum", "quantum wins"), (360, "classical", "classical wins"), (470, "tie", "ties")):
        color = WINNER[key] if key != "tie" else DIM
        draw.text((x, y), str(wins[key]), font=font(64), fill=color, anchor="ls")
        draw.text((x, y + 32), label, font=font(24), fill=INK, anchor="ls")
    recent = history[-60:]
    draw.text((x, 550), "Latest rounds", font=font(21), fill=DIM, anchor="ls")
    for i, r in enumerate(recent[-24:]):
        cx, cy = x + 8 + (i % 8) * 26, 574 + (i // 8) * 26
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=WINNER[r["winner"]])


def render(history, paths, data, models, output, frames=44, hold=16):
    result, (x, y) = history[-1], data
    ticks = np.linspace(-1.35, 1.35, GRID)
    grid = np.stack(np.meshgrid(ticks, -ticks), -1).reshape(-1, 2)
    last = len(paths["quantum"]) - 1
    steps = [round(last * (i / (frames - 1)) ** 1.7) for i in range(frames)]
    base = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(base)
    for name, left in LEFT.items():
        draw.text((left, 180), f"{name.capitalize()} AI", font=font(32), fill=WINNER[name], anchor="ls")
        draw.text((left + SIDE, 180), f"{result[name]:.0%} correct", font=font(32), fill=INK, anchor="rs")
    draw.text((56, 78), "Can a quantum AI learn better than a classical one?", font=font(42), fill=INK, anchor="ls")
    draw.text((56, 116), "Both learn to tell red dots from blue dots. The colored areas are their guesses.", font=font(25), fill=DIM, anchor="ls")
    draw.text((56, 662), f"Round {result['round']}. A new one is played every night.", font=font(25), fill=DIM, anchor="ls")
    score(draw, history)
    dots = Image.new("RGBA", (SIDE * 2, SIDE * 2))
    pen = ImageDraw.Draw(dots)
    for (px, py), label in zip(x, y):
        cx, cy = (px + 1.35) / 2.7 * SIDE * 2, (1.35 - py) / 2.7 * SIDE * 2
        pen.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(120, 175, 255) if label > 0 else (255, 135, 145), outline=BG, width=3)
    dots = dots.resize((SIDE, SIDE), Image.LANCZOS)
    images = []
    for step in steps:
        image = base.copy()
        for name, left in LEFT.items():
            logits = np.asarray(models[name](paths[name][step], grid)).reshape(GRID, GRID)
            # Upsample the smooth logits, not the colors, so the seam stays sharp.
            big = np.asarray(Image.fromarray(logits.astype(np.float32)).resize((SIDE, SIDE), Image.BICUBIC))
            panel = Image.fromarray(field(big))
            glow = panel.filter(ImageFilter.GaussianBlur(9))
            panel = Image.fromarray(np.clip(np.asarray(panel).astype(int) + np.asarray(glow) * 0.45, 0, 255).astype(np.uint8))
            panel.paste(dots, (0, 0), dots)
            image.paste(panel, (left, TOP))
        images.append(image)
    images[0].save(output, save_all=True, append_images=images[1:], duration=[80] * (frames - 1) + [80 * hold], loop=0, quality=74, method=4)
