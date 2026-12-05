"""Generate rich shaded 2.5D sprite sheets, Phaser 3 texture atlas, river water tile, and card art."""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFilter


OUT_DIR = Path("frontend/public/assets")
CARDS_DIR = OUT_DIR / "cards"

TEAM_PALETTES = {
    "blue": {
        "primary": (48, 146, 245, 255),
        "dark": (24, 78, 152, 255),
        "light": (128, 206, 255, 255),
        "trim": (245, 200, 74, 255),
        "glow": (80, 210, 255, 200),
    },
    "red": {
        "primary": (232, 68, 82, 255),
        "dark": (142, 30, 42, 255),
        "light": (255, 136, 142, 255),
        "trim": (250, 192, 68, 255),
        "glow": (255, 110, 90, 200),
    },
}


def _ellipse(draw: ImageDraw.ImageDraw, cx: float, cy: float, rx: float, ry: float, fill, outline=None, width: int = 2):
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill, outline=outline, width=width)


def _draw_shadow(img: Image.Image, cx: int, cy: int, rx: int, ry: int) -> None:
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(sh)
    _ellipse(d, cx, cy, rx, ry, (10, 14, 22, 115))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=2.2))
    img.alpha_composite(sh)


def _draw_knight(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 32, 34
    bob = math.sin(frame * 1.3) * (2.0 if state == "walk" else 1.0)
    stride = math.sin(frame * 1.1) * 5.0 if state == "walk" else 0.0
    if state == "death":
        alpha_scale = max(0.2, 1.0 - frame * 0.2)
        _draw_shadow(img, cx, cy + 12, int(16 * alpha_scale), 7)
        _ellipse(d, cx, cy + 8 + frame * 2, 13 * alpha_scale, 7 * alpha_scale, p["dark"], (20, 24, 34, 200))
        return

    _draw_shadow(img, cx, cy + 16, 15, 7)
    # Boots / stride
    _ellipse(d, cx - 6, cy + 11 + stride * 0.5, 4.5, 5, (55, 42, 32, 255), (20, 22, 28, 255))
    _ellipse(d, cx + 6, cy + 11 - stride * 0.5, 4.5, 5, (55, 42, 32, 255), (20, 22, 28, 255))
    # Armored torso + cape
    _ellipse(d, cx, cy + 3 + bob, 13, 12, p["primary"], (22, 26, 36, 255), 2)
    _ellipse(d, cx - 8, cy + 1 + bob, 5, 6, (180, 192, 210, 255), (30, 35, 45, 255))
    _ellipse(d, cx + 8, cy + 1 + bob, 5, 6, (180, 192, 210, 255), (30, 35, 45, 255))
    # Shield on left
    _ellipse(d, cx - 12, cy + 2 + bob, 6.5, 8.5, p["dark"], p["trim"], 2)
    _ellipse(d, cx - 12, cy + 2 + bob, 2.8, 4.0, p["trim"])
    # Sword on right (swings on attack)
    ang = (-1.1 + frame * 0.65) if state == "attack" else (-0.4 + math.sin(frame) * 0.1)
    sx, sy = cx + 11, cy + bob
    ex, ey = sx + math.cos(ang) * 18, sy + math.sin(ang) * 18
    d.line([(sx, sy), (ex, ey)], fill=(230, 238, 250, 255), width=4)
    d.line([(sx - 2, sy - 2), (sx + 4, sy + 4)], fill=p["trim"], width=3)
    if state == "attack" and frame in (2, 3):
        d.arc([cx - 6, cy - 22, cx + 26, cy + 10], -90, 35, fill=(255, 240, 165, 210), width=3)
    # Helm & plume
    _ellipse(d, cx, cy - 8 + bob, 9.5, 9.5, (195, 205, 220, 255), (24, 28, 38, 255), 2)
    d.rectangle([cx - 5, cy - 10 + bob, cx + 5, cy - 6 + bob], fill=(28, 32, 44, 255))
    _ellipse(d, cx, cy - 17 + bob, 4, 5, p["primary"], p["trim"], 1)


def _draw_archers(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 32, 34
    if state == "death":
        _draw_shadow(img, cx, cy + 12, 12, 6)
        _ellipse(d, cx, cy + 10 + frame * 2, 10, 5, p["dark"])
        return
    bob = math.sin(frame * 1.4) * (1.8 if state == "walk" else 0.8)
    stride = math.sin(frame * 1.2) * 4.5 if state == "walk" else 0.0
    _draw_shadow(img, cx, cy + 15, 13, 6)
    _ellipse(d, cx - 4, cy + 10 + stride * 0.5, 3.8, 4.5, (62, 46, 36, 255))
    _ellipse(d, cx + 4, cy + 10 - stride * 0.5, 3.8, 4.5, (62, 46, 36, 255))
    # Cloak & tunic
    d.polygon([(cx - 11, cy + 10 + bob), (cx + 11, cy + 10 + bob), (cx + 7, cy - 5 + bob), (cx - 7, cy - 5 + bob)], fill=p["primary"], outline=(24, 28, 36, 255))
    # Quiver
    d.line([(cx + 6, cy - 8 + bob), (cx + 11, cy + 4 + bob)], fill=(140, 92, 52, 255), width=4)
    # Hooded head
    _ellipse(d, cx, cy - 9 + bob, 8.5, 8.5, p["dark"], (24, 28, 36, 255), 2)
    _ellipse(d, cx, cy - 8 + bob, 5.5, 5.5, (242, 206, 178, 255))
    # Bow
    pull = 4 if (state == "attack" and frame in (1, 2)) else 0
    d.arc([cx - 17, cy - 12 + bob, cx - 2, cy + 8 + bob], 100, 260, fill=(212, 155, 82, 255), width=3)
    d.line([(cx - 10, cy - 11 + bob), (cx - 10 + pull, cy - 2 + bob), (cx - 10, cy + 7 + bob)], fill=(235, 240, 248, 220), width=1)
    if state == "attack" and frame <= 2:
        d.line([(cx - 18 + pull, cy - 2 + bob), (cx - 4 + pull, cy - 2 + bob)], fill=(245, 225, 140, 255), width=2)


def _draw_giant(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 48, 50
    if state == "death":
        _draw_shadow(img, cx, cy + 18, 22, 10)
        _ellipse(d, cx, cy + 12 + frame * 2, 20, 10, (110, 74, 52, 210))
        return
    bob = math.sin(frame * 1.1) * (3.0 if state == "walk" else 1.2)
    stride = math.sin(frame * 1.0) * 6.0 if state == "walk" else 0.0
    _draw_shadow(img, cx, cy + 24, 25, 11)
    # Heavy boots
    _ellipse(d, cx - 10, cy + 18 + stride * 0.5, 7, 7, (68, 48, 34, 255), (20, 22, 28, 255), 2)
    _ellipse(d, cx + 10, cy + 18 - stride * 0.5, 7, 7, (68, 48, 34, 255), (20, 22, 28, 255), 2)
    # Massive leather coat & belt
    _ellipse(d, cx, cy + 2 + bob, 22, 18, (148, 92, 54, 255), (28, 22, 18, 255), 2)
    d.rectangle([cx - 20, cy + 6 + bob, cx + 20, cy + 12 + bob], fill=p["dark"], outline=p["trim"])
    _ellipse(d, cx, cy + 9 + bob, 5, 4, p["trim"])
    # Broad shoulders & fists (slam down on attack)
    slam = (math.sin(frame * 0.9) * 10) if state == "attack" else 0
    _ellipse(d, cx - 22, cy - 2 + bob - slam * 0.6, 8.5, 10, (226, 178, 146, 255), (30, 24, 20, 255), 2)
    _ellipse(d, cx + 22, cy - 2 + bob + slam * 0.8, 8.5, 10, (226, 178, 146, 255), (30, 24, 20, 255), 2)
    # Team shoulder cloth
    _ellipse(d, cx - 14, cy - 10 + bob, 8, 6, p["primary"], p["trim"], 2)
    # Head + bushy beard
    _ellipse(d, cx, cy - 16 + bob, 12, 12, (228, 182, 148, 255), (30, 24, 20, 255), 2)
    _ellipse(d, cx, cy - 10 + bob, 10, 7, (175, 92, 46, 255))


def _draw_skeleton(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 32, 34
    if state == "death":
        for ox, oy in ((-8, 6), (6, 8), (0, 2)):
            _ellipse(d, cx + ox * (1 + frame * 0.25), cy + 10 + oy, 4, 3, (230, 234, 242, 220))
        return
    bob = math.sin(frame * 1.7) * (2.5 if state == "walk" else 1.0)
    _draw_shadow(img, cx, cy + 14, 10, 5)
    # Ribcage + bone limbs
    d.line([(cx, cy - 3 + bob), (cx, cy + 8 + bob)], fill=(235, 238, 245, 255), width=4)
    for ry in (-1, 3):
        d.line([(cx - 6, cy + ry + bob), (cx + 6, cy + ry + bob)], fill=(220, 225, 235, 255), width=2)
    _ellipse(d, cx, cy + 2 + bob, 6, 4, p["primary"])
    # Sword
    ang = (-1.3 + frame * 0.7) if state == "attack" else -0.3
    d.line([(cx + 7, cy + bob), (cx + 7 + math.cos(ang) * 13, cy + bob + math.sin(ang) * 13)], fill=(195, 206, 222, 255), width=3)
    # Skull
    _ellipse(d, cx, cy - 10 + bob, 8, 8, (242, 244, 248, 255), (26, 28, 34, 255), 2)
    _ellipse(d, cx - 3, cy - 10 + bob, 2, 2.2, (22, 24, 32, 255))
    _ellipse(d, cx + 3, cy - 10 + bob, 2, 2.2, (22, 24, 32, 255))


def _draw_iron_sentinel(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 32, 34
    if state == "death":
        _draw_shadow(img, cx, cy + 14, 16, 7)
        _ellipse(d, cx, cy + 10 + frame * 2, 13, 7, (55, 62, 78, 220), p["glow"])
        return
    bob = math.sin(frame * 1.2) * (2.0 if state == "walk" else 0.9)
    _draw_shadow(img, cx, cy + 16, 16, 7)
    # Heavy mecha torso
    d.polygon([(cx - 14, cy + 10 + bob), (cx + 14, cy + 10 + bob), (cx + 16, cy - 4 + bob), (cx - 16, cy - 4 + bob)], fill=(48, 56, 72, 255), outline=(18, 22, 30, 255))
    _ellipse(d, cx, cy + 2 + bob, 5, 5, p["glow"], p["trim"], 1)
    # Horned helm + glowing visor
    _ellipse(d, cx, cy - 10 + bob, 10, 9.5, (64, 74, 94, 255), (18, 22, 30, 255), 2)
    d.polygon([(cx - 10, cy - 12 + bob), (cx - 16, cy - 22 + bob), (cx - 5, cy - 16 + bob)], fill=(185, 198, 218, 255))
    d.polygon([(cx + 10, cy - 12 + bob), (cx + 16, cy - 22 + bob), (cx + 5, cy - 16 + bob)], fill=(185, 198, 218, 255))
    d.rectangle([cx - 6, cy - 11 + bob, cx + 6, cy - 8 + bob], fill=p["glow"])
    # Energy greatsword
    ang = (-1.4 + frame * 0.72) if state == "attack" else -0.5
    sx, sy = cx + 13, cy + bob
    ex, ey = sx + math.cos(ang) * 21, sy + math.sin(ang) * 21
    d.line([(sx, sy), (ex, ey)], fill=(130, 235, 255, 255), width=5)
    d.line([(sx, sy), (ex, ey)], fill=(235, 250, 255, 255), width=2)


def _draw_spear_raider(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 32, 34
    if state == "death":
        _ellipse(d, cx, cy + 12 + frame * 2, 10, 5, (85, 145, 78, 200))
        return
    bob = math.sin(frame * 1.6) * (2.2 if state == "walk" else 1.0)
    _draw_shadow(img, cx, cy + 14, 11, 5)
    d.polygon([(cx - 10, cy + 10 + bob), (cx + 10, cy + 10 + bob), (cx + 6, cy - 4 + bob), (cx - 6, cy - 4 + bob)], fill=p["primary"], outline=(22, 26, 34, 255))
    _ellipse(d, cx, cy - 9 + bob, 7.5, 7.5, (118, 205, 105, 255), (22, 34, 24, 255), 2)
    # Pointy ears
    d.polygon([(cx - 7, cy - 10 + bob), (cx - 14, cy - 13 + bob), (cx - 7, cy - 7 + bob)], fill=(118, 205, 105, 255))
    d.polygon([(cx + 7, cy - 10 + bob), (cx + 14, cy - 13 + bob), (cx + 7, cy - 7 + bob)], fill=(118, 205, 105, 255))
    # Long spear
    thrust = 6 if (state == "attack" and frame in (1, 2)) else 0
    d.line([(cx + 6, cy + 5 + bob), (cx + 14 + thrust, cy - 16 - thrust + bob)], fill=(175, 128, 72, 255), width=3)
    d.polygon([(cx + 12 + thrust, cy - 19 - thrust + bob), (cx + 17 + thrust, cy - 22 - thrust + bob), (cx + 16 + thrust, cy - 14 - thrust + bob)], fill=(230, 238, 248, 255))


def _draw_cyclone_warden(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = 32, 34
    if state == "death":
        _ellipse(d, cx, cy + 11 + frame * 2, 13, 6, p["dark"])
        return
    bob = math.sin(frame * 1.3) * (2.0 if state == "walk" else 0.9)
    _draw_shadow(img, cx, cy + 16, 15, 7)
    _ellipse(d, cx, cy + 2 + bob, 13, 11, p["primary"], (24, 26, 36, 255), 2)
    _ellipse(d, cx, cy - 9 + bob, 9, 9, (240, 198, 170, 255), (24, 26, 36, 255), 2)
    # Crown hair braid
    _ellipse(d, cx, cy - 14 + bob, 9, 4.5, (230, 118, 52, 255))
    # Double-bladed battle axe (spins 360 on attack!)
    spin = (frame * 1.25) if state == "attack" else -0.4
    ax, ay = cx + math.cos(spin) * 16, cy + bob + math.sin(spin) * 16
    d.line([(cx, cy + bob), (ax, ay)], fill=(150, 102, 58, 255), width=3)
    _ellipse(d, ax, ay, 7, 5, (218, 226, 238, 255), p["trim"], 2)
    if state == "attack":
        d.arc([cx - 24, cy - 24, cx + 24, cy + 24], frame * 60, frame * 60 + 200, fill=(255, 220, 115, 210), width=3)


def _draw_fireball_icon(img: Image.Image, team: str, state: str, frame: int) -> None:
    d = ImageDraw.Draw(img)
    cx, cy = 32, 32
    pulse = math.sin(frame * 1.2) * 2
    _ellipse(d, cx, cy, 18 + pulse, 18 + pulse, (255, 92, 28, 220))
    _ellipse(d, cx - 2, cy - 2, 12 + pulse * 0.6, 12 + pulse * 0.6, (255, 188, 52, 255))
    _ellipse(d, cx - 4, cy - 4, 6, 6, (255, 245, 190, 255))


DRAWERS = {
    "knight": (_draw_knight, 64),
    "archers": (_draw_archers, 64),
    "giant": (_draw_giant, 96),
    "skeleton_squad": (_draw_skeleton, 64),
    "iron_sentinel": (_draw_iron_sentinel, 64),
    "spear_raiders": (_draw_spear_raider, 64),
    "cyclone_warden": (_draw_cyclone_warden, 64),
    "fireball": (_draw_fireball_icon, 64),
}


def _draw_tower_sprite(team: str, role: str, variant: str) -> Image.Image:
    size = 112 if role == "king" else 92
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    p = TEAM_PALETTES[team]
    cx, cy = size // 2, size // 2 + 6
    bw = 38 if role == "king" else 30

    if variant == "ruined":
        _draw_shadow(img, cx, cy + 6, bw + 4, 16)
        _ellipse(d, cx, cy + 4, bw, 20, (72, 76, 86, 255), (34, 38, 46, 255), 3)
        for ox, oy in ((-12, 0), (10, 4), (-4, -6), (14, -4)):
            d.rectangle([cx + ox - 5, cy + oy - 4, cx + ox + 5, cy + oy + 4], fill=(98, 102, 114, 255), outline=(36, 40, 48, 255))
        return img

    _draw_shadow(img, cx, cy + 12, bw + 6, int(bw * 0.52))
    # Stone keep base (2.5D isometric block)
    d.rounded_rectangle([cx - bw, cy - bw + 6, cx + bw, cy + bw], radius=10, fill=(104, 112, 128, 255), outline=(34, 38, 48, 255), width=3)
    d.rounded_rectangle([cx - bw + 4, cy - bw + 2, cx + bw - 4, cy + bw - 12], radius=8, fill=(136, 145, 164, 255), outline=(52, 58, 72, 255), width=2)
    # Team banner trim
    d.rectangle([cx - bw + 6, cy + 4, cx + bw - 6, cy + 14], fill=p["primary"], outline=p["trim"], width=2)
    # Battlements
    for bx in range(cx - bw + 6, cx + bw - 6, 14):
        d.rectangle([bx, cy - bw - 4, bx + 9, cy - bw + 6], fill=(165, 174, 192, 255), outline=(44, 48, 60, 255))
    # Center platform & crown/turret
    if role == "king":
        _ellipse(d, cx, cy - 10, 16, 14, p["dark"], p["trim"], 3)
        if variant == "sleeping":
            _ellipse(d, cx, cy - 10, 8, 8, (145, 152, 168, 255))
        else:
            d.polygon([(cx - 10, cy - 6), (cx - 12, cy - 20), (cx - 4, cy - 13), (cx, cy - 23), (cx + 4, cy - 13), (cx + 12, cy - 20), (cx + 10, cy - 6)], fill=p["trim"], outline=(60, 42, 12, 255))
    else:
        _ellipse(d, cx, cy - 12, 12, 10, p["primary"], p["trim"], 2)
        _ellipse(d, cx, cy - 12, 5, 5, p["light"])

    if variant == "damaged":
        d.line([(cx - 14, cy - 18), (cx - 4, cy - 4), (cx - 10, cy + 10)], fill=(30, 32, 40, 230), width=3)
        d.line([(cx + 12, cy - 8), (cx + 4, cy + 6)], fill=(30, 32, 40, 230), width=2)
    return img


def _build_environment_sprites() -> Dict[str, Image.Image]:
    sprites: Dict[str, Image.Image] = {}

    # Tileable animated water texture (256 x 128)
    water = Image.new("RGBA", (256, 128), (28, 114, 182, 255))
    wd = ImageDraw.Draw(water)
    for y in range(0, 128, 12):
        for x in range(0, 256, 32):
            off = (y // 12) % 2 * 16
            wd.arc([x + off, y, x + off + 28, y + 10], 0, 180, fill=(76, 168, 232, 165), width=2)
            wd.arc([x + off + 6, y + 4, x + off + 22, y + 12], 190, 350, fill=(170, 228, 255, 125), width=2)
    sprites["river_water"] = water

    # Bridge (96 x 112)
    br = Image.new("RGBA", (96, 112), (0, 0, 0, 0))
    bd = ImageDraw.Draw(br)
    bd.rounded_rectangle([6, 2, 90, 110], radius=6, fill=(138, 94, 52, 255), outline=(64, 40, 22, 255), width=3)
    for py in range(10, 104, 12):
        bd.rectangle([10, py, 86, py + 9], fill=(162, 112, 64, 255), outline=(88, 56, 28, 255), width=1)
        bd.ellipse([13, py + 3, 17, py + 6], fill=(72, 48, 28, 255))
        bd.ellipse([79, py + 3, 83, py + 6], fill=(72, 48, 28, 255))
    # Side stone rails
    bd.rectangle([4, 2, 13, 110], fill=(125, 132, 146, 255), outline=(50, 56, 68, 255), width=2)
    bd.rectangle([83, 2, 92, 110], fill=(125, 132, 146, 255), outline=(50, 56, 68, 255), width=2)
    sprites["bridge_wood"] = br

    # Perimeter Tree
    tree = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    td = ImageDraw.Draw(tree)
    _draw_shadow(tree, 32, 42, 22, 12)
    _ellipse(td, 32, 32, 21, 20, (32, 96, 44, 255), (18, 54, 26, 255), 2)
    _ellipse(td, 27, 26, 14, 13, (48, 132, 62, 255))
    _ellipse(td, 36, 24, 10, 9, (68, 162, 78, 255))
    sprites["env_tree"] = tree

    # Projectiles
    for kind, col in (("proj_arrow", (245, 225, 140, 255)), ("proj_spear", (130, 240, 140, 255)), ("proj_bolt_blue", (105, 205, 255, 255)), ("proj_bolt_red", (255, 110, 120, 255))):
        pr = Image.new("RGBA", (32, 16), (0, 0, 0, 0))
        pd = ImageDraw.Draw(pr)
        pd.line([(2, 8), (24, 8)], fill=col, width=3)
        pd.polygon([(22, 3), (31, 8), (22, 13)], fill=(255, 255, 255, 255))
        sprites[kind] = pr

    # Fireball 4-frame flight
    for f in range(4):
        fb = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        fd = ImageDraw.Draw(fb)
        r = 12 + (f % 2) * 2
        _ellipse(fd, 24, 24, r + 5, r + 5, (255, 88, 24, 165))
        _ellipse(fd, 24, 24, r, r, (255, 170, 48, 245))
        _ellipse(fd, 22, 22, r // 2, r // 2, (255, 246, 195, 255))
        sprites[f"fireball_fly_{f}"] = fb

    # Explosion 8-frame sequence
    for f in range(8):
        ex = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        ed = ImageDraw.Draw(ex)
        prog = f / 7.0
        rad = int(14 + prog * 32)
        alpha = int(245 * (1.0 - prog * 0.85))
        _ellipse(ed, 48, 48, rad, rad, (255, 110, 32, alpha))
        _ellipse(ed, 48, 48, int(rad * 0.7), int(rad * 0.7), (255, 204, 72, alpha))
        _ellipse(ed, 48, 48, int(rad * 0.35), int(rad * 0.35), (255, 250, 220, alpha))
        sprites[f"explosion_{f}"] = ex

    # Soft particle dot
    dot = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dot)
    _ellipse(dd, 12, 12, 9, 9, (255, 255, 255, 230))
    dot = dot.filter(ImageFilter.GaussianBlur(radius=2.0))
    sprites["particle_soft"] = dot
    return sprites


def generate_all() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)

    frames: Dict[str, Image.Image] = {}
    state_frame_counts = {"idle": 4, "walk": 6, "attack": 5, "hit": 2, "death": 5}

    for cid, (drawer, size) in DRAWERS.items():
        for team in ("blue", "red"):
            for st_name, n_frames in state_frame_counts.items():
                for f in range(n_frames):
                    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                    drawer(im, team, st_name, f)
                    if st_name == "hit":
                        # Bright white-red flash overlay for hit reaction
                        flash = Image.new("RGBA", (size, size), (255, 220, 210, 95 if f == 0 else 45))
                        im = Image.composite(Image.alpha_composite(im, flash), im, im.split()[3])
                    frames[f"{cid}_{team}_{st_name}_{f}"] = im

        # Also save clean card portrait PNG for React card tray
        portrait = Image.new("RGBA", (size, size), (22, 28, 44, 255))
        drawer(portrait, "blue", "idle", 0)
        portrait.resize((96, 96), Image.Resampling.LANCZOS).save(CARDS_DIR / f"{cid}.png")

    # Towers
    for team in ("blue", "red"):
        for role in ("princess", "king"):
            variants = ("sleeping", "idle", "damaged", "ruined") if role == "king" else ("idle", "damaged", "ruined")
            for var in variants:
                frames[f"tower_{role}_{team}_{var}"] = _draw_tower_sprite(team, role, var)

    # Environment, projectiles & VFX
    frames.update(_build_environment_sprites())

    # Pack into single Phaser 3 JSON Hash Texture Atlas
    pad = 2
    max_row_w = 2048
    x, y, row_h = pad, pad, 0
    placements: Dict[str, Tuple[int, int, int, int]] = {}
    for name, im in frames.items():
        w, h = im.size
        if x + w + pad > max_row_w:
            x = pad
            y += row_h + pad
            row_h = 0
        placements[name] = (x, y, w, h)
        x += w + pad
        row_h = max(row_h, h)

    atlas_h = y + row_h + pad
    atlas = Image.new("RGBA", (max_row_w, atlas_h), (0, 0, 0, 0))
    json_frames = {}
    for name, im in frames.items():
        px, py, w, h = placements[name]
        atlas.paste(im, (px, py))
        json_frames[name] = {
            "frame": {"x": px, "y": py, "w": w, "h": h},
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {"x": 0, "y": 0, "w": w, "h": h},
            "sourceSize": {"w": w, "h": h},
        }

    atlas_png = OUT_DIR / "royale_atlas.png"
    atlas_json = OUT_DIR / "royale_atlas.json"
    atlas.save(atlas_png)
    # Also save seamless river tile standalone for Phaser TileSprite
    frames["river_water"].save(OUT_DIR / "river_water.png")

    atlas_json.write_text(
        json.dumps({"frames": json_frames, "meta": {"app": "ROYALE-MIND", "image": "royale_atlas.png", "size": {"w": max_row_w, "h": atlas_h}, "scale": "1"}}, indent=2),
        encoding="utf-8",
    )
    return {"frames_packed": len(frames), "atlas_size": [max_row_w, atlas_h], "atlas_png": str(atlas_png)}


if __name__ == "__main__":
    print(generate_all())
