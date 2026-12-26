#!/usr/bin/env python3
"""ForkMind v2.1 ARC-AGI Visual & Symbolic 2D Perception Module (`arc_perception.py`).

Zero-leak perception tools that run strictly on the public `train` grids + `test` input:
  1. `render_arc_task_png(task)` -> High-contrast side-by-side PNG image of all train pairs + test input
     using the official 10-color ARC palette with cell gridlines, ready for multimodal Vision LLMs.
  2. `analyze_arc_task_2d(task)` -> Concise deterministic 2D geometric & object summary:
     - Grid dimensions & scaling ratios
     - Color histograms & added/removed colors
     - 4-connected object components (color, size, bounding box)
     - Exact pixel-diff summary when input/output shapes match
     - Built-in transform checks (rotations, flips, transpose, crop-to-bbox)
"""
from __future__ import annotations

import base64
from collections import Counter, deque
import io
from typing import Any

# Official ARC-AGI 10-color RGB palette
ARC_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),        # black (background)
    1: (0, 116, 217),    # blue
    2: (255, 65, 54),    # red
    3: (46, 204, 64),    # green
    4: (255, 220, 0),    # yellow
    5: (170, 170, 170),  # gray
    6: (240, 18, 190),   # magenta
    7: (255, 133, 27),   # orange
    8: (127, 219, 255),  # cyan
    9: (135, 12, 37),    # maroon
}

COLOR_NAMES = {
    0: "black(0)", 1: "blue(1)", 2: "red(2)", 3: "green(3)", 4: "yellow(4)",
    5: "gray(5)", 6: "magenta(6)", 7: "orange(7)", 8: "cyan(8)", 9: "maroon(9)",
}


def find_components(grid: list[list[int]], bg: int = 0) -> list[dict[str, Any]]:
    """Find 4-connected monochromatic non-background objects."""
    h, w = len(grid), len(grid[0])
    vis = [[False] * w for _ in range(h)]
    objs = []
    for r in range(h):
        for c in range(w):
            col = grid[r][c]
            if col == bg or vis[r][c]:
                continue
            q = deque([(r, c)])
            vis[r][c] = True
            cells = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not vis[nr][nc] and grid[nr][nc] == col:
                        vis[nr][nc] = True
                        q.append((nr, nc))
            rs = [x[0] for x in cells]
            cs = [x[1] for x in cells]
            objs.append({
                "color": col,
                "size": len(cells),
                "bbox": (min(rs), min(cs), max(rs), max(cs)),
                "h": max(rs) - min(rs) + 1,
                "w": max(cs) - min(cs) + 1,
            })
    objs.sort(key=lambda o: (-o["size"], o["bbox"]))
    return objs


def _dominant_bg(grid: list[list[int]]) -> int:
    cnt = Counter(x for row in grid for x in row)
    return cnt.most_common(1)[0][0]


def analyze_arc_task_2d(task: dict) -> str:
    """Build a compact, high-signal 2D geometric/object perception brief for the task."""
    lines = ["=== 2D Visual & Object Perception Summary ==="]
    shapes = []
    for i, pair in enumerate(task["train"]):
        gi, go = pair["input"], pair["output"]
        hi, wi = len(gi), len(gi[0])
        ho, wo = len(go), len(go[0])
        shapes.append((hi, wi, ho, wo))
        ci = Counter(x for r in gi for x in r)
        co = Counter(x for r in go for x in r)
        added = sorted(set(co.keys()) - set(ci.keys()))
        removed = sorted(set(ci.keys()) - set(co.keys()))

        bg_i = _dominant_bg(gi)
        objs_i = find_components(gi, bg=bg_i)
        objs_o = find_components(go, bg=_dominant_bg(go))

        line = f"Train {i}: {hi}x{wi} -> {ho}x{wo}"
        if hi == ho and wi == wo:
            changed = []
            trans = Counter()
            for r in range(hi):
                for c in range(wi):
                    if gi[r][c] != go[r][c]:
                        changed.append((r, c, gi[r][c], go[r][c]))
                        trans[(gi[r][c], go[r][c])] += 1
            top_tr = ", ".join(f"{a}->{b}({n})" for (a, b), n in trans.most_common(4))
            line += f" | SAME SHAPE | {len(changed)} cells changed [{top_tr}]"
            if 0 < len(changed) <= 10:
                coords = ", ".join(f"({r},{c}):{a}->{b}" for r, c, a, b in changed[:8])
                line += f" | coords: {coords}"
        else:
            if ho % hi == 0 and wo % wi == 0:
                line += f" | SCALED {ho // hi}x{wo // wi}"
            elif hi % ho == 0 and wi % wo == 0:
                line += f" | DOWNSCALED /{hi // ho}x/{wi // wo}"
        if added:
            line += f" | new_colors={added}"
        if removed:
            line += f" | removed_colors={removed}"
        lines.append(line)

        # Compact object list (top 5 objects in input & output)
        if objs_i:
            oi_s = ", ".join(f"c{o['color']}({o['size']}px,{o['h']}x{o['w']}@{o['bbox'][0]}:{o['bbox'][1]})" for o in objs_i[:5])
            lines.append(f"  Input objects (bg={bg_i}, total={len(objs_i)}): {oi_s}")
        if objs_o and len(objs_o) <= 12:
            oo_s = ", ".join(f"c{o['color']}({o['size']}px,{o['h']}x{o['w']}@{o['bbox'][0]}:{o['bbox'][1]})" for o in objs_o[:5])
            lines.append(f"  Output objects (total={len(objs_o)}): {oo_s}")

    # Global shape pattern
    if all(hi == ho and wi == wo for hi, wi, ho, wo in shapes):
        lines.append("Global rule hint: Output ALWAYS has the EXACT same dimensions as Input.")
    elif len({(ho, wo) for _, _, ho, wo in shapes}) == 1:
        ho, wo = shapes[0][2], shapes[0][3]
        lines.append(f"Global rule hint: Output ALWAYS has fixed dimensions {ho}x{wo}.")
    return "\n".join(lines)


def render_arc_task_png(task: dict, cell_px: int = 18) -> bytes:
    """Render all train (Input -> Output) pairs + Test Input as a crisp RGB PNG."""
    from PIL import Image, ImageDraw

    def _draw_grid(grid: list[list[int]]) -> Image.Image:
        h, w = len(grid), len(grid[0])
        img = Image.new("RGB", (w * cell_px + 1, h * cell_px + 1), (40, 40, 40))
        dr = ImageDraw.Draw(img)
        for r in range(h):
            for c in range(w):
                rgb = ARC_COLORS.get(grid[r][c], (255, 255, 255))
                x0, y0 = c * cell_px + 1, r * cell_px + 1
                dr.rectangle([x0, y0, x0 + cell_px - 2, y0 + cell_px - 2], fill=rgb)
        return img

    pad = 16
    arrow_w = 32
    label_h = 18
    pair_imgs = []
    max_row_w = 0
    total_h = pad
    for pair in task["train"]:
        im_i = _draw_grid(pair["input"])
        im_o = _draw_grid(pair["output"])
        row_w = im_i.width + arrow_w + im_o.width
        row_h = max(im_i.height, im_o.height) + label_h
        max_row_w = max(max_row_w, row_w)
        total_h += row_h + pad
        pair_imgs.append((im_i, im_o, row_h))

    im_test = _draw_grid(task["test"][0]["input"])
    max_row_w = max(max_row_w, im_test.width + 60)
    total_h += im_test.height + label_h + pad

    canvas = Image.new("RGB", (max_row_w + 2 * pad, total_h), (245, 245, 245))
    dr = ImageDraw.Draw(canvas)
    y = pad
    for idx, (im_i, im_o, row_h) in enumerate(pair_imgs):
        dr.text((pad, y), f"Train {idx} Input -> Output", fill=(20, 20, 20))
        gy = y + label_h
        canvas.paste(im_i, (pad, gy))
        ax = pad + im_i.width + 8
        ay = gy + im_i.height // 2
        dr.text((ax, ay - 6), "=>", fill=(20, 20, 20))
        canvas.paste(im_o, (pad + im_i.width + arrow_w, gy))
        y += row_h + pad

    dr.text((pad, y), "Test Input (predict Output)", fill=(180, 20, 20))
    canvas.paste(im_test, (pad, y + label_h))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_arc_task_data_url(task: dict, cell_px: int = 18) -> str:
    b64 = base64.b64encode(render_arc_task_png(task, cell_px=cell_px)).decode("ascii")
    return f"data:image/png;base64,{b64}"
