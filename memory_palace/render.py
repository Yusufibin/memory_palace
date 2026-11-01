import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core import (
    C_AMBER,
    C_BG,
    C_BLUE,
    C_CYAN,
    C_DIM,
    C_DIM2,
    C_GRAY_F,
    C_GREEN,
    C_RED,
    C_SCROLL,
    C_WHITE,
    GRAPH_W,
    PANEL_W,
    TEXT_EXTS,
    H,
    W,
)

FONT = cv2.FONT_HERSHEY_PLAIN


class TextLayer:
    """Draw all labels in one pass, with an embedded Unicode font."""

    def __init__(self):
        self.commands = []

    @staticmethod
    @lru_cache(maxsize=32)
    def font(scale):
        size = max(11, round(16 * scale))
        return ImageFont.truetype(str(Path(__file__).parent / "assets/NotoSans-Regular.ttf"), size)

    def __call__(self, _image, label, position, _face, scale, color, *_args):
        self.commands.append((str(label), position, scale, color))

    def measure(self, label, scale):
        left, top, right, bottom = self.font(scale).getbbox(label)
        return right - left, bottom - top

    def apply(self, image):
        layer = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(layer)
        for label, (x, y), scale, color in self.commands:
            draw.text(
                (x, y), label, font=self.font(scale), fill=tuple(reversed(color)), anchor="ls"
            )
        self.commands.clear()
        image[:] = cv2.cvtColor(np.asarray(layer), cv2.COLOR_RGB2BGR)


def _col(c, a: float):
    return tuple(max(0, min(255, int(v * a))) for v in c)


def _fog(depth: float) -> float:
    return float(np.clip(1.0 - (depth - 80.0) / 1500.0 * 0.78, 0.10, 1.0))


def _corners(img, x1, y1, x2, y2, length=9, c=C_WHITE, t=1):
    for sx, sy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (sx, sy), (sx + dx * length, sy), c, t, cv2.LINE_AA)
        cv2.line(img, (sx, sy), (sx, sy + dy * length), c, t, cv2.LINE_AA)


def _clip(x, y, m=55) -> bool:
    return -m < x < GRAPH_W + m and -m < y < H + m


# ══════════════════════════════════════════════════════════════════════════════
#  RENDU — SCÈNE 3D
# ══════════════════════════════════════════════════════════════════════════════
def _draw_scene(app, img, proj, text):
    hl = app.highlighted
    occupied_labels = []

    # ── Cache 2D ──────────────────────────────────────────────────────────
    nd: dict[int, tuple] = {}
    for depth, nid, sx, sy in proj:
        nd[nid] = (int(sx), int(sy), depth, _fog(depth))

    # ── Edges ─────────────────────────────────────────────────────────────
    for a_id, b_id in app.edges:
        if a_id not in nd or b_id not in nd:
            continue
        ax, ay, _, aa = nd[a_id]
        bx, by, _, ba = nd[b_id]
        a = min(aa, ba) * 0.75
        if a < 0.04:
            continue
        node = next((n for n in app.nodes if n.node_id == b_id), None)
        ec = C_BLUE if (node and node.is_dir) else C_DIM
        is_hl_edge = b_id == hl
        ea = a * (1.2 if is_hl_edge else 0.65)
        cv2.line(img, (ax, ay), (bx, by), _col(ec, ea), 1, cv2.LINE_AA)

    # ── Nœuds ─────────────────────────────────────────────────────────────
    for depth, nid, _, __ in proj:
        if nid not in nd:
            continue
        sx, sy, depth, a = nd[nid]
        a = max(a, 0.85)
        if not _clip(sx, sy):
            continue
        if a < 0.04:
            continue

        node = next((n for n in app.nodes if n.node_id == nid), None)
        if node is None:
            continue

        is_hl = nid == hl
        is_root = nid == 0
        scale = max(0.35, min(1.35, 540.0 / max(depth, 75)))

        # Rayon
        if is_root:
            r = max(6, int(9 * scale))
        elif node.is_dir:
            r = max(5, int(9 * scale))
        else:
            r = max(4, int(6 * scale))

        # Couleur
        if is_hl:
            c_dot = _col(C_CYAN, a)
            c_lbl = c_dot
        elif is_root:
            c_dot = _col(C_WHITE, a)
            c_lbl = c_dot
        elif node.is_dir:
            c_dot = _col(C_BLUE, a)
            c_lbl = _col(C_BLUE, a * 0.9)
        else:
            ext = node.path.suffix.lower()
            base = C_AMBER if ext in TEXT_EXTS else C_GRAY_F
            c_dot = _col(base, a)
            c_lbl = _col(base, a * 0.85)

        cv2.circle(img, (sx, sy), r, c_dot, -1, cv2.LINE_AA)

        # Halo animé
        if is_hl:
            t = time.perf_counter()
            p = r + 6 + int(3.5 * math.sin(t * 3.2))
            cv2.circle(img, (sx, sy), p, _col(C_CYAN, a * 0.20), 1, cv2.LINE_AA)
            # second halo extérieur lent
            p2 = r + 14 + int(2 * math.sin(t * 1.5 + 1.2))
            cv2.circle(img, (sx, sy), p2, _col(C_CYAN, a * 0.08), 1, cv2.LINE_AA)

        # Label — seulement si assez visible
        min_r_for_label = 2 if (is_hl or is_root) else 3
        if r < min_r_for_label:
            continue

        label = node.label
        sc = 0.90 if (is_root or node.is_dir) else 0.74
        if len(label) > 26 and not is_hl:
            label = label[:23] + "…"
        sz = text.measure(label, sc)

        lx = sx + r + 5
        ly = sy + sz[1] // 2
        for offset in (0, -20, 20, -40, 40):
            candidate = (lx - 2, ly + offset - sz[1] - 3, lx + sz[0] + 2, ly + offset + 4)
            if not any(
                candidate[0] < other[2]
                and candidate[2] > other[0]
                and candidate[1] < other[3]
                and candidate[3] > other[1]
                for other in occupied_labels
            ):
                ly += offset
                occupied_labels.append(candidate)
                break
        if not _clip(lx, ly, m=10):
            continue

        text(img, label, (lx, ly), FONT, sc, c_lbl, 1, cv2.LINE_AA)

        # HUD corners
        if is_hl:
            bx2 = sx + r + sz[0] + 18
            by1 = sy - sz[1] - 10
            by2 = sy + sz[1] + 12
            _corners(img, sx - 14, by1, bx2, by2, c=_col(C_CYAN, a * 0.9))
            cv2.rectangle(img, (sx - 12, by1 + 2), (sx - 4, by1 + 10), _col(C_RED, a), -1)

            # Type tag sous le nom
            tag = "[DIR]" if node.is_dir else f"[{node.path.suffix.upper() or 'FILE'}]"
            text(img, tag, (lx, by2 + 13), FONT, 0.68, _col(C_CYAN, a * 0.60), 1, cv2.LINE_AA)

    # ── Curseur doigt ─────────────────────────────────────────────────────
    pcx = int(app.cx * GRAPH_W)
    pcy = int(app.cy * H)
    ga = 0.55 if app.gesture == "INDEX" else 0.30
    cv2.line(img, (pcx - 12, pcy), (pcx + 12, pcy), _col(C_GREEN, ga), 1, cv2.LINE_AA)
    cv2.line(img, (pcx, pcy - 12), (pcx, pcy + 12), _col(C_GREEN, ga), 1, cv2.LINE_AA)
    cv2.circle(img, (pcx, pcy), 5, _col(C_GREEN, ga + 0.1), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
#  RENDU — PANNEAU DROIT
# ══════════════════════════════════════════════════════════════════════════════
def _draw_panel(app, img, text):
    px = GRAPH_W
    cv2.rectangle(img, (px, 0), (W, H), (32, 25, 18), -1)
    cv2.line(img, (px, 0), (px, H), (70, 56, 43), 1)

    PX = px + 14
    W - PX - 10  # largeur utile

    # ── Chemin ────────────────────────────────────────────────────────────
    cwd_s = app.cwd.name or str(app.cwd)
    if len(cwd_s) > 36:
        cwd_s = "…" + cwd_s[-34:]
    text(img, cwd_s, (PX, 24), FONT, 0.76, C_DIM, 1, cv2.LINE_AA)
    cv2.line(img, (px, 32), (W - 6, 32), (62, 49, 37), 1)

    y = 52

    # ── Nœud surligné ─────────────────────────────────────────────────────
    hl_node = next((n for n in app.nodes if n.node_id == app.highlighted), None)
    if hl_node:
        ext = hl_node.path.suffix.lower()
        c = C_CYAN if hl_node.is_dir else (C_AMBER if ext in TEXT_EXTS else C_GRAY_F)
        tag = "DIR  " if hl_node.is_dir else "FILE "
        text(img, tag, (PX, y), FONT, 0.82, _col(c, 0.55), 1, cv2.LINE_AA)
        name_x = PX + 38
        name = hl_node.label[:28]
        text(img, name, (name_x, y), FONT, 0.88, _col(c, 0.98), 1, cv2.LINE_AA)
        y += 20
        if not hl_node.is_dir:
            try:
                sz = hl_node.path.stat().st_size
                szs = (
                    f"{sz:,} B"
                    if sz < 1024
                    else (f"{sz // 1024:,} KB" if sz < 1048576 else f"{sz / 1048576:.1f} MB")
                )
                mt = hl_node.path.suffix.upper() or "—"
                text(img, f"{szs}  {mt}", (PX, y), FONT, 0.74, C_DIM, 1, cv2.LINE_AA)
                y += 18
            except OSError:
                pass
    else:
        text(img, "pointer un fichier", (PX, y), FONT, 0.80, C_DIM, 1, cv2.LINE_AA)
        y += 20

    cv2.line(img, (px, y + 4), (W - 6, y + 4), (62, 49, 37), 1)
    y += 16

    # ── Contenu fichier ────────────────────────────────────────────────────
    if app.open_path is not None:
        fn = app.open_path.name[:36]
        text(img, fn, (PX, y), FONT, 0.88, C_AMBER, 1, cv2.LINE_AA)
        y += 20

        if app.file_error:
            text(img, app.file_error, (PX, y), FONT, 0.74, C_GRAY_F, 1, cv2.LINE_AA)
        else:
            total = len(app.file_lines)
            start = max(0, min(app.file_scroll, total - app.LINES_VIS))
            end = min(total, start + app.LINES_VIS)
            lh = 17

            for i, line in enumerate(app.file_lines[start:end]):
                ln_col = _col(C_DIM, 0.5)
                text(
                    img, f"{start + i + 1:3d}", (PX, y + i * lh), FONT, 0.68, ln_col, 1, cv2.LINE_AA
                )
                text(img, line[:42], (PX + 30, y + i * lh), FONT, 0.70, C_WHITE, 1, cv2.LINE_AA)

            # Scroll bar
            if total > app.LINES_VIS:
                bx = W - 12
                by1 = y
                by2 = y + app.LINES_VIS * lh
                f1 = start / max(total, 1)
                f2 = end / max(total, 1)
                cv2.line(img, (bx, by1), (bx, by2), C_DIM2, 2)
                sy1 = by1 + int((by2 - by1) * f1)
                sy2 = by1 + int((by2 - by1) * f2)
                cv2.rectangle(img, (bx - 3, sy1), (bx + 1, sy2), _col(C_SCROLL, 0.85), -1)

            # Info lignes
            info = f"l.{start + 1}-{end} / {total}"
            if app.file_truncated:
                info += " [tronqué]"
            text(img, info, (PX, y + (app.LINES_VIS + 1) * lh), FONT, 0.68, C_DIM, 1, cv2.LINE_AA)

            # Hint scroll
            if app.gesture == "OPEN":
                text(
                    img,
                    "◆ SCROLL ACTIF",
                    (PX, y + (app.LINES_VIS + 2) * lh),
                    FONT,
                    0.72,
                    _col(C_SCROLL, 0.8),
                    1,
                    cv2.LINE_AA,
                )
    else:
        # Liste compacte entrées
        n_dirs = sum(1 for n in app.nodes[1:] if n.is_dir)
        n_files = sum(1 for n in app.nodes[1:] if not n.is_dir)
        text(
            img,
            f"{n_dirs} dossiers  {n_files} fichiers",
            (PX, y),
            FONT,
            0.78,
            C_DIM,
            1,
            cv2.LINE_AA,
        )
        y += 20

        max_list = min(len(app.nodes) - 1, 24)
        lh = 17
        for i, n in enumerate(app.nodes[1 : max_list + 1]):
            is_hl = n.node_id == app.highlighted
            pre = "[D] " if n.is_dir else "     "
            lbl = n.label[:30]
            col = C_CYAN if is_hl else (C_BLUE if n.is_dir else C_DIM)
            aa = 0.95 if is_hl else 0.60
            text(img, pre + lbl, (PX, y + i * lh), FONT, 0.72, _col(col, aa), 1, cv2.LINE_AA)
        if len(app.nodes) - 1 > max_list:
            text(
                img,
                f"  + {len(app.nodes) - 1 - max_list} autres",
                (PX, y + max_list * lh),
                FONT,
                0.68,
                C_DIM,
                1,
                cv2.LINE_AA,
            )

    # ── Légende ────────────────────────────────────────────────────────────
    cv2.line(img, (px, H - 125), (W - 6, H - 125), (26, 26, 26), 1)
    legend = [
        ("index", "orbiter + pointer", C_GREEN),
        ("pinch", "ouvrir  (hold)", C_CYAN),
        ("fist", "retour  (hold)", C_AMBER),
        ("peace", "cachés  (hold)", C_BLUE),
        ("open", "scroller contenu", C_SCROLL),
    ]
    for i, (g, d, c) in enumerate(legend):
        text(img, f"{g:<6}  {d}", (PX, H - 104 + i * 21), FONT, 0.74, _col(c, 0.70), 1, cv2.LINE_AA)

    # Hold bar
    now = time.perf_counter()
    for g, t0 in app.hold.items():
        prog = min(1.0, (now - t0) / app.HOLD_DUR)
        bw = int((W - px - 28) * prog)
        cv2.rectangle(img, (PX, H - 8), (PX + bw, H - 4), C_CYAN, -1)
        cv2.rectangle(img, (PX, H - 8), (W - 14, H - 4), C_DIM, 1)

    # Geste actuel
    g_colors = {
        "PINCH": C_CYAN,
        "FIST": C_AMBER,
        "PEACE": C_BLUE,
        "OPEN": C_SCROLL,
        "INDEX": C_GREEN,
    }
    gc = g_colors.get(app.gesture, C_DIM)
    text(img, app.gesture, (W - 88, 24), FONT, 0.85, _col(gc, 0.88), 1, cv2.LINE_AA)

    # Indicateur fichiers cachés
    if app.show_hidden:
        text(img, "hidden ON", (PX, H - 130), FONT, 0.72, _col(C_AMBER, 0.75), 1, cv2.LINE_AA)

    # Points doigt
    tx, ty = int(app.tip_x), int(app.tip_y)
    mx, my = int(app.mid_x), int(app.mid_y)
    cv2.line(img, (tx, ty), (mx, my), _col(C_WHITE, 0.45), 1, cv2.LINE_AA)
    cv2.circle(img, (tx, ty), 6, _col(C_WHITE, 0.75), -1, cv2.LINE_AA)
    cv2.circle(img, (mx, my), 4, _col(C_DIM, 0.75), -1, cv2.LINE_AA)

    # Boussole
    _draw_compass(app, img, px + PANEL_W - 38, H - 52)


def _draw_compass(app, img, cx, cy):
    r = 24
    cv2.circle(img, (cx, cy), r, (62, 49, 37), 1, cv2.LINE_AA)
    ax = cx + int(r * 0.82 * math.sin(app.yaw))
    ay = cy - int(r * 0.82 * math.cos(app.yaw) * 0.5)
    cv2.line(img, (cx, cy), (ax, ay), C_DIM, 1, cv2.LINE_AA)
    cv2.circle(img, (ax, ay), 3, C_WHITE, -1)
    po = int(r * 0.62 * math.sin(app.pitch))
    cv2.line(img, (cx, cy - r // 2), (cx, cy + r // 2), (62, 49, 37), 1)
    cv2.circle(img, (cx, cy + po), 3, C_DIM, -1)


def render_frame(app, camera_frame=None, help_visible=False, mouse_mode=False):
    image = np.zeros((H, W, 3), np.uint8)
    image[:] = C_BG
    text = TextLayer()
    for x in range(0, GRAPH_W, 48):
        cv2.line(image, (x, 0), (x, H), (32, 25, 18), 1)
    for y in range(0, H, 48):
        cv2.line(image, (0, y), (GRAPH_W, y), (32, 25, 18), 1)
    if camera_frame is not None:
        gray = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2GRAY)
        background = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        background = cv2.resize(background, (W, H))
        cv2.addWeighted(image, 1.0, background, 0.09, 0, image)
    _draw_scene(app, image, app.project_all(), text)
    _draw_panel(app, image, text)
    text(
        image,
        "MEMORY PALACE / " + ("MOUSE" if mouse_mode else "GESTURES"),
        (18, 25),
        FONT,
        0.9,
        C_WHITE,
        1,
        cv2.LINE_AA,
    )
    text(
        image,
        "H help   |   Enter open   |   Backspace back   |   Q quit",
        (18, H - 20),
        FONT,
        0.8,
        C_DIM,
        1,
        cv2.LINE_AA,
    )
    if mouse_mode:
        text.commands = [
            command
            for command in text.commands
            if not (command[1][0] > GRAPH_W and command[1][1] > H - 125)
        ]
        cv2.rectangle(image, (GRAPH_W + 1, H - 125), (W - 1, H - 1), (32, 25, 18), -1)
        for i, label in enumerate(
            (
                "Move mouse: select a node",
                "Double-click / Enter: open",
                "Arrows: orbit / scroll text",
                "Wheel: zoom / scroll text",
                "Backspace: back   H: help",
            )
        ):
            text(
                image, label, (GRAPH_W + 14, H - 103 + i * 21), FONT, 0.77, C_WHITE, 1, cv2.LINE_AA
            )
    text.apply(image)
    if help_visible:
        overlay = image.copy()
        cv2.rectangle(overlay, (135, 130), (805, 570), (15, 23, 31), -1)
        cv2.addWeighted(overlay, 0.96, image, 0.04, 0, image)
        for i, (title, hint) in enumerate(
            (
                ("WELCOME TO YOUR MEMORY PALACE", ""),
                ("Explore", "Move the pointer over a node; double-click or press Enter."),
                ("Go back", "Backspace closes the file or returns to the previous folder."),
                ("Look around", "Left / Right orbit; Up / Down tilt or scroll an open file."),
                ("Adjust", "Use the wheel to zoom. Press . to show hidden files."),
                ("Gestures", "Index: point | Pinch: open | Fist: back | Peace: hidden"),
                ("Keep exploring", "Press H to close this guide. Q or Escape exits."),
            )
        ):
            y = 174 + i * 55
            text(image, title, (160, y), FONT, 1.0, C_CYAN, 1, cv2.LINE_AA)
            text(image, hint, (160, y + 20), FONT, 0.83, C_WHITE, 1, cv2.LINE_AA)
    if help_visible:
        text.apply(image)
    return image
