"""
File System Memory Palace v3 .
=========================================================

"""

import cv2
import mediapipe as mp
import numpy as np
import math
import os
import time
import threading
import textwrap
from pathlib import Path
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ─── Dimensions ───────────────────────────────────────────────────────────────
W, H      = 1280, 720
PANEL_W   = 340
GRAPH_W   = W - PANEL_W
CX        = GRAPH_W // 2
CY        = H // 2
FOCAL     = 680.0

# ─── Couleurs BGR ─────────────────────────────────────────────────────────────
C_BG     = (  8,   8,  12)
C_WHITE  = (215, 215, 215)
C_DIM    = ( 60,  60,  60)
C_DIM2   = ( 20,  20,  20)
C_CYAN   = ( 45, 205, 105)
C_BLUE   = (190, 120,  45)
C_AMBER  = ( 38, 155, 245)
C_GRAY_F = ( 85,  85,  85)
C_GREEN  = ( 50, 190,  50)
C_SCROLL = ( 75, 150, 230)
C_RED    = ( 50,  50, 195)
FONT     = cv2.FONT_HERSHEY_PLAIN

HAND_CONN = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17),
]

TEXT_EXTS = {
    ".txt",".md",".py",".js",".ts",".jsx",".tsx",".json",".yaml",".yml",
    ".toml",".cfg",".ini",".sh",".bash",".zsh",".c",".cpp",".h",".hpp",
    ".rs",".go",".java",".rb",".php",".html",".css",".scss",".svg",".xml",
    ".csv",".env",".gitignore",".dockerfile","",".log",".conf",".fish",
}
MAX_FILE_BYTES = 120_000

# ══════════════════════════════════════════════════════════════════════════════
#  LAYOUT — positions stables par hash de dossier
# ══════════════════════════════════════════════════════════════════════════════
_layout_cache: dict[str, list[np.ndarray]] = {}

def _get_layout(dir_path: Path, n_dirs: int, n_files: int) -> list[np.ndarray]:
    key = f"{dir_path}|{n_dirs}|{n_files}"
    if key in _layout_cache:
        return _layout_cache[key]

    rng    = np.random.default_rng(hash(key) & 0xFFFFFFFF)
    poses  = []

    def ring(n, radius, y_spread):
        pts = []
        for i in range(n):
            theta = (i / max(n,1)) * 2 * math.pi + rng.uniform(-0.15, 0.15)
            phi   = rng.uniform(-y_spread, y_spread)
            r3d   = rng.uniform(radius * 0.80, radius * 1.20)
            dx = r3d * math.cos(phi) * math.cos(theta)
            dy = r3d * math.sin(phi) * 0.65
            dz = r3d * math.cos(phi) * math.sin(theta)
            pts.append(np.array([dx, dy, dz], np.float32))
        return pts

    poses += ring(n_dirs,  195, 0.45)
    poses += ring(n_files, 335, 0.65)
    _layout_cache[key] = poses
    return poses


# ══════════════════════════════════════════════════════════════════════════════
#  NŒUD
# ══════════════════════════════════════════════════════════════════════════════
class FileNode:
    __slots__ = ("path","label","is_dir","pos3d","node_id")
    def __init__(self, path: Path, node_id: int, pos3d: np.ndarray):
        self.path    = path
        self.label   = path.name or str(path)
        self.is_dir  = path.is_dir()
        self.pos3d   = pos3d.astype(np.float32)
        self.node_id = node_id

def _build_nodes(cwd: Path, show_hidden: bool) -> list[FileNode]:
    nodes: list[FileNode] = [FileNode(cwd, 0, np.zeros(3, np.float32))]

    try:
        entries = sorted(cwd.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError:
        return nodes

    if not show_hidden:
        entries = [e for e in entries if not e.name.startswith(".")]

    dirs  = [e for e in entries if e.is_dir()]
    files = [e for e in entries if not e.is_dir()]
    poses = _get_layout(cwd, len(dirs), len(files))

    for i, e in enumerate(dirs + files):
        pos = poses[i] if i < len(poses) else np.zeros(3, np.float32)
        nodes.append(FileNode(e, i + 1, pos))

    return nodes

def _build_edges(nodes: list[FileNode]) -> list[tuple[int,int]]:
    return [(0, n.node_id) for n in nodes[1:]]


# ══════════════════════════════════════════════════════════════════════════════
#  PROJECTION
# ══════════════════════════════════════════════════════════════════════════════
def make_cam(yaw: float, pitch: float, dist: float) -> np.ndarray:
    cy, sy = math.cos(yaw),   math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]], np.float32)
    Rx = np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]], np.float32)
    M  = np.eye(4, dtype=np.float32)
    M[:3,:3] = Rx @ Ry
    M[2,  3] = dist
    return M

def project(p3d: np.ndarray, M: np.ndarray):
    p     = M[:3,:3] @ p3d + M[:3,3]
    depth = p[2]
    if depth < 40:
        return None, None, depth
    return (CX + FOCAL * p[0] / depth,
            CY - FOCAL * p[1] / depth,
            depth)


# ══════════════════════════════════════════════════════════════════════════════
#  LISSAGE — Exponential Moving Average + filtre Kalman léger pour le scroll
# ══════════════════════════════════════════════════════════════════════════════
class EMA:
    """Exponential Moving Average — simple et stable."""
    def __init__(self, alpha: float, init: float = 0.0):
        self.alpha = alpha
        self.val   = init
    def update(self, x: float) -> float:
        self.val += self.alpha * (x - self.val)
        return self.val
    def reset(self, x: float):
        self.val = x

class VelocityEMA:
    """EMA avec amortissement de vélocité pour la caméra."""
    def __init__(self, alpha_pos: float, alpha_vel: float, init: float = 0.0):
        self.val   = init
        self.vel   = 0.0
        self.ap    = alpha_pos
        self.av    = alpha_vel
    def update(self, target: float) -> float:
        error      = target - self.val
        self.vel  += self.av * (error * self.ap - self.vel)
        self.val  += self.vel
        return self.val
    def reset(self, x: float):
        self.val = x; self.vel = 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  CLASSIFICATION DE GESTES — stable via buffer d'historique
# ══════════════════════════════════════════════════════════════════════════════
GESTURE_HISTORY  = 10    # frames d'historique
GESTURE_THRESH   = 0.70  # fraction nécessaire pour changer (hysteresis)

def _raw_gesture(lm) -> str:
    """Classify brut depuis les landmarks."""
    # Distances inter-doigts pour pinch robuste
    d_ip = math.hypot(lm[4].x - lm[8].x,  lm[4].y - lm[8].y)   # pouce-index
    d_mp = math.hypot(lm[4].x - lm[12].x, lm[4].y - lm[12].y)  # pouce-majeur

    if d_ip < 0.075 or d_mp < 0.070:
        return "PINCH"

    # Doigts levés (comparaison articulation proxim/distale)
    thumb   = 1 if lm[4].x < lm[3].x else 0   # pour main droite
    fingers = tuple(1 if lm[t].y < lm[t-2].y else 0 for t in (8,12,16,20))
    f       = (thumb,) + fingers

    if   f == (0,0,0,0,0): return "FIST"
    elif f == (0,1,0,0,0): return "INDEX"
    elif f == (0,1,1,0,0): return "PEACE"
    elif f == (1,1,1,1,1): return "OPEN"
    elif fingers == (1,0,0,0): return "INDEX"   # pouce variant
    elif sum(fingers) == 0: return "FIST"
    elif sum(fingers) >= 4: return "OPEN"
    return "OTHER"


class GestureFilter:
    def __init__(self):
        self._hist    = deque(maxlen=GESTURE_HISTORY)
        self.current  = "NONE"

    def update(self, raw: str | None) -> str:
        if raw is None:
            self._hist.clear()
            self.current = "NONE"
            return "NONE"

        self._hist.append(raw)
        if len(self._hist) < 3:
            return self.current

        # Compter les occurrences
        counts: dict[str,int] = {}
        for g in self._hist:
            counts[g] = counts.get(g, 0) + 1

        best = max(counts, key=counts.__getitem__)
        frac = counts[best] / len(self._hist)

        # Changer seulement si on dépasse le seuil (hysteresis)
        if frac >= GESTURE_THRESH:
            self.current = best
        return self.current


# ══════════════════════════════════════════════════════════════════════════════
#  SÉLECTION DE NŒUD — ray casting angulaire
# ══════════════════════════════════════════════════════════════════════════════
def find_best_node(nodes: list[FileNode], cam_M: np.ndarray,
                   cursor_x: float, cursor_y: float,
                   max_angle_px: float = 80.0) -> int | None:
    """
    Projette un rayon depuis la caméra vers le curseur et trouve le nœud
    le plus proche angulairment. Beaucoup plus stable que la distance 2D.
    """
    best_id   = None
    best_dist = float("inf")

    px = cursor_x * GRAPH_W
    py = cursor_y * H

    for n in nodes:
        sx, sy, depth = project(n.pos3d, cam_M)
        if sx is None or depth < 10:
            continue
        # Distance 2D en pixels + pondération par taille projetée
        d2 = math.hypot(sx - px, sy - py)
        # Bonus aux nœuds plus proches (plus grands à l'écran)
        size_bonus = max(0, 1.0 - depth / 1200.0) * 15.0
        score = d2 - size_bonus
        if score < best_dist and d2 < max_angle_px:
            best_dist = score
            best_id   = n.node_id

    return best_id


# ══════════════════════════════════════════════════════════════════════════════
#  APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
class App:
    def __init__(self):
        self.cwd         = Path.home()
        self.show_hidden = False
        self.nodes       : list[FileNode] = []
        self.edges       : list[tuple]    = []
        self._rebuild()

        # Caméra — valeurs target et réelles séparées
        self.yaw_tgt    = 0.25;  self.yaw    = 0.25
        self.pitch_tgt  = -0.12; self.pitch  = -0.12
        self.dist_tgt   = 760.0; self.dist   = 760.0

        self._ema_yaw   = VelocityEMA(0.10, 0.35, init=self.yaw)
        self._ema_pitch = VelocityEMA(0.08, 0.30, init=self.pitch)
        self._ema_dist  = EMA(0.06, init=self.dist)

        # Zoom animé
        self.zoom_anim   = 1.0
        self.zoom_origin = self.dist
        self.zoom_target = self.dist
        self.ZOOM_DUR    = 0.50

        # Sélection
        self.highlighted : int | None = None

        # Fichier ouvert
        self.open_path  : Path | None = None
        self.file_lines : list[str]   = []
        self.file_scroll_f = 0.0      # float, lissé
        self.file_scroll   = 0        # int, ligne affichée
        self.file_error    = ""
        self.LINES_VIS     = 29

        # Scroll EMA (position Y de la main)
        self._ema_scroll = EMA(0.04, init=0.5)
        self._scroll_active = False

        # Main tracking — EMA sur position du doigt
        self._first    = True
        self._ema_cx   = EMA(0.12, init=0.5)
        self._ema_cy   = EMA(0.10, init=0.5)
        self.cx = 0.5; self.cy = 0.5
        self.tip_x = W*0.5; self.tip_y = H*0.4
        self.mid_x = W*0.5; self.mid_y = H*0.5

        # Gestes
        self.gf         = GestureFilter()
        self.gesture    = "NONE"
        self.hold       : dict[str, float] = {}
        self.last_act   = 0.0
        self.HOLD_DUR   = 0.55
        self.COOLDOWN   = 0.60

        # Historique navigation
        self.history : list[Path] = []

    # ── Graphe ──────────────────────────────────────────────────────────────
    def _rebuild(self):
        self.nodes = _build_nodes(self.cwd, self.show_hidden)
        self.edges = _build_edges(self.nodes)
        self.highlighted = None

    def navigate_to(self, path: Path, now: float):
        self.history.append(self.cwd)
        self.cwd = path
        self._rebuild()
        self._zoom_to(760.0)
        self.yaw_tgt   = 0.25;  self._ema_yaw.reset(0.25);   self.yaw   = 0.25
        self.pitch_tgt = -0.12; self._ema_pitch.reset(-0.12); self.pitch = -0.12
        self.open_path = None
        self.last_act  = now

    def go_back(self, now: float):
        if self.open_path is not None:
            self.open_path = None
            self.last_act  = now
            return
        if self.history:
            self.cwd = self.history.pop()
            self._rebuild()
            self._zoom_to(760.0)
            self.last_act = now

    def open_file(self, path: Path, now: float):
        self.open_path       = path
        self.file_scroll     = 0
        self.file_scroll_f   = 0.0
        self._ema_scroll.reset(0.5)
        self.file_error      = ""
        self.file_lines      = []
        ext = path.suffix.lower()

        if ext not in TEXT_EXTS and ext != "":
            self.file_error = f"[binary / non-text: {ext or 'no extension'}]"
            self.last_act   = now
            return
        try:
            raw = path.read_bytes()[:MAX_FILE_BYTES]
            text = None
            for enc in ("utf-8","utf-8-sig","latin-1","cp1252"):
                try:
                    text = raw.decode(enc); break
                except UnicodeDecodeError:
                    continue
            if text is None:
                self.file_error = "[unable to decode]"
                self.last_act   = now
                return
            self.file_lines = []
            for raw_line in text.splitlines():
                self.file_lines.extend(textwrap.wrap(raw_line, width=43) or [""])
        except (PermissionError, OSError) as e:
            self.file_error = f"[{e}]"
        self.last_act = now

    def select(self, now: float):
        if self.highlighted is None:
            return
        node = next((n for n in self.nodes if n.node_id == self.highlighted), None)
        if node is None:
            return
        if node.node_id == 0:
            self.go_back(now)
        elif node.is_dir:
            self.navigate_to(node.path, now)
        else:
            self.open_file(node.path, now)

    # ── Caméra ──────────────────────────────────────────────────────────────
    def cam(self) -> np.ndarray:
        return make_cam(self.yaw, self.pitch, self.dist)

    def project_all(self) -> list:
        M   = self.cam()
        out = []
        for n in self.nodes:
            sx, sy, depth = project(n.pos3d, M)
            if sx is not None:
                out.append((depth, n.node_id, float(sx), float(sy)))
        out.sort(reverse=True)
        return out

    # ── Zoom animé ──────────────────────────────────────────────────────────
    def _zoom_to(self, target: float):
        self.zoom_origin = self.dist
        self.zoom_target = target
        self.zoom_anim   = 0.0

    def tick(self, dt: float):
        # Zoom
        if self.zoom_anim < 1.0:
            self.zoom_anim = min(1.0, self.zoom_anim + dt / self.ZOOM_DUR)
            t = self.zoom_anim**2 * (3 - 2*self.zoom_anim)
            self.dist_tgt = self.zoom_origin + (self.zoom_target - self.zoom_origin)*t

        # Lissage caméra
        self.yaw   = self._ema_yaw.update(self.yaw_tgt)
        self.pitch = self._ema_pitch.update(self.pitch_tgt)
        self.dist  = self._ema_dist.update(self.dist_tgt)

        # Scroll fichier
        if self.open_path and self.file_lines and self.gesture == "OPEN":
            smoothed    = self._ema_scroll.update(self.cy)
            max_scroll  = max(0, len(self.file_lines) - self.LINES_VIS)
            self.file_scroll = int(smoothed * max_scroll)
        elif self.gesture != "OPEN":
            # On ne reset pas — on garde la position
            pass

    # ── Update gestes ────────────────────────────────────────────────────────
    def update(self, lm, raw_gest: str | None, now: float):
        gesture      = self.gf.update(raw_gest)
        self.gesture = gesture

        if lm is None:
            self._first = True
            return

        # Coordonnées tip index (normalisées)
        rx, ry = lm[8].x, lm[8].y

        self.tip_x = rx * W
        self.tip_y = ry * H
        self.mid_x = lm[6].x * W
        self.mid_y = lm[6].y * H

        if self._first:
            self._ema_cx.reset(rx); self._ema_cy.reset(ry)
            self._first = False

        cx = self._ema_cx.update(rx)
        cy = self._ema_cy.update(ry)
        self.cx, self.cy = cx, cy

        # ── Rotation caméra ─────────────────────────────────────────────
        if gesture in ("INDEX", "OTHER"):
            self.yaw_tgt   = (cx - 0.5) * 2.1
            self.pitch_tgt = (cy - 0.5) * 1.25

        # ── OPEN = scroll (update ema même en dehors de tick) ────────────
        if gesture == "OPEN":
            self._ema_scroll.update(cy)

        cool = (now - self.last_act) < self.COOLDOWN

        def _hold(g: str, action):
            if gesture == g:
                if g not in self.hold:
                    self.hold[g] = now
                elif not cool and (now - self.hold[g]) > self.HOLD_DUR:
                    action()
                    self.hold.clear()
            else:
                self.hold.pop(g, None)

        _hold("PINCH", lambda: self.select(now))
        _hold("FIST",  lambda: self.go_back(now))
        _hold("PEACE", lambda: self._toggle_hidden(now))

    def _toggle_hidden(self, now: float):
        self.show_hidden = not self.show_hidden
        self._rebuild()
        self.last_act = now


ST = App()

# ══════════════════════════════════════════════════════════════════════════════
#  MEDIAPIPE
# ══════════════════════════════════════════════════════════════════════════════
_lock = threading.Lock()
_res  = [None]

def _mp_cb(r, _, __):
    with _lock: _res[0] = r

# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS DESSIN
# ══════════════════════════════════════════════════════════════════════════════
def _col(c, a: float):
    return tuple(max(0, min(255, int(v * a))) for v in c)

def _fog(depth: float) -> float:
    return float(np.clip(1.0 - (depth - 80.0) / 1500.0 * 0.78, 0.10, 1.0))

def _corners(img, x1, y1, x2, y2, l=9, c=C_WHITE, t=1):
    for sx, sy, dx, dy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
        cv2.line(img,(sx,sy),(sx+dx*l,sy),   c,t,cv2.LINE_AA)
        cv2.line(img,(sx,sy),(sx,sy+dy*l),   c,t,cv2.LINE_AA)

def _clip(x, y, m=55) -> bool:
    return -m < x < GRAPH_W+m and -m < y < H+m


# ══════════════════════════════════════════════════════════════════════════════
#  RENDU — SCÈNE 3D
# ══════════════════════════════════════════════════════════════════════════════
def _draw_scene(img, proj):
    hl = ST.highlighted

    # ── Cache 2D ──────────────────────────────────────────────────────────
    nd: dict[int, tuple] = {}
    for depth, nid, sx, sy in proj:
        nd[nid] = (int(sx), int(sy), depth, _fog(depth))

    # ── Edges ─────────────────────────────────────────────────────────────
    for a_id, b_id in ST.edges:
        if a_id not in nd or b_id not in nd:
            continue
        ax, ay, _, aa = nd[a_id]
        bx, by, _, ba = nd[b_id]
        a = min(aa, ba) * 0.50
        if a < 0.04: continue
        node = next((n for n in ST.nodes if n.node_id == b_id), None)
        ec   = C_BLUE if (node and node.is_dir) else C_DIM
        is_hl_edge = (b_id == hl)
        ea   = a * (1.2 if is_hl_edge else 0.40)
        cv2.line(img, (ax,ay), (bx,by), _col(ec, ea), 1, cv2.LINE_AA)

    # ── Nœuds ─────────────────────────────────────────────────────────────
    for depth, nid, _, __ in proj:
        if nid not in nd: continue
        sx, sy, depth, a = nd[nid]
        if not _clip(sx, sy): continue
        if a < 0.04: continue

        node    = next((n for n in ST.nodes if n.node_id == nid), None)
        if node is None: continue

        is_hl   = (nid == hl)
        is_root = (nid == 0)
        scale   = max(0.35, min(1.35, 540.0 / max(depth, 75)))

        # Rayon
        if   is_root:        r = max(6, int(9 * scale))
        elif node.is_dir:    r = max(3, int(6 * scale))
        else:                r = max(2, int(4 * scale))

        # Couleur
        if   is_hl:          c_dot = _col(C_CYAN, a);    c_lbl = c_dot
        elif is_root:        c_dot = _col(C_WHITE, a);   c_lbl = c_dot
        elif node.is_dir:    c_dot = _col(C_BLUE,  a);   c_lbl = _col(C_BLUE, a*0.9)
        else:
            ext   = node.path.suffix.lower()
            base  = C_AMBER if ext in TEXT_EXTS else C_GRAY_F
            c_dot = _col(base, a); c_lbl = _col(base, a*0.85)

        cv2.circle(img, (sx,sy), r, c_dot, -1, cv2.LINE_AA)

        # Halo animé
        if is_hl:
            t    = time.perf_counter()
            p    = r + 6 + int(3.5 * math.sin(t * 3.2))
            cv2.circle(img, (sx,sy), p, _col(C_CYAN, a*0.20), 1, cv2.LINE_AA)
            # second halo extérieur lent
            p2   = r + 14 + int(2 * math.sin(t * 1.5 + 1.2))
            cv2.circle(img, (sx,sy), p2, _col(C_CYAN, a*0.08), 1, cv2.LINE_AA)

        # Label — seulement si assez visible
        min_r_for_label = 2 if (is_hl or is_root) else 3
        if r < min_r_for_label: continue

        label  = node.label
        sc     = 0.90 if (is_root or node.is_dir) else 0.74
        if len(label) > 26 and not is_hl:
            label = label[:23] + "…"
        sz     = cv2.getTextSize(label, FONT, sc, 1)[0]

        lx = sx + r + 5
        ly = sy + sz[1] // 2
        if not _clip(lx, ly, m=10): continue

        cv2.putText(img, label, (lx, ly), FONT, sc, c_lbl, 1, cv2.LINE_AA)

        # HUD corners
        if is_hl:
            bx2 = sx + r + sz[0] + 18
            by1 = sy - sz[1] - 10
            by2 = sy + sz[1] + 12
            _corners(img, sx-14, by1, bx2, by2, c=_col(C_CYAN, a*0.9))
            cv2.rectangle(img, (sx-12,by1+2),(sx-4,by1+10), _col(C_RED,a), -1)

            # Type tag sous le nom
            tag = "[DIR]" if node.is_dir else f"[{node.path.suffix.upper() or 'FILE'}]"
            cv2.putText(img, tag, (lx, by2+13),
                        FONT, 0.68, _col(C_CYAN, a*0.60), 1, cv2.LINE_AA)

    # ── Curseur doigt ─────────────────────────────────────────────────────
    pcx = int(ST.cx * GRAPH_W)
    pcy = int(ST.cy * H)
    ga  = 0.55 if ST.gesture == "INDEX" else 0.30
    cv2.line(img, (pcx-12, pcy), (pcx+12, pcy), _col(C_GREEN, ga), 1, cv2.LINE_AA)
    cv2.line(img, (pcx, pcy-12), (pcx, pcy+12), _col(C_GREEN, ga), 1, cv2.LINE_AA)
    cv2.circle(img, (pcx, pcy), 5, _col(C_GREEN, ga+0.1), 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
#  RENDU — PANNEAU DROIT
# ══════════════════════════════════════════════════════════════════════════════
def _draw_panel(img):
    px = GRAPH_W
    cv2.rectangle(img, (px,0), (W,H), (9,9,13), -1)
    cv2.line(img, (px,0), (px,H), (30,30,30), 1)

    PX = px + 14
    PW = W - PX - 10    # largeur utile

    # ── Chemin ────────────────────────────────────────────────────────────
    cwd_s = str(ST.cwd)
    if len(cwd_s) > 36: cwd_s = "…" + cwd_s[-34:]
    cv2.putText(img, cwd_s, (PX, 24), FONT, 0.76, C_DIM, 1, cv2.LINE_AA)
    cv2.line(img, (px,32), (W-6,32), (28,28,28), 1)

    y = 52

    # ── Nœud surligné ─────────────────────────────────────────────────────
    hl_node = next((n for n in ST.nodes if n.node_id == ST.highlighted), None)
    if hl_node:
        ext = hl_node.path.suffix.lower()
        c   = C_CYAN if hl_node.is_dir else (C_AMBER if ext in TEXT_EXTS else C_GRAY_F)
        tag = "DIR  " if hl_node.is_dir else "FILE "
        cv2.putText(img, tag, (PX, y), FONT, 0.82, _col(c, 0.55), 1, cv2.LINE_AA)
        name_x = PX + 38
        name   = hl_node.label[:28]
        cv2.putText(img, name, (name_x, y), FONT, 0.88, _col(c, 0.98), 1, cv2.LINE_AA)
        y += 20
        if not hl_node.is_dir:
            try:
                sz  = hl_node.path.stat().st_size
                szs = f"{sz:,} B" if sz<1024 else (f"{sz//1024:,} KB" if sz<1048576 else f"{sz/1048576:.1f} MB")
                mt  = hl_node.path.suffix.upper() or "—"
                cv2.putText(img, f"{szs}  {mt}", (PX,y), FONT, 0.74, C_DIM, 1, cv2.LINE_AA)
                y += 18
            except OSError: pass
    else:
        cv2.putText(img, "pointer un fichier", (PX,y), FONT, 0.80, C_DIM, 1, cv2.LINE_AA)
        y += 20

    cv2.line(img, (px, y+4), (W-6, y+4), (24,24,24), 1)
    y += 16

    # ── Contenu fichier ────────────────────────────────────────────────────
    if ST.open_path is not None:
        fn = ST.open_path.name[:36]
        cv2.putText(img, fn, (PX,y), FONT, 0.88, C_AMBER, 1, cv2.LINE_AA)
        y += 20

        if ST.file_error:
            cv2.putText(img, ST.file_error, (PX,y), FONT, 0.74, C_GRAY_F, 1, cv2.LINE_AA)
        else:
            total = len(ST.file_lines)
            start = max(0, min(ST.file_scroll, total - ST.LINES_VIS))
            end   = min(total, start + ST.LINES_VIS)
            lh    = 17

            for i, line in enumerate(ST.file_lines[start:end]):
                ln_col = _col(C_DIM, 0.5)
                cv2.putText(img, f"{start+i+1:3d}",  (PX,    y+i*lh), FONT, 0.68, ln_col, 1, cv2.LINE_AA)
                cv2.putText(img, line[:42],           (PX+30, y+i*lh), FONT, 0.70, C_WHITE,1, cv2.LINE_AA)

            # Scroll bar
            if total > ST.LINES_VIS:
                bx   = W - 12
                by1  = y; by2 = y + ST.LINES_VIS * lh
                f1   = start / max(total,1)
                f2   = end   / max(total,1)
                cv2.line(img, (bx,by1), (bx,by2), C_DIM2, 2)
                sy1  = by1 + int((by2-by1)*f1)
                sy2  = by1 + int((by2-by1)*f2)
                cv2.rectangle(img, (bx-3,sy1), (bx+1,sy2), _col(C_SCROLL,0.85), -1)

            # Info lignes
            info = f"l.{start+1}-{end} / {total}"
            if total > MAX_FILE_BYTES // 50:
                info += " [tronqué]"
            cv2.putText(img, info, (PX, y+(ST.LINES_VIS+1)*lh),
                        FONT, 0.68, C_DIM, 1, cv2.LINE_AA)

            # Hint scroll
            if ST.gesture == "OPEN":
                cv2.putText(img, "◆ SCROLL ACTIF", (PX, y+(ST.LINES_VIS+2)*lh),
                            FONT, 0.72, _col(C_SCROLL,0.8), 1, cv2.LINE_AA)
    else:
        # Liste compacte entrées
        n_dirs  = sum(1 for n in ST.nodes[1:] if n.is_dir)
        n_files = sum(1 for n in ST.nodes[1:] if not n.is_dir)
        cv2.putText(img, f"{n_dirs} dossiers  {n_files} fichiers",
                    (PX,y), FONT, 0.78, C_DIM, 1, cv2.LINE_AA)
        y += 20

        max_list = min(len(ST.nodes)-1, 24)
        lh       = 17
        for i, n in enumerate(ST.nodes[1:max_list+1]):
            is_hl = (n.node_id == ST.highlighted)
            pre   = "▸ " if n.is_dir else "  "
            lbl   = n.label[:30]
            col   = C_CYAN if is_hl else (C_BLUE if n.is_dir else C_DIM)
            aa    = 0.95 if is_hl else 0.60
            cv2.putText(img, pre+lbl, (PX, y+i*lh), FONT, 0.72, _col(col,aa), 1, cv2.LINE_AA)
        if len(ST.nodes)-1 > max_list:
            cv2.putText(img, f"  + {len(ST.nodes)-1-max_list} autres",
                        (PX, y+max_list*lh), FONT, 0.68, C_DIM, 1, cv2.LINE_AA)

    # ── Légende ────────────────────────────────────────────────────────────
    cv2.line(img, (px,H-125),(W-6,H-125),(26,26,26),1)
    legend = [
        ("index", "orbiter + pointer",  C_GREEN),
        ("pinch", "ouvrir  (hold)",     C_CYAN),
        ("fist",  "retour  (hold)",     C_AMBER),
        ("peace", "cachés  (hold)",     C_BLUE),
        ("open",  "scroller contenu",   C_SCROLL),
    ]
    for i, (g, d, c) in enumerate(legend):
        cv2.putText(img, f"{g:<6}  {d}", (PX, H-104+i*21), FONT, 0.74, _col(c,0.70), 1, cv2.LINE_AA)

    # Hold bar
    now = time.perf_counter()
    for g, t0 in ST.hold.items():
        prog = min(1.0, (now-t0)/ST.HOLD_DUR)
        bw   = int((W-px-28)*prog)
        cv2.rectangle(img,(PX,H-8),(PX+bw,H-4),C_CYAN,-1)
        cv2.rectangle(img,(PX,H-8),(W-14, H-4),C_DIM, 1)

    # Geste actuel
    g_colors = {"PINCH":C_CYAN,"FIST":C_AMBER,"PEACE":C_BLUE,"OPEN":C_SCROLL,"INDEX":C_GREEN}
    gc = g_colors.get(ST.gesture, C_DIM)
    cv2.putText(img, ST.gesture, (W-88,24), FONT, 0.85, _col(gc,0.88), 1, cv2.LINE_AA)

    # Indicateur fichiers cachés
    if ST.show_hidden:
        cv2.putText(img, "hidden ON", (PX,H-130), FONT, 0.72, _col(C_AMBER,0.75), 1, cv2.LINE_AA)

    # Points doigt
    tx,ty = int(ST.tip_x), int(ST.tip_y)
    mx,my = int(ST.mid_x), int(ST.mid_y)
    cv2.line  (img,(tx,ty),(mx,my),_col(C_WHITE,0.45),1,cv2.LINE_AA)
    cv2.circle(img,(tx,ty),6,_col(C_WHITE,0.75),-1,cv2.LINE_AA)
    cv2.circle(img,(mx,my),4,_col(C_DIM,  0.75),-1,cv2.LINE_AA)

    # Boussole
    _draw_compass(img, px + PANEL_W - 38, H-52)


def _draw_compass(img, cx, cy):
    r = 24
    cv2.circle(img,(cx,cy),r,(28,28,28),1,cv2.LINE_AA)
    ax = cx + int(r*0.82*math.sin(ST.yaw))
    ay = cy - int(r*0.82*math.cos(ST.yaw)*0.5)
    cv2.line  (img,(cx,cy),(ax,ay),C_DIM,1,cv2.LINE_AA)
    cv2.circle(img,(ax,ay),3,C_WHITE,-1)
    po = int(r*0.62*math.sin(ST.pitch))
    cv2.line  (img,(cx,cy-r//2),(cx,cy+r//2),(28,28,28),1)
    cv2.circle(img,(cx,cy+po),3,C_DIM,-1)


# Scanlines
_sl = np.ones((H,W,3),np.uint8)*255
_sl[::4,:,:] = 170


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    import sys
    start = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path.home()
    if not start.is_dir(): start = start.parent
    ST.cwd = start; ST._rebuild()

    base = python.BaseOptions(model_asset_path="hand_landmarker.task")
    opts = vision.HandLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.50,
        min_tracking_confidence=0.50,
        result_callback=_mp_cb,
    )
    det = vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): print("Webcam introuvable"); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    canvas = np.zeros((H,W,3),np.uint8)
    fi=0; prev_t=time.perf_counter()
    fps_c=0; fps_d=0; fps_t=time.perf_counter()

    print("╔═══════════════════════════════════════════════╗")
    print("║  FILE SYSTEM MEMORY PALACE  v3                ║")
    print("║  python script.py [dossier]                   ║")
    print("║                                               ║")
    print("║  ☞  index  → orbiter + pointer                ║")
    print("║  🤌 pinch  → ouvrir dossier/fichier (0.6s)    ║")
    print("║  ✊ fist   → retour / fermer fichier (0.6s)   ║")
    print("║  ✌  peace  → fichiers cachés (0.6s)           ║")
    print("║  🖐 open   → scroller le contenu              ║")
    print("║  Q → quitter                                  ║")
    print("╚═══════════════════════════════════════════════╝")
    print(f"  Dossier : {ST.cwd}")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame  = cv2.flip(frame,1)
        now    = time.perf_counter()
        dt     = min(now-prev_t, 0.05); prev_t=now; fi+=1

        # MediaPipe (1 frame / 2)
        if fi%2==0:
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            mpi = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            det.detect_async(mpi, int(now*1000))

        with _lock: res=_res[0]
        lm=None; raw=None
        if res and res.hand_landmarks:
            lm  = res.hand_landmarks[0]
            raw = _raw_gesture(lm)

        ST.update(lm, raw, now)
        ST.tick(dt)

        proj           = ST.project_all()
        cam_M          = ST.cam()
        ST.highlighted = find_best_node(ST.nodes, cam_M, ST.cx, ST.cy)

        # ── Canvas ──────────────────────────────────────────────────────
        canvas[:] = C_BG
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        bgr  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if bgr.shape[:2]!=(H,W): bgr=cv2.resize(bgr,(W,H))
        cv2.addWeighted(canvas,1.0,bgr,0.09,0,canvas)

        # Skeleton main
        if lm:
            for s,e in HAND_CONN:
                cv2.line(canvas,
                         (int(lm[s].x*W),int(lm[s].y*H)),
                         (int(lm[e].x*W),int(lm[e].y*H)),
                         (18,18,18),1)
            cv2.circle(canvas,(int(lm[8].x*W),int(lm[8].y*H)),5,C_WHITE,-1)

        _draw_scene(canvas, proj)
        _draw_panel(canvas)

        cv2.multiply(canvas,_sl,dst=canvas,scale=1/255.0,dtype=cv2.CV_8U)

        fps_c+=1
        if now-fps_t>=1.: fps_d=fps_c; fps_c=0; fps_t=now
        cv2.putText(canvas,f"{fps_d}fps",(10,18),FONT,0.78,(33,33,33),1)

        cv2.imshow("File System Memory Palace",canvas)
        if cv2.waitKey(1)&0xFF==ord("q"): break

    det.close(); cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
