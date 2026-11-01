"""
File System Memory Palace v3 .
=========================================================

"""

import hashlib
import math
import textwrap
from collections import deque
from pathlib import Path

import numpy as np

# ─── Dimensions ───────────────────────────────────────────────────────────────
W, H = 1280, 720
PANEL_W = 340
GRAPH_W = W - PANEL_W
CX = GRAPH_W // 2
CY = H // 2
FOCAL = 680.0

# ─── Couleurs BGR ─────────────────────────────────────────────────────────────
C_BG = (25, 19, 13)
C_WHITE = (244, 239, 229)
C_DIM = (165, 148, 127)
C_DIM2 = (51, 42, 32)
C_CYAN = (190, 227, 105)
C_BLUE = (250, 182, 114)
C_AMBER = (107, 201, 250)
C_GRAY_F = (180, 163, 144)
C_GREEN = (50, 190, 50)
C_SCROLL = (75, 150, 230)
C_RED = (50, 50, 195)

HAND_CONN = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
]

TEXT_EXTS = {
    ".txt",
    ".md",
    ".py",
    ".js",
    ".ts",
    ".jsx",
    ".tsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".sh",
    ".bash",
    ".zsh",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".rs",
    ".go",
    ".java",
    ".rb",
    ".php",
    ".html",
    ".css",
    ".scss",
    ".svg",
    ".xml",
    ".csv",
    ".env",
    ".gitignore",
    ".dockerfile",
    "",
    ".log",
    ".conf",
    ".fish",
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

    rng = np.random.default_rng(
        int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")
    )
    poses = []

    def ring(n, radius, y_spread):
        pts = []
        for i in range(n):
            theta = (i / max(n, 1)) * 2 * math.pi + rng.uniform(-0.15, 0.15)
            phi = rng.uniform(-y_spread, y_spread)
            r3d = rng.uniform(radius * 0.80, radius * 1.20)
            dx = r3d * math.cos(phi) * math.cos(theta)
            dy = r3d * math.sin(phi) * 0.65
            dz = r3d * math.cos(phi) * math.sin(theta)
            pts.append(np.array([dx, dy, dz], np.float32))
        return pts

    poses += ring(n_dirs, 195, 0.45)
    poses += ring(n_files, 335, 0.65)
    _layout_cache[key] = poses
    return poses


# ══════════════════════════════════════════════════════════════════════════════
#  NŒUD
# ══════════════════════════════════════════════════════════════════════════════
class FileNode:
    __slots__ = ("path", "label", "is_dir", "pos3d", "node_id")

    def __init__(self, path: Path, node_id: int, pos3d: np.ndarray):
        self.path = path
        self.label = path.name or str(path)
        self.is_dir = path.is_dir()
        self.pos3d = pos3d.astype(np.float32)
        self.node_id = node_id


def _build_nodes(cwd: Path, show_hidden: bool) -> list[FileNode]:
    nodes: list[FileNode] = [FileNode(cwd, 0, np.zeros(3, np.float32))]

    try:
        entries = sorted(cwd.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError:
        return nodes

    if not show_hidden:
        entries = [e for e in entries if not e.name.startswith(".")]

    dirs = [e for e in entries if e.is_dir()]
    files = [e for e in entries if not e.is_dir()]
    poses = _get_layout(cwd, len(dirs), len(files))

    for i, e in enumerate(dirs + files):
        pos = poses[i] if i < len(poses) else np.zeros(3, np.float32)
        nodes.append(FileNode(e, i + 1, pos))

    return nodes


def _build_edges(nodes: list[FileNode]) -> list[tuple[int, int]]:
    return [(0, n.node_id) for n in nodes[1:]]


# ══════════════════════════════════════════════════════════════════════════════
#  PROJECTION
# ══════════════════════════════════════════════════════════════════════════════
def make_cam(yaw: float, pitch: float, dist: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = Rx @ Ry
    M[2, 3] = dist
    return M


def project(p3d: np.ndarray, M: np.ndarray):
    p = M[:3, :3] @ p3d + M[:3, 3]
    depth = p[2]
    if depth < 40:
        return None, None, depth
    return (CX + FOCAL * p[0] / depth, CY - FOCAL * p[1] / depth, depth)


# ══════════════════════════════════════════════════════════════════════════════
#  LISSAGE — Exponential Moving Average + filtre Kalman léger pour le scroll
# ══════════════════════════════════════════════════════════════════════════════
class EMA:
    """Exponential Moving Average — simple et stable."""

    def __init__(self, alpha: float, init: float = 0.0):
        self.alpha = alpha
        self.val = init

    def update(self, x: float) -> float:
        self.val += self.alpha * (x - self.val)
        return self.val

    def reset(self, x: float):
        self.val = x


class VelocityEMA:
    """EMA avec amortissement de vélocité pour la caméra."""

    def __init__(self, alpha_pos: float, alpha_vel: float, init: float = 0.0):
        self.val = init
        self.vel = 0.0
        self.ap = alpha_pos
        self.av = alpha_vel

    def update(self, target: float) -> float:
        error = target - self.val
        self.vel += self.av * (error * self.ap - self.vel)
        self.val += self.vel
        return self.val

    def reset(self, x: float):
        self.val = x
        self.vel = 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  CLASSIFICATION DE GESTES — stable via buffer d'historique
# ══════════════════════════════════════════════════════════════════════════════
GESTURE_HISTORY = 10  # frames d'historique
GESTURE_THRESH = 0.70  # fraction nécessaire pour changer (hysteresis)


def _raw_gesture(lm) -> str:
    """Classify brut depuis les landmarks."""
    # Distances inter-doigts pour pinch robuste
    d_ip = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)  # pouce-index
    d_mp = math.hypot(lm[4].x - lm[12].x, lm[4].y - lm[12].y)  # pouce-majeur

    if d_ip < 0.075 or d_mp < 0.070:
        return "PINCH"

    # Doigts levés (comparaison articulation proxim/distale)
    thumb = 1 if lm[4].x < lm[3].x else 0  # pour main droite
    fingers = tuple(1 if lm[t].y < lm[t - 2].y else 0 for t in (8, 12, 16, 20))
    f = (thumb,) + fingers

    if f == (0, 0, 0, 0, 0):
        return "FIST"
    elif f == (0, 1, 0, 0, 0):
        return "INDEX"
    elif f == (0, 1, 1, 0, 0):
        return "PEACE"
    elif f == (1, 1, 1, 1, 1):
        return "OPEN"
    elif fingers == (1, 0, 0, 0):
        return "INDEX"  # pouce variant
    elif sum(fingers) == 0:
        return "FIST"
    elif sum(fingers) >= 4:
        return "OPEN"
    return "OTHER"


class GestureFilter:
    def __init__(self):
        self._hist = deque(maxlen=GESTURE_HISTORY)
        self.current = "NONE"

    def update(self, raw: str | None) -> str:
        if raw is None:
            self._hist.clear()
            self.current = "NONE"
            return "NONE"

        self._hist.append(raw)
        if len(self._hist) < 3:
            return self.current

        # Compter les occurrences
        counts: dict[str, int] = {}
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
def find_best_node(
    nodes: list[FileNode],
    cam_M: np.ndarray,
    cursor_x: float,
    cursor_y: float,
    max_angle_px: float = 80.0,
) -> int | None:
    """
    Projette un rayon depuis la caméra vers le curseur et trouve le nœud
    le plus proche angulairment. Beaucoup plus stable que la distance 2D.
    """
    best_id = None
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
            best_id = n.node_id

    return best_id


# ══════════════════════════════════════════════════════════════════════════════
#  APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
class App:
    def __init__(self, cwd: Path):
        self.cwd = cwd.resolve()
        self.show_hidden = False
        self.nodes: list[FileNode] = []
        self.edges: list[tuple] = []
        self._rebuild()

        # Caméra — valeurs target et réelles séparées
        self.yaw_tgt = 0.25
        self.yaw = 0.25
        self.pitch_tgt = -0.12
        self.pitch = -0.12
        self.dist_tgt = 760.0
        self.dist = 760.0

        self._ema_yaw = VelocityEMA(0.10, 0.35, init=self.yaw)
        self._ema_pitch = VelocityEMA(0.08, 0.30, init=self.pitch)
        self._ema_dist = EMA(0.06, init=self.dist)

        # Zoom animé
        self.zoom_anim = 1.0
        self.zoom_origin = self.dist
        self.zoom_target = self.dist
        self.ZOOM_DUR = 0.50

        # Sélection
        self.highlighted: int | None = None

        # Fichier ouvert
        self.open_path: Path | None = None
        self.file_lines: list[str] = []
        self.file_scroll_f = 0.0  # float, lissé
        self.file_scroll = 0  # int, ligne affichée
        self.file_error = ""
        self.file_truncated = False
        self.LINES_VIS = 29

        # Scroll EMA (position Y de la main)
        self._ema_scroll = EMA(0.04, init=0.5)
        self._scroll_active = False

        # Main tracking — EMA sur position du doigt
        self._first = True
        self._ema_cx = EMA(0.12, init=0.5)
        self._ema_cy = EMA(0.10, init=0.5)
        self.cx = 0.5
        self.cy = 0.5
        self.tip_x = W * 0.5
        self.tip_y = H * 0.4
        self.mid_x = W * 0.5
        self.mid_y = H * 0.5

        # Gestes
        self.gf = GestureFilter()
        self.gesture = "NONE"
        self.hold: dict[str, float] = {}
        self.last_act = 0.0
        self.HOLD_DUR = 0.55
        self.COOLDOWN = 0.60

        # Historique navigation
        self.history: list[Path] = []

    # ── Graphe ──────────────────────────────────────────────────────────────
    def _rebuild(self):
        self.nodes = _build_nodes(self.cwd, self.show_hidden)
        self.edges = _build_edges(self.nodes)
        self.highlighted = None

    def navigate_to(self, path: Path, now: float):
        if not path.is_dir():
            self.file_error = "[directory no longer available]"
            return
        self.history.append(self.cwd)
        self.cwd = path
        self._rebuild()
        self._zoom_to(760.0)
        self.yaw_tgt = 0.25
        self._ema_yaw.reset(0.25)
        self.yaw = 0.25
        self.pitch_tgt = -0.12
        self._ema_pitch.reset(-0.12)
        self.pitch = -0.12
        self.open_path = None
        self.last_act = now

    def go_back(self, now: float):
        if self.open_path is not None:
            self.open_path = None
            self.last_act = now
            return
        if self.history:
            self.cwd = self.history.pop()
            self._rebuild()
            self._zoom_to(760.0)
            self.last_act = now

    def open_file(self, path: Path, now: float):
        self.open_path = path
        self.file_scroll = 0
        self.file_scroll_f = 0.0
        self._ema_scroll.reset(0.5)
        self.file_error = ""
        self.file_truncated = False
        self.file_lines = []
        ext = path.suffix.lower()

        if ext not in TEXT_EXTS and ext != "":
            self.file_error = f"[binary / non-text: {ext or 'no extension'}]"
            self.last_act = now
            return
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_FILE_BYTES + 1)
            self.file_truncated = len(raw) > MAX_FILE_BYTES
            raw = raw[:MAX_FILE_BYTES]
            if b"\x00" in raw:
                self.file_error = "[binary content]"
                self.last_act = now
                return
            text = None
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    text = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            if text is None:
                self.file_error = "[unable to decode]"
                self.last_act = now
                return
            self.file_lines = []
            for raw_line in text.splitlines():
                self.file_lines.extend(
                    textwrap.wrap(
                        raw_line.expandtabs(4),
                        width=43,
                        replace_whitespace=False,
                        drop_whitespace=False,
                    )
                    or [""]
                )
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
        M = self.cam()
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
        self.zoom_anim = 0.0

    def tick(self, dt: float):
        # Zoom
        if self.zoom_anim < 1.0:
            self.zoom_anim = min(1.0, self.zoom_anim + dt / self.ZOOM_DUR)
            t = self.zoom_anim**2 * (3 - 2 * self.zoom_anim)
            self.dist_tgt = self.zoom_origin + (self.zoom_target - self.zoom_origin) * t

        # Lissage caméra
        self.yaw = self._ema_yaw.update(self.yaw_tgt)
        self.pitch = self._ema_pitch.update(self.pitch_tgt)
        self.dist = self._ema_dist.update(self.dist_tgt)

        # Scroll fichier
        if self.open_path and self.file_lines and self.gesture == "OPEN":
            smoothed = self._ema_scroll.update(self.cy)
            max_scroll = max(0, len(self.file_lines) - self.LINES_VIS)
            self.file_scroll = int(smoothed * max_scroll)
        elif self.gesture != "OPEN":
            # On ne reset pas — on garde la position
            pass

    # ── Update gestes ────────────────────────────────────────────────────────
    def update(self, lm, raw_gest: str | None, now: float):
        gesture = self.gf.update(raw_gest)
        self.gesture = gesture

        if lm is None:
            self._first = True
            self.hold.clear()
            return

        # Coordonnées tip index (normalisées)
        rx, ry = lm[8].x, lm[8].y

        self.tip_x = rx * W
        self.tip_y = ry * H
        self.mid_x = lm[6].x * W
        self.mid_y = lm[6].y * H

        if self._first:
            self._ema_cx.reset(rx)
            self._ema_cy.reset(ry)
            self._first = False

        cx = self._ema_cx.update(rx)
        cy = self._ema_cy.update(ry)
        self.cx, self.cy = cx, cy

        # ── Rotation caméra ─────────────────────────────────────────────
        if gesture in ("INDEX", "OTHER"):
            self.yaw_tgt = (cx - 0.5) * 2.1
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
        _hold("FIST", lambda: self.go_back(now))
        _hold("PEACE", lambda: self._toggle_hidden(now))

    def _toggle_hidden(self, now: float):
        self.show_hidden = not self.show_hidden
        self._rebuild()
        self.last_act = now
