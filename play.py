#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import importlib
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pygame

import backgammon


# ----------------------------- Agent list -----------------------------

AGENTS = [
    "human",
    "random_player",
    "pubeval_player",
    "gnubg_player",
    "agent_micro",
    "agent_dropout",
    "agent_dual_final",
    "agent_dual_observer",
    "agent_bjarni",
    "agent_encoder_dropout",
    "agent_transformer",
    "agent_ac_adv",
    "agent_group5_submit",
    "agent_ppo",
    "agent_neural_plain",
    "agent_dual",
    "agent_tesauro_relu",
    "agent_sarsa",
]


# ----------------------------- Utilities -----------------------------

def is_empty_move(move) -> bool:
    if move is None:
        return True
    if isinstance(move, (list, tuple)):
        return len(move) == 0
    if isinstance(move, np.ndarray):
        return move.size == 0
    return False


def opening_toss():
    """Return (starter_player, dice) with dice non-doubles."""
    while True:
        d1 = np.random.randint(1, 7)
        d2 = np.random.randint(1, 7)
        if d1 == d2:
            continue
        starter = +1 if d1 > d2 else -1
        return starter, np.array([d1, d2], dtype=np.int32)


def roll_dice():
    return backgammon.roll_dice().astype(np.int32)


def points_for_winner(final_board: np.ndarray, winner: int) -> int:
    """1/2/3 points: single/gammon/backgammon."""
    b = np.asarray(final_board, dtype=np.int32)
    loser = -winner

    if loser == +1:
        loser_off = int(b[27])
        if loser_off > 0:
            return 1
        on_bar = (b[25] > 0)
        in_winner_home = np.any(b[19:25] > 0)  # + checkers in 19..24
        return 3 if (on_bar or in_winner_home) else 2
    else:
        loser_off = int(-b[28])
        if loser_off > 0:
            return 1
        on_bar = (b[26] < 0)
        in_winner_home = np.any(b[1:7] < 0)    # - checkers in 1..6
        return 3 if (on_bar or in_winner_home) else 2


def normalize_move_sequence(mv: Any) -> List[Tuple[int, int]]:
    """
    Convert agent move return to a list of single moves [(start,end), ...].
    Your agents usually return:
      - [] for no move
      - np.ndarray shape (k,2) where k=1 or 2
      - sometimes list-like
    """
    if is_empty_move(mv):
        return []
    arr = np.asarray(mv, dtype=np.int32)
    if arr.ndim == 1 and arr.shape[0] == 2:
        return [(int(arr[0]), int(arr[1]))]
    if arr.ndim == 2 and arr.shape[1] == 2:
        out = []
        for i in range(arr.shape[0]):
            s, e = int(arr[i, 0]), int(arr[i, 1])
            if s >= 0 and e >= 0:
                out.append((s, e))
        return out
    return []


# ----------------------------- UI Geometry -----------------------------

@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int
    def contains(self, px: int, py: int) -> bool:
        return (self.x <= px < self.x + self.w) and (self.y <= py < self.y + self.h)


class BoardUI:
    def __init__(self, width=1180, height=680):
        self.W = width
        self.H = height

        self.margin = 40
        self.bar_w = 90

        self.board_left = self.margin
        self.board_right = self.W - self.margin - 140  # leave space for off + UI
        self.board_top = self.margin + 110              # leave space for menus
        self.board_bottom = self.H - self.margin

        self.mid_y = (self.board_top + self.board_bottom) // 2

        usable_w = (self.board_right - self.board_left) - self.bar_w
        self.point_w = usable_w // 12

        self.bar_left = self.board_left + 6 * self.point_w
        self.bar_right = self.bar_left + self.bar_w

        # off areas (right)
        self.off_w = 110
        self.off_plus_rect = Rect(self.board_right + 18, self.mid_y + 10, self.off_w, (self.board_bottom - self.mid_y) - 20)
        self.off_minus_rect = Rect(self.board_right + 18, self.board_top + 10, self.off_w, (self.mid_y - self.board_top) - 20)

        # dice area (center)
        self.dice_size = 56
        self.die1_rect = Rect((self.board_left + self.board_right)//2 - 74, self.mid_y - 30, self.dice_size, self.dice_size)
        self.die2_rect = Rect((self.board_left + self.board_right)//2 + 18, self.mid_y - 30, self.dice_size, self.dice_size)

        # precompute clickable point lanes
        self.point_lane: Dict[int, Rect] = {}
        self._build_point_lanes()

        # checker geometry
        self.checker_r = max(10, int(self.point_w * 0.28))
        self.stack_spacing = self.checker_r * 2 + 2

    def _x_for_point_column(self, col0_11: int) -> int:
        if col0_11 < 6:
            return self.board_left + col0_11 * self.point_w
        else:
            return self.bar_right + (col0_11 - 6) * self.point_w

    def _build_point_lanes(self):
        # Top row: points 13..18 (left), 19..24 (right)
        for k in range(6):
            x = self._x_for_point_column(k)
            self.point_lane[13 + k] = Rect(x, self.board_top, self.point_w, (self.mid_y - self.board_top))
        for k in range(6):
            x = self._x_for_point_column(6 + k)
            self.point_lane[19 + k] = Rect(x, self.board_top, self.point_w, (self.mid_y - self.board_top))

        # Bottom row: points 12..7 (left), 6..1 (right)
        for k in range(6):
            x = self._x_for_point_column(k)
            self.point_lane[12 - k] = Rect(x, self.mid_y, self.point_w, (self.board_bottom - self.mid_y))
        for k in range(6):
            x = self._x_for_point_column(6 + k)
            self.point_lane[6 - k] = Rect(x, self.mid_y, self.point_w, (self.board_bottom - self.mid_y))

    def click_to_location(self, mx: int, my: int) -> Optional[int]:
        # points
        for p, r in self.point_lane.items():
            if r.contains(mx, my):
                return p

        # bar
        if self.bar_left <= mx < self.bar_right:
            if my >= self.mid_y:
                return 25  # +1 bar (lower)
            else:
                return 26  # -1 bar (upper)

        # off
        if self.off_plus_rect.contains(mx, my):
            return 27
        if self.off_minus_rect.contains(mx, my):
            return 28

        return None

    def center_of_location(self, loc: int, for_player: int) -> Tuple[int, int]:
        """
        Return a plausible center coordinate for animating a checker at loc.
        For points: lane center; for bar/off: center of their rectangles.
        For points we bias y toward the stacking region depending on player sign.
        """
        if 1 <= loc <= 24:
            r = self.point_lane[loc]
            cx = r.x + r.w // 2
            is_top = (r.y < self.mid_y)
            # stack grows down on top row, up on bottom row
            if is_top:
                cy = r.y + 34
            else:
                cy = r.y + r.h - 34
            return cx, cy

        if loc == 25:  # +1 bar (lower)
            cx = (self.bar_left + self.bar_right) // 2
            cy = self.mid_y + 40
            return cx, cy
        if loc == 26:  # -1 bar (upper)
            cx = (self.bar_left + self.bar_right) // 2
            cy = self.mid_y - 40
            return cx, cy
        if loc == 27:
            cx = self.off_plus_rect.x + self.off_plus_rect.w // 2
            cy = self.off_plus_rect.y + 40
            return cx, cy
        if loc == 28:
            cx = self.off_minus_rect.x + self.off_minus_rect.w // 2
            cy = self.off_minus_rect.y + 40
            return cx, cy

        return self.W // 2, self.H // 2


# ----------------------------- Widgets (dropdown) -----------------------------
class Dropdown:
    def __init__(self, rect: Rect, options: List[str], selected: str, label: str, max_visible: int = 10):
        self.rect = rect
        self.options = options
        self.selected = selected
        self.label = label
        self.open = False

        self.max_visible = max_visible
        self.scroll = 0  # index of first visible option when open

    def _visible_count(self) -> int:
        return min(len(self.options), self.max_visible)

    def _clamp_scroll(self):
        max_scroll = max(0, len(self.options) - self._visible_count())
        self.scroll = max(0, min(self.scroll, max_scroll))

    def draw(self, surface, font):
        # label
        lab = font.render(self.label, True, (0, 0, 0))
        surface.blit(lab, (self.rect.x, self.rect.y - 18))

        # box
        pygame.draw.rect(surface, (255, 255, 255),
                         pygame.Rect(self.rect.x, self.rect.y, self.rect.w, self.rect.h), border_radius=8)
        pygame.draw.rect(surface, (0, 0, 0),
                         pygame.Rect(self.rect.x, self.rect.y, self.rect.w, self.rect.h), width=2, border_radius=8)

        txt = font.render(self.selected, True, (0, 0, 0))
        surface.blit(txt, (self.rect.x + 10, self.rect.y + (self.rect.h - txt.get_height()) // 2))

        # caret
        pygame.draw.polygon(surface, (0, 0, 0),
                            [(self.rect.x + self.rect.w - 20, self.rect.y + self.rect.h // 2 - 4),
                             (self.rect.x + self.rect.w - 10, self.rect.y + self.rect.h // 2 - 4),
                             (self.rect.x + self.rect.w - 15, self.rect.y + self.rect.h // 2 + 4)])

        if not self.open:
            return

        self._clamp_scroll()

        item_h = self.rect.h
        vis = self._visible_count()
        box_h = item_h * vis
        box = pygame.Rect(self.rect.x, self.rect.y + self.rect.h + 6, self.rect.w, box_h)

        pygame.draw.rect(surface, (255, 255, 255), box, border_radius=8)
        pygame.draw.rect(surface, (0, 0, 0), box, width=2, border_radius=8)

        start = self.scroll
        end = self.scroll + vis
        visible_opts = self.options[start:end]

        for i, opt in enumerate(visible_opts):
            ry = box.y + i * item_h
            r = pygame.Rect(box.x, ry, box.w, item_h)
            if opt == self.selected:
                pygame.draw.rect(surface, (220, 240, 255), r)
            t = font.render(opt, True, (0, 0, 0))
            surface.blit(t, (r.x + 10, r.y + (item_h - t.get_height()) // 2))

        # Optional: tiny scroll indicator
        if len(self.options) > vis:
            # draw a simple scrollbar on the right
            track = pygame.Rect(box.right - 8, box.y + 4, 4, box.h - 8)
            pygame.draw.rect(surface, (220, 220, 220), track, border_radius=3)

            max_scroll = len(self.options) - vis
            thumb_h = max(10, int(track.h * (vis / len(self.options))))
            thumb_y = track.y + int((track.h - thumb_h) * (self.scroll / max_scroll))
            thumb = pygame.Rect(track.x, thumb_y, track.w, thumb_h)
            pygame.draw.rect(surface, (120, 120, 120), thumb, border_radius=3)

    def handle_click(self, mx: int, my: int) -> Optional[str]:
        # click on main box toggles open
        if Rect(self.rect.x, self.rect.y, self.rect.w, self.rect.h).contains(mx, my):
            self.open = not self.open
            return None

        if not self.open:
            return None

        # click in list
        item_h = self.rect.h
        vis = self._visible_count()
        box_y = self.rect.y + self.rect.h + 6
        box_h = item_h * vis
        box = Rect(self.rect.x, box_y, self.rect.w, box_h)

        if not box.contains(mx, my):
            self.open = False
            return None

        idx = int((my - box_y) // item_h)
        opt_idx = self.scroll + idx

        if 0 <= idx < vis and 0 <= opt_idx < len(self.options):
            self.selected = self.options[opt_idx]
            self.open = False
            return self.selected

        return None

    def handle_wheel(self, wheel_y: int, mx: int, my: int):
        """
        wheel_y: pygame mouse wheel y (positive = up, negative = down)
        Only scroll when open and mouse is over the dropdown list area.
        """
        if not self.open:
            return

        item_h = self.rect.h
        vis = self._visible_count()
        box_y = self.rect.y + self.rect.h + 6
        box_h = item_h * vis
        box = Rect(self.rect.x, box_y, self.rect.w, box_h)

        if not box.contains(mx, my):
            return

        # Up wheel => scroll up (decrease index). Down wheel => scroll down.
        if wheel_y > 0:
            self.scroll -= 1
        elif wheel_y < 0:
            self.scroll += 1

        self._clamp_scroll()


# ----------------------------- Rendering -----------------------------

def draw_die_pips(surface, rect: Rect, value: int, selected: bool, used: bool):
    x, y, w, h = rect.x, rect.y, rect.w, rect.h
    fill = (235, 235, 235) if used else (255, 255, 255)
    pygame.draw.rect(surface, fill, pygame.Rect(x, y, w, h), border_radius=10)
    pygame.draw.rect(surface, (0, 0, 0), pygame.Rect(x, y, w, h), width=2, border_radius=10)
    if selected and not used:
        pygame.draw.rect(surface, (0, 180, 0), pygame.Rect(x - 3, y - 3, w + 6, h + 6), width=3, border_radius=12)

    # pip positions in 3x3 grid
    cx = x + w // 2
    cy = y + h // 2
    dx = w * 0.22
    dy = h * 0.22

    spots = {
        "TL": (cx - dx, cy - dy),
        "TR": (cx + dx, cy - dy),
        "ML": (cx - dx, cy),
        "MR": (cx + dx, cy),
        "BL": (cx - dx, cy + dy),
        "BR": (cx + dx, cy + dy),
        "C":  (cx, cy),
    }

    # standard pip patterns
    pips = {
        1: ["C"],
        2: ["TL", "BR"],
        3: ["TL", "C", "BR"],
        4: ["TL", "TR", "BL", "BR"],
        5: ["TL", "TR", "C", "BL", "BR"],
        6: ["TL", "ML", "BL", "TR", "MR", "BR"],
    }

    r = max(3, int(w * 0.08))
    for key in pips[int(value)]:
        px, py = spots[key]
        pygame.draw.circle(surface, (0, 0, 0), (int(px), int(py)), r)


def draw_board(surface, ui: BoardUI, board: np.ndarray,
               legal_starts: Optional[set] = None,
               legal_ends_for_selected: Optional[set] = None,
               selected_from: Optional[int] = None,
               message: str = "",
               anim_overlay: Optional[dict] = None):
    surface.fill((30, 120, 60))  # table green

    # playfield
    pygame.draw.rect(surface, (210, 180, 130),
                     pygame.Rect(ui.board_left, ui.board_top, ui.board_right - ui.board_left, ui.board_bottom - ui.board_top),
                     border_radius=18)
    pygame.draw.rect(surface, (0, 0, 0),
                     pygame.Rect(ui.board_left, ui.board_top, ui.board_right - ui.board_left, ui.board_bottom - ui.board_top),
                     width=3, border_radius=18)

    # bar
    pygame.draw.rect(surface, (160, 160, 160),
                     pygame.Rect(ui.bar_left, ui.board_top, ui.bar_w, ui.board_bottom - ui.board_top))

    # triangles
    light = (240, 240, 240)
    dark = (150, 150, 150)

    def tri(x0, y0, w, h, up: bool, color):
        if up:
            pts = [(x0, y0 + h), (x0 + w, y0 + h), (x0 + w / 2, y0)]
        else:
            pts = [(x0, y0), (x0 + w, y0), (x0 + w / 2, y0 + h)]
        pygame.draw.polygon(surface, color, pts)
        pygame.draw.polygon(surface, (0, 0, 0), pts, width=1)

    top_h = ui.mid_y - ui.board_top
    bot_h = ui.board_bottom - ui.mid_y
    for col in range(12):
        x = ui._x_for_point_column(col)
        c = dark if (col % 2 == 0) else light
        tri(x, ui.board_top, ui.point_w, top_h, up=True, color=c)
        tri(x, ui.mid_y, ui.point_w, bot_h, up=False, color=c)

    # point numbers
    font_small = pygame.font.SysFont("arial", 14)
    def label_point(p: int, y: int):
        r = ui.point_lane[p]
        t = font_small.render(str(p), True, (0, 0, 0))
        surface.blit(t, (r.x + r.w // 2 - t.get_width() // 2, y))

    # top labels
    for k in range(6): label_point(13 + k, ui.board_top + 4)
    for k in range(6): label_point(19 + k, ui.board_top + 4)
    # bottom labels
    for k in range(6): label_point(12 - k, ui.board_bottom - 18)
    for k in range(6): label_point(6 - k, ui.board_bottom - 18)

    # off areas
    pygame.draw.rect(surface, (200, 200, 210), pygame.Rect(ui.off_plus_rect.x, ui.off_plus_rect.y, ui.off_plus_rect.w, ui.off_plus_rect.h), border_radius=10)
    pygame.draw.rect(surface, (0, 0, 0), pygame.Rect(ui.off_plus_rect.x, ui.off_plus_rect.y, ui.off_plus_rect.w, ui.off_plus_rect.h), width=2, border_radius=10)
    pygame.draw.rect(surface, (200, 200, 210), pygame.Rect(ui.off_minus_rect.x, ui.off_minus_rect.y, ui.off_minus_rect.w, ui.off_minus_rect.h), border_radius=10)
    pygame.draw.rect(surface, (0, 0, 0), pygame.Rect(ui.off_minus_rect.x, ui.off_minus_rect.y, ui.off_minus_rect.w, ui.off_minus_rect.h), width=2, border_radius=10)

    off_plus = int(board[27])
    off_minus = int(-board[28])
    font_mid = pygame.font.SysFont("arial", 16, bold=True)
    surface.blit(font_mid.render(f"OFF +1: {off_plus}", True, (0, 0, 0)), (ui.off_plus_rect.x + 8, ui.off_plus_rect.y + 8))
    surface.blit(font_mid.render(f"OFF -1: {off_minus}", True, (0, 0, 0)), (ui.off_minus_rect.x + 8, ui.off_minus_rect.y + 8))

    # highlights
    if legal_starts:
        for p in legal_starts:
            if 1 <= p <= 24 and p in ui.point_lane:
                r = ui.point_lane[p]
                pygame.draw.rect(surface, (255, 220, 0), pygame.Rect(r.x + 2, r.y + 2, r.w - 4, r.h - 4), width=3)
            elif p in (25, 26):
                y = ui.mid_y if p == 25 else ui.board_top
                h = (ui.board_bottom - ui.mid_y) if p == 25 else (ui.mid_y - ui.board_top)
                pygame.draw.rect(surface, (255, 220, 0), pygame.Rect(ui.bar_left + 2, y + 2, ui.bar_w - 4, h - 4), width=3)

    if legal_ends_for_selected:
        for p in legal_ends_for_selected:
            if 1 <= p <= 24 and p in ui.point_lane:
                r = ui.point_lane[p]
                pygame.draw.rect(surface, (0, 200, 255), pygame.Rect(r.x + 2, r.y + 2, r.w - 4, r.h - 4), width=3)
            elif p in (27, 28):
                off = ui.off_plus_rect if p == 27 else ui.off_minus_rect
                pygame.draw.rect(surface, (0, 200, 255), pygame.Rect(off.x + 2, off.y + 2, off.w - 4, off.h - 4), width=3)

    if selected_from is not None:
        if 1 <= selected_from <= 24 and selected_from in ui.point_lane:
            r = ui.point_lane[selected_from]
            pygame.draw.rect(surface, (0, 180, 0), pygame.Rect(r.x + 2, r.y + 2, r.w - 4, r.h - 4), width=3)

    # checkers
    radius = ui.checker_r
    spacing = ui.stack_spacing

    def draw_stack(point_idx: int, count: int, color_rgb):
        r = ui.point_lane[point_idx]
        is_top = (r.y < ui.mid_y)
        cx = r.x + r.w // 2
        if is_top:
            y0 = r.y + radius + 22
            for i in range(abs(count)):
                cy = y0 + i * spacing
                pygame.draw.circle(surface, color_rgb, (cx, cy), radius)
                pygame.draw.circle(surface, (0, 0, 0), (cx, cy), radius, width=2)
        else:
            y0 = r.y + r.h - radius - 22
            for i in range(abs(count)):
                cy = y0 - i * spacing
                pygame.draw.circle(surface, color_rgb, (cx, cy), radius)
                pygame.draw.circle(surface, (0, 0, 0), (cx, cy), radius, width=2)

    # if anim overlay requests hiding the moving checker at source, do it
    hide_from = None
    hide_color = None
    if anim_overlay and anim_overlay.get("hide_source", False):
        hide_from = anim_overlay.get("from")
        hide_color = anim_overlay.get("color_sign")  # +1 or -1

    for p in range(1, 25):
        v = int(board[p])
        if v == 0:
            continue
        if hide_from == p:
            # hide exactly one checker from that stack (the mover)
            if hide_color == +1 and v > 0:
                v = v - 1
            if hide_color == -1 and v < 0:
                v = v + 1
        if v > 0:
            draw_stack(p, v, (245, 245, 245))
        elif v < 0:
            draw_stack(p, v, (20, 20, 20))

    # bar checkers
    plus_bar = int(board[25])
    minus_bar = int(-board[26])
    cx = (ui.bar_left + ui.bar_right) // 2

    if hide_from == 25 and hide_color == +1 and plus_bar > 0:
        plus_bar -= 1
    if hide_from == 26 and hide_color == -1 and minus_bar > 0:
        minus_bar -= 1

    if plus_bar > 0:
        y0 = ui.mid_y + radius + 22
        for i in range(plus_bar):
            cy = y0 + i * spacing
            pygame.draw.circle(surface, (245, 245, 245), (cx, cy), radius)
            pygame.draw.circle(surface, (0, 0, 0), (cx, cy), radius, width=2)

    if minus_bar > 0:
        y0 = ui.mid_y - radius - 22
        for i in range(minus_bar):
            cy = y0 - i * spacing
            pygame.draw.circle(surface, (20, 20, 20), (cx, cy), radius)
            pygame.draw.circle(surface, (0, 0, 0), (cx, cy), radius, width=2)

    # animated moving checker overlay
    if anim_overlay:
        (mx, my) = anim_overlay["pos"]
        color = (245, 245, 245) if anim_overlay["color_sign"] == +1 else (20, 20, 20)
        pygame.draw.circle(surface, color, (int(mx), int(my)), radius)
        pygame.draw.circle(surface, (0, 0, 0), (int(mx), int(my)), radius, width=2)

    # message
    if message:
        font_msg = pygame.font.SysFont("arial", 18)
        t = font_msg.render(message, True, (0, 0, 0))
        surface.blit(t, (ui.board_left, ui.board_top - 30))


# ----------------------------- Animation -----------------------------

@dataclass
class MoveAnim:
    pre_board: np.ndarray
    post_board: np.ndarray
    player: int
    start: int
    end: int
    t0: float
    duration: float  # seconds

    def overlay(self, ui: BoardUI, now: float) -> Optional[dict]:
        u = (now - self.t0) / self.duration
        if u >= 1.0:
            return None
        u = max(0.0, min(1.0, u))
        # ease in/out
        u2 = 0.5 - 0.5 * math.cos(math.pi * u)

        sx, sy = ui.center_of_location(self.start, self.player)
        ex, ey = ui.center_of_location(self.end, self.player)
        mx = sx + (ex - sx) * u2
        my = sy + (ey - sy) * u2

        return {"pos": (mx, my), "from": self.start, "hide_source": True, "color_sign": self.player}


# ----------------------------- Game Controller -----------------------------

class GameController:
    def __init__(self, plus_name: str, minus_name: str):
        self.plus_name = plus_name
        self.minus_name = minus_name
        self.plus_mod = self._load_agent(plus_name)
        self.minus_mod = self._load_agent(minus_name)

        self.board = backgammon.init_board().astype(np.int32)

        self.player, self.dice = opening_toss()
        self.dice_remaining: List[int] = self._expand_dice(self.dice)
        self.selected_die_idx: Optional[int] = None
        self.selected_from: Optional[int] = None

        self.legal_moves_for_die: List[np.ndarray] = []
        self.legal_starts: set = set()
        self.legal_ends_for_selected: set = set()

        self.message = f"Opening toss: player {self.player} starts with {self.dice[0]}-{self.dice[1]}. Click a die."
        self.game_over = False

        self.anim_queue: List[MoveAnim] = []
        self.active_anim: Optional[MoveAnim] = None

        # undo stack for human interaction (single-move undo)
        self.undo_stack: List[np.ndarray] = []
        self.turn_start_player = self.player
        self.turn_start_dice = self.dice.copy()

        # auto-select if doubles
        if len(set(self.dice_remaining)) == 1:
            self.selected_die_idx = 0
            self._recompute_legal_for_selected_die()

    def _load_agent(self, name: str):
        if name == "human":
            return None
        return importlib.import_module(name)

    def _agent_for_player(self, p: int):
        if p == +1:
            return self.plus_mod
        else:
            return self.minus_mod

    def _is_human_turn(self) -> bool:
        return (self.player == +1 and self.plus_name == "human") or (self.player == -1 and self.minus_name == "human")

    def _expand_dice(self, dice: np.ndarray) -> List[int]:
        d1, d2 = int(dice[0]), int(dice[1])
        if d1 == d2:
            return [d1, d1, d1, d1]
        return [d1, d2]

    def start_new_turn(self, dice: Optional[np.ndarray] = None):
        if dice is None:
            self.dice = roll_dice()
        else:
            self.dice = np.asarray(dice, dtype=np.int32)

        self.dice_remaining = self._expand_dice(self.dice)
        self.selected_die_idx = None
        self.selected_from = None
        self.legal_moves_for_die = []
        self.legal_starts = set()
        self.legal_ends_for_selected = set()

        self.undo_stack = [self.board.copy()]  # allow undo back to start-of-turn
        self.turn_start_player = self.player
        self.turn_start_dice = self.dice.copy()

        who = "Human" if self._is_human_turn() else "AI"
        self.message = f"{who} turn: player {self.player} rolled {self.dice[0]}-{self.dice[1]}. Click a die."

        if len(set(self.dice_remaining)) == 1:
            self.selected_die_idx = 0
            self._recompute_legal_for_selected_die()

    def _recompute_legal_for_selected_die(self):
        self.selected_from = None
        self.legal_ends_for_selected = set()

        if self.selected_die_idx is None or self.selected_die_idx >= len(self.dice_remaining):
            self.legal_moves_for_die = []
            self.legal_starts = set()
            return

        die = int(self.dice_remaining[self.selected_die_idx])
        self.legal_moves_for_die = backgammon.legal_move(self.board, die, self.player)
        self.legal_starts = {int(m[0]) for m in self.legal_moves_for_die}
        self.message = f"Player {self.player}: die {die} selected. Click a checker (start)."

        if not self.legal_moves_for_die:
            self.message = f"Player {self.player}: no moves with die {die}. Choose another die."

    def _consume_selected_die(self):
        if self.selected_die_idx is None:
            return
        self.dice_remaining.pop(self.selected_die_idx)
        self.selected_die_idx = None
        self.selected_from = None
        self.legal_moves_for_die = []
        self.legal_starts = set()
        self.legal_ends_for_selected = set()

        if self.dice_remaining:
            self.message = f"Player {self.player}: choose next die."
            if len(set(self.dice_remaining)) == 1:
                self.selected_die_idx = 0
                self._recompute_legal_for_selected_die()
        else:
            # end turn
            self.player = -self.player
            if backgammon.game_over(self.board):
                self.game_over = True
                return
            self.start_new_turn()

    def queue_single_move(self, start: int, end: int, duration=0.22):
        pre = self.board.copy()
        mv = np.array([start, end], dtype=np.int32)
        post = backgammon.update_board(self.board, mv, self.player).astype(np.int32)
        self.board = post  # commit state immediately, but animate using pre->post
        self.anim_queue.append(MoveAnim(pre, post, self.player, start, end, time.time(), duration))

        # record undo snapshot after the move (human only)
        if self._is_human_turn():
            self.undo_stack.append(self.board.copy())

    def step_animation(self):
        if self.active_anim is None and self.anim_queue:
            self.active_anim = self.anim_queue.pop(0)
            self.active_anim.t0 = time.time()

        if self.active_anim is None:
            return

        now = time.time()
        if (now - self.active_anim.t0) >= self.active_anim.duration:
            self.active_anim = None

    def undo_last(self):
        if not self._is_human_turn():
            return
        if len(self.undo_stack) <= 1:
            self.message = "Nothing to undo."
            return
        # pop last board, revert to previous
        self.undo_stack.pop()
        self.board = self.undo_stack[-1].copy()

        # NOTE: dice bookkeeping undo is non-trivial; easiest: reset turn state from turn start and re-play?
        # Here we implement "simple undo" only if you're still choosing the same die step.
        # Practical workaround: undo resets the whole turn to its start.
        self.message = "Undo: reset turn to start."
        self.player = self.turn_start_player
        self.start_new_turn(self.turn_start_dice)

    def handle_click_die(self, which: int):
        if not self._is_human_turn():
            return
        if not self.dice_remaining:
            return

        if len(set(self.dice_remaining)) == 1:
            self.selected_die_idx = 0
            self._recompute_legal_for_selected_die()
            return

        d1, d2 = int(self.dice[0]), int(self.dice[1])
        chosen_val = d1 if which == 0 else d2

        try:
            idx = self.dice_remaining.index(chosen_val)
        except ValueError:
            self.message = f"Die {chosen_val} already used. Pick the other die."
            return

        self.selected_die_idx = idx
        self._recompute_legal_for_selected_die()

    def handle_click_location(self, loc: int):
        if not self._is_human_turn():
            return
        if self.selected_die_idx is None:
            self.message = "Click a die first."
            return
        if not self.legal_moves_for_die:
            self.message = "No legal moves with this die. Choose another die."
            return

        # choose start
        if self.selected_from is None:
            if loc not in self.legal_starts:
                self.message = "Not a legal start. Choose highlighted start."
                return
            self.selected_from = loc
            self.legal_ends_for_selected = {int(m[1]) for m in self.legal_moves_for_die if int(m[0]) == loc}
            self.message = "Now click a destination."
            return

        # choose destination
        if loc not in self.legal_ends_for_selected:
            self.message = "Not a legal destination."
            return

        start = self.selected_from
        end = loc
        self.queue_single_move(start, end)

        self._consume_selected_die()

        if backgammon.game_over(self.board):
            self.game_over = True

    def step_ai_turn_if_needed(self):
        if self.game_over:
            return
        if self._is_human_turn():
            return
        if self.active_anim is not None or self.anim_queue:
            return  # wait until animations done

        agent = self._agent_for_player(self.player)
        if agent is None:
            return

        dice = self.dice.copy()

        if int(dice[0]) == int(dice[1]):
            # doubles: mimic your train.py with i=0 then i=1
            for i_micro in (0, 1):
                mv = agent.action(self.board.copy(), dice, self.player, i=i_micro, train=False)
                for (s, e) in normalize_move_sequence(mv):
                    self.queue_single_move(s, e)
                if backgammon.game_over(self.board):
                    break
        else:
            mv = agent.action(self.board.copy(), dice, self.player, i=0, train=False)
            for (s, e) in normalize_move_sequence(mv):
                self.queue_single_move(s, e)

        # end turn (after committing moves)
        self.player = -self.player
        if backgammon.game_over(self.board):
            self.game_over = True
            return
        self.start_new_turn()


# ----------------------------- Main Loop -----------------------------

def main():
    np.random.seed(42)
    pygame.init()

    ui = BoardUI()
    screen = pygame.display.set_mode((ui.W, ui.H))
    pygame.display.set_caption("Backgammon (click die, click checker, click destination)")

    font = pygame.font.SysFont("arial", 18)
    font_small = pygame.font.SysFont("arial", 16)

    # dropdowns
    plus_dd = Dropdown(Rect(ui.margin, ui.margin, 320, 34), AGENTS, "human", label="+1 (white)")
    minus_dd = Dropdown(Rect(ui.margin + 340, ui.margin, 320, 34), AGENTS, "gnubg_player", label="-1 (black)")
    restart_btn = Rect(ui.margin + 690, ui.margin, 140, 34)

    gc = GameController(plus_dd.selected, minus_dd.selected)

    clock = pygame.time.Clock()
    running = True
    paused = False

    while running:
        clock.tick(60)

        # AI drive (disabled while paused)
        if not paused:
            gc.step_ai_turn_if_needed()
            gc.step_animation()


        # pick which board to render: during active anim, show pre_board + moving overlay
        anim_overlay = None
        render_board = gc.board
        if gc.active_anim is not None:
            render_board = gc.active_anim.pre_board
            anim_overlay = gc.active_anim.overlay(ui, time.time())

        # message
        msg = gc.message
        if paused and not gc.game_over:
            msg = "PAUSED — press SPACE to resume. " + msg

        if gc.game_over:
            winner = +1 if gc.board[27] == 15 else -1
            pts = points_for_winner(gc.board, winner)
            msg = f"GAME OVER. Winner: {winner}  ({pts} point win). Change agents & Restart, or press ESC."

        # legal highlights only for human turns
        legal_starts = gc.legal_starts if gc._is_human_turn() else set()
        legal_ends = gc.legal_ends_for_selected if gc._is_human_turn() else set()

        draw_board(screen, ui, render_board, legal_starts, legal_ends, gc.selected_from, msg, anim_overlay=anim_overlay)

        # dice draw with pips
        d1, d2 = int(gc.dice[0]), int(gc.dice[1])

        used1 = False
        used2 = False
        if gc._is_human_turn() and len(set(gc._expand_dice(gc.dice))) != 1:
            used1 = (d1 not in gc.dice_remaining)
            used2 = (d2 not in gc.dice_remaining)

        sel_val = None
        if gc.selected_die_idx is not None and gc.selected_die_idx < len(gc.dice_remaining):
            sel_val = int(gc.dice_remaining[gc.selected_die_idx])

        draw_die_pips(screen, ui.die1_rect, d1, (sel_val == d1 and not used1), used1)
        draw_die_pips(screen, ui.die2_rect, d2, (sel_val == d2 and not used2), used2)

        # dropdowns + restart button
        plus_dd.draw(screen, font_small)
        minus_dd.draw(screen, font_small)

        pygame.draw.rect(screen, (240, 240, 240), pygame.Rect(restart_btn.x, restart_btn.y, restart_btn.w, restart_btn.h), border_radius=8)
        pygame.draw.rect(screen, (0, 0, 0), pygame.Rect(restart_btn.x, restart_btn.y, restart_btn.w, restart_btn.h), width=2, border_radius=8)
        rt = font_small.render("Restart", True, (0, 0, 0))
        screen.blit(rt, (restart_btn.x + restart_btn.w//2 - rt.get_width()//2, restart_btn.y + restart_btn.h//2 - rt.get_height()//2))

        # quick controls hint
        hint = font_small.render("Controls: click die → start → destination | U=undo (resets turn) | ESC=quit", True, (0, 0, 0))
        screen.blit(hint, (ui.margin, ui.H - ui.margin + 8))

        pygame.display.flip()

        # events
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
                break

            if ev.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                plus_dd.handle_wheel(ev.y, mx, my)
                minus_dd.handle_wheel(ev.y, mx, my)

            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                    break
                if ev.key == pygame.K_u:
                    gc.undo_last()
                if ev.key == pygame.K_SPACE and not gc.game_over:
                    paused = not paused
                    continue

            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                mx, my = ev.pos

                if paused:
                    continue


                # dropdown interactions
                changed = plus_dd.handle_click(mx, my)
                if changed is not None:
                    pass
                changed2 = minus_dd.handle_click(mx, my)
                if changed2 is not None:
                    pass

                # restart button
                if restart_btn.contains(mx, my):
                    gc = GameController(plus_dd.selected, minus_dd.selected)
                    continue

                # if dropdown open, don't treat click as board interaction
                if plus_dd.open or minus_dd.open:
                    continue

                # no interactions during animation
                if gc.active_anim is not None or gc.anim_queue:
                    continue

                # die clicks
                if ui.die1_rect.contains(mx, my):
                    gc.handle_click_die(0)
                    continue
                if ui.die2_rect.contains(mx, my):
                    gc.handle_click_die(1)
                    continue

                # board location clicks
                loc = ui.click_to_location(mx, my)
                if loc is not None:
                    gc.handle_click_location(loc)

    pygame.quit()


if __name__ == "__main__":
    main()
