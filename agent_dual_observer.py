#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Self-contained dual-checkpoint submit agent for tournament.py.

- Loads two value nets: A for env +1, B for env -1.
- Always evaluates in +1 POV:
    * For env +1: use board as-is with net A
    * For env -1: flip board -> evaluate with net B as +1 -> flip chosen move back

Expected checkpoint format (torch.save dict) containing:
  w1,b1,w3,b3,w4,b4,w2,b2  (same shapes as your faithful nets)
Optionally contains nx/H/H_EXPAND; we validate shapes.

Dependencies: numpy, torch, backgammon, flipped_agent
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import backgammon
import flipped_agent

# -------------------- checkpoint paths --------------------
# Point these at your trained weights:
CKPT_DIR = Path("checkpoints")  # or checkpoints_dual_faithful_observer
CKPT_A = CKPT_DIR / "dual_observer_A.pt"
CKPT_B = CKPT_DIR / "dual_observer_B.pt"

device = torch.device("cpu")

# -------------------- feature dims (must match training) --------------------
# nx = 24*2*4 + 4 + 2 + 2 = 200
NX = 200

# -------------------- value net container --------------------
class ValueNet:
    def __init__(self):
        self.w1 = None; self.b1 = None
        self.w3 = None; self.b3 = None
        self.w4 = None; self.b4 = None
        self.w2 = None; self.b2 = None

    def load(self, path: Path):
        st = torch.load(path, map_location="cpu")
        # accept both torch.Tensor and numpy arrays
        def _t(x): return x if isinstance(x, torch.Tensor) else torch.tensor(x)
        self.w1 = _t(st["w1"]).to(device).float()
        self.b1 = _t(st["b1"]).to(device).float()
        self.w3 = _t(st["w3"]).to(device).float()
        self.b3 = _t(st["b3"]).to(device).float()
        self.w4 = _t(st["w4"]).to(device).float()
        self.b4 = _t(st["b4"]).to(device).float()
        self.w2 = _t(st["w2"]).to(device).float()
        self.b2 = _t(st["b2"]).to(device).float()

        # minimal shape sanity checks
        if self.w1.shape[1] != NX:
            raise ValueError(f"{path}: w1 has input dim {self.w1.shape[1]} but NX={NX}")
        if self.b1.shape[1] != 1 or self.b2.shape[1] != 1:
            raise ValueError(f"{path}: bias tensors must be column vectors (H,1)/(1,1)")

    @torch.no_grad()
    def forward(self, x_cols: torch.Tensor) -> torch.Tensor:
        """
        x_cols: (NX, N) float tensor
        returns: (N,) values in [0,1]
        """
        h1 = F.relu(self.w1 @ x_cols + self.b1)
        h2 = F.relu(self.w3 @ h1 + self.b3)
        h3 = F.relu(self.w4 @ h2 + self.b4)
        y  = self.w2 @ h3 + self.b2
        v  = torch.sigmoid(y).squeeze(0)  # (N,)
        return v


# -------------------- encoding (same as your training agent) --------------------
def _phase_bits(dice: np.ndarray, nRoll: int):
    is_doubles = bool(int(dice[0]) == int(dice[1]))
    has_followup_same_dice = bool(is_doubles and (nRoll == 0))
    return is_doubles, has_followup_same_dice

def one_hot_encoding(board_pov_plus1: np.ndarray, is_doubles: bool, has_followup_same_dice: bool) -> np.ndarray:
    feats = np.zeros(NX, dtype=np.float32)
    write = 0
    for p in range(1, 25):
        v = int(board_pov_plus1[p])
        my_cnt  = v if v > 0 else 0
        opp_cnt = -v if v < 0 else 0

        feats[write + 0] = 1.0 if my_cnt  >= 1 else 0.0
        feats[write + 1] = 1.0 if my_cnt  >= 2 else 0.0
        feats[write + 2] = 1.0 if my_cnt  >= 3 else 0.0
        feats[write + 3] = 1.0 if my_cnt  >= 4 else 0.0

        feats[write + 4] = 1.0 if opp_cnt >= 1 else 0.0
        feats[write + 5] = 1.0 if opp_cnt >= 2 else 0.0
        feats[write + 6] = 1.0 if opp_cnt >= 3 else 0.0
        feats[write + 7] = 1.0 if opp_cnt >= 4 else 0.0
        write += 8

    feats[write + 0] = float(board_pov_plus1[25]) / 2.0
    feats[write + 1] = float(-board_pov_plus1[26]) / 2.0
    feats[write + 2] = float(board_pov_plus1[27]) / 15.0
    feats[write + 3] = float(-board_pov_plus1[28]) / 15.0
    write += 4

    # AFTER-state => opponent to move
    feats[write + 0] = 0.0
    feats[write + 1] = 1.0
    write += 2

    feats[write + 0] = 1.0 if is_doubles else 0.0
    feats[write + 1] = 1.0 if has_followup_same_dice else 0.0
    write += 2

    return feats


# -------------------- policy (greedy over after-states) --------------------
def _greedy_move_with_net(board_pov_plus1: np.ndarray, dice: np.ndarray, nRoll: int, net: ValueNet):
    """
    board_pov_plus1: board where the player to act is +1 in representation.
    Returns move in POV coordinates.
    """
    possible_moves, possible_boards = backgammon.legal_moves(board_pov_plus1, dice, player=+1)
    if not possible_moves:
        return []

    is_doubles, has_followup = _phase_bits(dice, nRoll)

    na = len(possible_boards)
    xa = np.zeros((na, NX), dtype=np.float32)
    for j in range(na):
        xa[j, :] = one_hot_encoding(possible_boards[j], is_doubles, has_followup)

    x = torch.from_numpy(xa.T).to(device)  # (NX, na)
    v = net.forward(x)                     # (na,)
    m = int(torch.argmax(v).item())
    return possible_moves[m]


# -------------------- lazy load singletons --------------------
_A = None
_B = None
_loaded = False

def _ensure_loaded():
    global _A, _B, _loaded
    if _loaded:
        return
    if not CKPT_A.exists():
        raise FileNotFoundError(f"Missing checkpoint A: {CKPT_A}")
    if not CKPT_B.exists():
        raise FileNotFoundError(f"Missing checkpoint B: {CKPT_B}")

    _A = ValueNet(); _A.load(CKPT_A)
    _B = ValueNet(); _B.load(CKPT_B)
    _loaded = True


# -------------------- tournament entrypoint --------------------
def action(board_copy, dice, player, i=0, train=False, **_):
    """
    Required by tournament.py.
    Returns a move sequence (k,2) or [].
    """
    _ensure_loaded()

    board = np.asarray(board_copy, dtype=np.int32)
    dice = np.asarray(dice, dtype=np.int32)

    if player == +1:
        # already in +1 POV for the acting side
        mv = _greedy_move_with_net(board, dice, nRoll=i, net=_A)
        return mv
    else:
        # flip so that the acting side becomes +1 in POV, use net B
        board_eff = flipped_agent.flip_board(board)
        mv_eff = _greedy_move_with_net(board_eff, dice, nRoll=i, net=_B)
        if mv_eff is None or (isinstance(mv_eff, (list, tuple)) and len(mv_eff) == 0) or (isinstance(mv_eff, np.ndarray) and mv_eff.size == 0):
            return []
        mv_eff = np.asarray(mv_eff, dtype=np.int32)
        return flipped_agent.flip_move(mv_eff)
