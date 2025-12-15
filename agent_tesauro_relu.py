#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tournament submit agent for the ORIGINAL single-network self-play TD(λ) critic.

- Loads ONE checkpoint (single net).
- Acts for both sides by always evaluating in +1 POV:
    * if player == +1: evaluate board as-is
    * if player == -1: flip board -> evaluate -> flip move back

Exports:
    action(board_copy, dice, player, i=0, train=False, **kwargs)

Dependencies: numpy, torch, backgammon, flipped_agent
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import backgammon
import flipped_agent

device = torch.device("cpu")

# ---- choose checkpoint (edit as needed) ----
CKPT_PATH = Path("checkpoints/tesauro_relu.pt")  # or "checkpoints/agent_td_lambda_relu_tesauro_cpu_phase2.pt"


# -------------------- feature dims (must match training) --------------------
NX = 200

def _phase_bits(dice: np.ndarray, nRoll: int):
    is_doubles = bool(int(dice[0]) == int(dice[1]))
    has_followup_same_dice = bool(is_doubles and (nRoll == 0))
    return is_doubles, has_followup_same_dice

def one_hot_encoding(board: np.ndarray, is_doubles: bool, has_followup_same_dice: bool) -> np.ndarray:
    feats = np.zeros(NX, dtype=np.float32)
    write = 0
    for p in range(1, 25):
        v = int(board[p])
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

    feats[write + 0] = float(board[25]) / 2.0
    feats[write + 1] = float(-board[26]) / 2.0
    feats[write + 2] = float(board[27]) / 15.0
    feats[write + 3] = float(-board[28]) / 15.0
    write += 4

    # AFTER-state => opponent to move
    feats[write + 0] = 0.0
    feats[write + 1] = 1.0
    write += 2

    feats[write + 0] = 1.0 if is_doubles else 0.0
    feats[write + 1] = 1.0 if has_followup_same_dice else 0.0
    write += 2
    return feats


# -------------------- value net (weights loaded from checkpoint) --------------------
class ValueNet:
    def __init__(self):
        self.w1 = None; self.b1 = None
        self.w3 = None; self.b3 = None
        self.w4 = None; self.b4 = None
        self.w2 = None; self.b2 = None

    def load(self, path: Path):
        st = torch.load(path, map_location="cpu")
        def _t(x): return x if isinstance(x, torch.Tensor) else torch.tensor(x)

        self.w1 = _t(st["w1"]).to(device).float()
        self.b1 = _t(st["b1"]).to(device).float()
        self.w3 = _t(st["w3"]).to(device).float()
        self.b3 = _t(st["b3"]).to(device).float()
        self.w4 = _t(st["w4"]).to(device).float()
        self.b4 = _t(st["b4"]).to(device).float()
        self.w2 = _t(st["w2"]).to(device).float()
        self.b2 = _t(st["b2"]).to(device).float()

        if self.w1.shape[1] != NX:
            raise ValueError(f"{path}: w1 input dim {self.w1.shape[1]} != NX={NX}")

    @torch.no_grad()
    def forward(self, x_cols: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.w1 @ x_cols + self.b1)
        h2 = F.relu(self.w3 @ h1 + self.b3)
        h3 = F.relu(self.w4 @ h2 + self.b4)
        y  = self.w2 @ h3 + self.b2
        return torch.sigmoid(y).squeeze(0)  # (N,)


_NET = None
_LOADED = False

def _ensure_loaded():
    global _NET, _LOADED
    if _LOADED:
        return
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CKPT_PATH}")
    _NET = ValueNet()
    _NET.load(CKPT_PATH)
    _LOADED = True


def _greedy_move(board_pov_plus1: np.ndarray, dice: np.ndarray, nRoll: int):
    possible_moves, possible_boards = backgammon.legal_moves(board_pov_plus1, dice, player=+1)
    if not possible_moves:
        return []

    is_doubles, has_followup = _phase_bits(dice, nRoll)

    na = len(possible_boards)
    xa = np.zeros((na, NX), dtype=np.float32)
    for j in range(na):
        xa[j, :] = one_hot_encoding(possible_boards[j], is_doubles, has_followup)

    x = torch.from_numpy(xa.T).to(device)   # (NX, na)
    v = _NET.forward(x)                      # (na,)
    m = int(torch.argmax(v).item())
    return possible_moves[m]


# -------------------- tournament API --------------------
def action(board_copy, dice, player, i=0, train=False, **_):
    _ensure_loaded()

    board = np.asarray(board_copy, dtype=np.int32)
    dice = np.asarray(dice, dtype=np.int32)

    if player == +1:
        return _greedy_move(board, dice, nRoll=i)
    else:
        board_eff = flipped_agent.flip_board(board)
        mv_eff = _greedy_move(board_eff, dice, nRoll=i)
        if mv_eff is None or (isinstance(mv_eff, (list, tuple)) and len(mv_eff) == 0) or (isinstance(mv_eff, np.ndarray) and mv_eff.size == 0):
            return []
        return flipped_agent.flip_move(np.asarray(mv_eff, dtype=np.int32))
