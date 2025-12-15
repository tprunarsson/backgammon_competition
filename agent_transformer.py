#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Submission-only Transformer Agent (single-checkpoint, CPU, greedy).

- Loads exactly one checkpoint: checkpoints/epoch_{EPOCH}.pt (or CKPT_PATH).
- Greedy action selection via the Transformer's value head over legal after-states.
- Matches the trainer's module names: input_proj, pos_embed, encoder, head_*.
"""

# ---------- Force CPU & set threads early ----------
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import multiprocessing
_CPU_COUNT = multiprocessing.cpu_count() if hasattr(multiprocessing, "cpu_count") else 8

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(min(8, _CPU_COUNT))
torch.set_num_interop_threads(1)

# ---- engine & flip helpers ----
try:
    import backgammon as Backgammon
except Exception:
    import Backgammon  # fallback if module name is capitalized

import flipped_agent  # expects flip_board(board_np) and flip_move(move_seq)

# -------------------- Choose EXACT checkpoint --------------------
EPOCH = 884000  # <-- CHANGE THIS to the epoch you want
CKPT_PATH = Path(f"checkpoints/transformer.pt")
# Or override directly:
# CKPT_PATH = Path("checkpoints/epoch_12345.pt")

# -------------------- Device --------------------
device = torch.device("cpu")
print(f"[agent_transformer_submit] Using device: {device}")
print(f"[agent_transformer_submit] Loading checkpoint: {CKPT_PATH}")

# -------------------- Features (same as training) --------------------
nx = 24 * 2 * 6 + 4 + 1  # 293 features

def one_hot_encoding(board, nSecondRoll: bool) -> np.ndarray:
    oneHot = np.zeros(24 * 2 * 6 + 4 + 1, dtype=np.float32)
    # player +1 bins
    for i in range(0, 5):
        idx = np.where(board[1:25] == i)[0] - 1
        if idx.size > 0:
            oneHot[i * 24 + idx] = 1
    idx = np.where(board[1:25] >= 5)[0] - 1
    if idx.size > 0:
        oneHot[5 * 24 + idx] = 1
    # player -1 bins (negative counts)
    for i in range(0, 5):
        idx = np.where(board[1:25] == -i)[0] - 1
        if idx.size > 0:
            oneHot[6 * 24 + i * 24 + idx] = 1
    idx = np.where(board[1:25] <= -5)[0] - 1
    if idx.size > 0:
        oneHot[6 * 24 + 5 * 24 + idx] = 1
    # bars/offs + second-roll flag
    oneHot[12 * 24 + 0] = board[25]
    oneHot[12 * 24 + 1] = board[26]
    oneHot[12 * 24 + 2] = board[27]
    oneHot[12 * 24 + 3] = board[28]
    oneHot[12 * 24 + 4] = 1.0 if nSecondRoll else 0.0
    return oneHot

# -------------------- Transformer (exactly matches trainer) --------------------
N_POINTS    = 24
POINT_FEATS = 12   # 0..5 bins for +1 and 0..5 bins for -1
META_FEATS  = 5    # bar/home + second-roll
N_TOKENS    = N_POINTS + 1  # 25

def _to_tokens(x_flat: torch.Tensor) -> torch.Tensor:
    """
    x_flat: [293, B] or [293]
    returns: [B, 25, 12]
    """
    if x_flat.dim() == 1:
        x_flat = x_flat[:, None]
    planes = x_flat[:12 * 24, :]        # [288, B]
    meta   = x_flat[12 * 24:, :]        # [5, B]
    pts = planes.view(12, 24, -1).permute(2, 1, 0).contiguous()  # [B,24,12]
    meta = meta.t().unsqueeze(1)        # [B,1,5]
    if META_FEATS < POINT_FEATS:
        pad = pts.new_zeros(meta.size(0), 1, POINT_FEATS - META_FEATS)
        meta = torch.cat([meta, pad], dim=-1)                    # [B,1,12]
    return torch.cat([pts, meta], dim=1)                         # [B,25,12]

class BGTransformer(nn.Module):
    """
    Compact encoder shared by policy/value; names match the trainer:
      - input_proj, pos_embed, encoder, head_policy, head_value, pool_gate
    """
    def __init__(self, d_model=128, nhead=4, nlayers=3, dim_ff=256, dropout=0.0):
        super().__init__()
        self.input_proj = nn.Linear(POINT_FEATS, d_model)
        self.pos_embed  = nn.Parameter(torch.randn(1, N_TOKENS, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=False
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayers)

        self.pool_gate = nn.Parameter(torch.zeros(d_model))

        self.head_policy = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, 1)
        )
        self.head_value  = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Linear(d_model, 1)
        )

    def forward(self, x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tok = _to_tokens(x_flat)                 # [B,25,12]
        h = self.input_proj(tok) + self.pos_embed  # [B,25,d]
        h = self.encoder(h)                      # [B,25,d]
        gate = torch.sigmoid(self.pool_gate)[None, None, :]
        pooled = (h * gate + h).mean(dim=1)     # [B,d]
        logits = self.head_policy(pooled)       # [B,1]
        value  = torch.sigmoid(self.head_value(pooled))  # [B,1]
        return logits, value

# -------------------- Single-checkpoint loader --------------------
_model: Optional[BGTransformer] = None
_loaded_once = False

def _load_model_once():
    global _model, _loaded_once
    if _loaded_once:
        return
    _loaded_once = True

    model = BGTransformer(d_model=128, nhead=4, nlayers=3, dim_ff=256, dropout=0.0).to(device)
    model.eval()

    if not CKPT_PATH.exists():
        print(f"[agent_transformer_submit] WARNING: checkpoint not found: {CKPT_PATH}")
        print("[agent_transformer_submit] Proceeding with random weights.")
        _model = model
        return

    try:
        state = torch.load(CKPT_PATH, map_location=device)
        # Trainer saves {"model_state": state_dict, "hyper": {...}}
        if isinstance(state, dict) and "model_state" in state:
            model.load_state_dict(state["model_state"], strict=True)
        else:
            # Also allow raw state_dict export
            model.load_state_dict(state, strict=True)
        print(f"[agent_transformer] Loaded checkpoint: {CKPT_PATH}")
    except Exception as e:
        print(f"[agent_transformer] WARNING: failed to load {CKPT_PATH}: {e}")
        print("[agent_transformer] Proceeding with random weights.")
    _model = model

# -------------------- Eval switch & harness hooks --------------------
_eval_mode = True
def set_eval_mode(is_eval: bool):
    global _eval_mode
    _eval_mode = bool(is_eval)
    if _model is not None:
        _model.eval()

def episode_start():
    pass

def end_episode(outcome, final_board, perspective):
    pass

def game_over_update(board, reward):
    pass

# -------------------- Greedy policy using value head --------------------
@torch.no_grad()
def _greedy_action(board_np: np.ndarray, dice, oplayer: int, nSecondRoll: bool):
    _load_model_once()
    assert _model is not None

    flippedplayer = -1
    if flippedplayer == oplayer:
        board_eff = flipped_agent.flip_board(np.copy(board_np))
        player_eff = -oplayer
    else:
        board_eff = board_np
        player_eff = oplayer

    possible_moves, possible_boards = Backgammon.legal_moves(board_eff, dice, player_eff)
    na = len(possible_boards)
    if na == 0:
        return []

    xa = np.zeros((na, nx), dtype=np.float32)
    for i in range(na):
        xa[i, :] = one_hot_encoding(possible_boards[i], nSecondRoll)

    x = torch.tensor(xa.T, dtype=torch.float, device=device)  # [293, na]
    _, va = _model(x)                                         # [na, 1]
    idx = torch.argmax(va.view(-1)).item()

    action = possible_moves[idx]
    if flippedplayer == oplayer:
        action = flipped_agent.flip_move(action)
    return action

# -------------------- Main API --------------------
def action(board_copy, dice, player, i, train=False, train_config=None):
    """
    Greedy move, no learning.
    - board_copy: numpy array (len 29)
    - dice: (d1, d2)
    - player: +1 or -1
    - i: move index within the roll (0 for first application)
    """
    nSecondRoll_flag = bool((dice[0] == dice[1]) and (i == 0))
    return _greedy_action(np.copy(board_copy), dice, player, nSecondRoll_flag)
