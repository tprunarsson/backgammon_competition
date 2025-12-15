#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Greedy-only Backgammon agent for tournaments.

- Loads critic weights from ./agent_ac_adv.pt (fallback: ./checkpoints/agent_ac_adv.pt)
- Uses critic (w1,b1,w2,b2) to score after-states; picks argmax.
- No learning, no traces, deterministic play.
- Compatible with your tournament script: exposes action(board, dice, player, i=0, train=False).

If the checkpoint also contains 'theta', it is ignored here.
"""

from pathlib import Path
import numpy as np
import torch

# ---- engine imports (prefer lower-case) ----
try:
    import backgammon as Backgammon
except Exception:
    import Backgammon  # fallback if your file is upper-case

import flipped_agent as flipped_agent  # flip helpers

# -------------------- Device --------------------
device = torch.device("cpu")

# -------------------- Features (faithful to your working script) --------------------
nx = 11 * 24 + 4 + 1
nh = nx // 2

def one_hot_encoding(board, nSecondRoll=False):
    oneHot = np.zeros(nx, dtype=np.float32)
    # zeros (same for both players)
    zero_idx = np.where(board[1:25] == 0)[0]
    if zero_idx.size > 0:
        oneHot[zero_idx] = 1.0
    # +1 piles: 1..4
    for i in range(4):
        idx = np.where(board[1:25] == (i + 1))[0]
        if idx.size > 0:
            oneHot[24 + i * 24 + idx] = 1.0
    # +1 piles: 5+ store count-4
    idx = np.where(board[1:25] >= 5)[0]
    if idx.size > 0:
        oneHot[24 + 4 * 24 + idx] = board[idx + 1] - 4
    # -1 piles: 1..4
    for i in range(4):
        idx = np.where(board[1:25] == -(i + 1))[0]
        if idx.size > 0:
            oneHot[6 * 24 + i * 24 + idx] = 1.0
    # -1 piles: 5+ store count-4
    idx = np.where(board[1:25] <= -5)[0]
    if idx.size > 0:
        oneHot[6 * 24 + 4 * 24 + idx] = -board[idx + 1] - 4
    # jail/home + second-roll flag
    oneHot[11 * 24 + 0] = board[25]  # jail +1
    oneHot[11 * 24 + 1] = board[26]  # jail -1
    oneHot[11 * 24 + 2] = board[27]  # borne off +1
    oneHot[11 * 24 + 3] = board[28]  # borne off -1
    oneHot[11 * 24 + 4] = float(bool(nSecondRoll))
    return oneHot

# -------------------- Parameters (loaded from checkpoint) --------------------
# critic weights
w1 = torch.zeros((nh, nx), device=device, dtype=torch.float)
b1 = torch.zeros((nh, 1),  device=device, dtype=torch.float)
w2 = torch.zeros((1, nh),  device=device, dtype=torch.float)
b2 = torch.zeros((1, 1),   device=device, dtype=torch.float)

def _load_checkpoint():
    # Try ./agent_ac_adv.pt, then ./checkpoints/agent_ac_adv.pt
    candidates = [Path("agent_ac_adv.pt"), Path("checkpoints") / "agent_ac_adv.pt"]
    ckpt_path = next((p for p in candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(
            "agent_ac_adv.pt not found. Place it in the project root or in ./checkpoints/."
        )
    state = torch.load(ckpt_path, map_location="cpu")
    # Accept Variables or raw tensors
    def _t(x): return x.data if hasattr(x, "data") else x
    if all(k in state for k in ("w1", "w2", "b1", "b2")):
        w1.copy_(_t(state["w1"]))
        w2.copy_(_t(state["w2"]))
        b1.copy_(_t(state["b1"]))
        b2.copy_(_t(state["b2"]))
    else:
        # common alt keys
        mapped = False
        for src, dst in (("critic_w1", w1), ("critic_w2", w2), ("critic_b1", b1), ("critic_b2", b2)):
            if src in state:
                dst.copy_(_t(state[src])); mapped = True
        if not mapped:
            raise KeyError("Checkpoint missing (w1,w2,b1,b2).")

_load_checkpoint()

# -------------------- Optional compatibility hooks --------------------
_eval_mode = True
def set_eval_mode(is_eval: bool):  # tournament ignores this; here for API parity
    global _eval_mode
    _eval_mode = bool(is_eval)

def episode_start(): pass
def end_episode(outcome, final_board, perspective): pass
def game_over_update(board, reward): pass

# -------------------- Greedy policy --------------------
@torch.no_grad()
def _greedy_move(board, dice, oplayer, nSecondRoll=False):
    flippedplayer = -1
    # Evaluate from +1 POV per original convention
    if flippedplayer == oplayer:
        board_eff = flipped_agent.flip_board(np.copy(board))
        player_eff = -oplayer
    else:
        board_eff = board
        player_eff = oplayer

    possible_moves, possible_boards = Backgammon.legal_moves(board_eff, dice, player_eff)
    if len(possible_moves) == 0:
        return []

    xa = np.stack([one_hot_encoding(pb, nSecondRoll) for pb in possible_boards], axis=1)  # (nx, na)
    x = torch.from_numpy(xa).to(device=device, dtype=torch.float)

    # critic forward
    h = (w1 @ x) + b1          # (nh, na)
    h_tanh = torch.tanh(h)     # (nh, na)
    y = (w2 @ h_tanh) + b2     # (1, na)
    va = torch.sigmoid(y).squeeze(0).cpu().numpy()  # (na,)
    best = int(np.argmax(va))

    action = possible_moves[best]
    # Map back to caller's orientation if we flipped
    if flippedplayer == oplayer:
        action = flipped_agent.flip_move(action)
    return action

def action(board_copy, dice, player, i, train=False, train_config=None):
    """
    Tournament entry point. Always returns a greedy full-turn move sequence
    for (board_copy, dice, player). The tournament calls with i=0.
    """
    # In your tournament, i is always 0; nSecondRoll flag is irrelevant there.
    return _greedy_move(np.copy(board_copy), dice, player, nSecondRoll=False)
