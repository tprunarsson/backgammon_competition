#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eval-only micro-move Actor–Critic agent for tournaments.

- No training; pure greedy policy over micro-moves.
- Uses the same feature encoding and micro-move logic as the training agent.
- Loads weights from /checkpoints/agent_ac_adv_micro.pt.
- Public API compatible with the tournament harness:
    - action(board_copy, dice, player, i, train=False, train_config=None)
    - episode_start(), end_episode(...), game_over_update(...)
    - set_eval_mode(is_eval)
"""

from pathlib import Path
import numpy as np
import torch

# ---- engine imports ----
try:
    import backgammon as Backgammon
except Exception:
    import Backgammon

import flipped_agent as flipped_agent  # your existing flip helpers

# -------------------- Device --------------------
device = torch.device("cpu")

# -------------------- Features --------------------
na = 26 * 6
nx = 11 * 24 + 4 + 1  # matches your working script
nh = int(nx / 2)


def one_hot_encoding(board, nSecondRoll):
    oneHot = np.zeros(nx, dtype=np.float32)
    # mark where zeros are
    zero_idx = np.where(board[1:25] == 0)[0]
    if zero_idx.size > 0:
        oneHot[zero_idx] = 1.0
    # +1 piles
    for i in range(0, 4):
        idx = np.where(board[1:25] == (i + 1))[0]
        if idx.size > 0:
            oneHot[24 + i * 24 + idx] = 1.0
    # +1 5+ piles (store count-4)
    idx = np.where(board[1:25] >= 5)[0]
    if idx.size > 0:
        oneHot[24 + 4 * 24 + idx] = board[idx + 1] - 4
    # -1 piles
    for i in range(0, 4):
        idx = np.where(board[1:25] == -(i + 1))[0]
        if idx.size > 0:
            oneHot[6 * 24 + i * 24 + idx] = 1.0
    # -1 5+ piles (store count-4)
    idx = np.where(board[1:25] <= -5)[0]
    if idx.size > 0:
        oneHot[6 * 24 + 4 * 24 + idx] = -board[idx + 1] - 4
    # jail/home + second-roll
    oneHot[11 * 24 + 0] = board[25]
    oneHot[11 * 24 + 1] = board[26]
    oneHot[11 * 24 + 2] = board[27]
    oneHot[11 * 24 + 3] = board[28]
    oneHot[11 * 24 + 4] = float(nSecondRoll)
    return oneHot


def _is_second_roll_flag(remaining_dice):
    n = len(remaining_dice)
    if n >= 3:      # doubles: 4 -> first, else second+
        return float(n < 4)
    if n == 2:      # non-doubles first-roll
        return 0.0
    if n == 1:      # non-doubles second-roll
        return 1.0
    return 0.0      # fallback (no dice info): treat as first-roll


def encode_state(board_eff, remaining_dice):
    nSecondRoll = _is_second_roll_flag(remaining_dice)
    return one_hot_encoding(board_eff, nSecondRoll)


# -------------------- Parameters (inference-only) --------------------
# Same shapes as training code, but no gradients.
w1 = torch.empty((nh, nx), device=device, dtype=torch.float32)
b1 = torch.empty((nh, 1),  device=device, dtype=torch.float32)
w2 = torch.empty((1, nh),  device=device, dtype=torch.float32)  # critic head (can be unused)
b2 = torch.empty((1, 1),   device=device, dtype=torch.float32)
theta = torch.empty((na, nh), device=device, dtype=torch.float32)

_WEIGHTS_PATH = Path("checkpoints/agent_ac_adv_micro.pt")

def _load_weights():
    s = torch.load(str(_WEIGHTS_PATH), map_location="cpu")

    def _get(k):
        v = s[k]
        return v.data if hasattr(v, "data") else torch.as_tensor(v)

    with torch.no_grad():
        w1.copy_(_get("w1").to(torch.float32))
        w2.copy_(_get("w2").to(torch.float32))
        b1.copy_(_get("b1").to(torch.float32))
        b2.copy_(_get("b2").to(torch.float32))
        theta.copy_(_get("theta").to(torch.float32))

# Load immediately at import (like the example eval agent)
_load_weights()

# ------------------------ Micro-move helpers --------------------
def get_legal_micro_actions(board_eff, remaining_dice, player_eff=+1):
    actions = []  # list of (src, die)

    if not remaining_dice:
        return actions

    # Distinct dice values in remaining_dice
    unique_dice = sorted(set(remaining_dice), reverse=True)

    if len(unique_dice) == 2:
        hi, lo = unique_dice
        hi_moves = Backgammon.legal_move(board_eff, hi, player_eff)
        if len(hi_moves) > 0:
            dice_to_try = [hi]
        else:
            lo_moves = Backgammon.legal_move(board_eff, lo, player_eff)
            dice_to_try = [lo] if len(lo_moves) > 0 else []
    else:
        # doubles or only one die value left
        d = unique_dice[0]
        moves = Backgammon.legal_move(board_eff, d, player_eff)
        dice_to_try = [d] if len(moves) > 0 else []

    for die in dice_to_try:
        for mv in Backgammon.legal_move(board_eff, die, player_eff):
            src = int(mv[0])
            actions.append((src, die))

    return actions


def get_remaining_dice(dice, micro_step):
    d1, d2 = int(dice[0]), int(dice[1])
    if d1 == d2:
        return [d1] * max(0, 4 - micro_step)
    else:
        if micro_step == 0:
            return [d1, d2]
        else:
            return [d2]


def _map_src_die_to_dst(board_eff, die, player_eff, src):
    if int(src) == 0:
        return 0
    for mv in Backgammon.legal_move(board_eff, int(die), int(player_eff)):
        if int(mv[0]) == int(src):
            return int(mv[1])
    return int(src - die)


# -------------------- Episode hooks (no-ops) --------------------
_eval_mode = True  # kept for compatibility

def set_eval_mode(is_eval: bool):
    global _eval_mode
    _eval_mode = bool(is_eval)

def episode_start():
    pass

def end_episode(outcome, final_board, perspective):
    pass

def game_over_update(board, reward):
    pass


# -------------------- Critic hidden forward --------------------
@torch.no_grad()
def _hidden_forward(board_eff, remaining_dice):
    x_np = encode_state(board_eff, remaining_dice)
    x = torch.tensor(x_np, dtype=torch.float32, device=device).view(nx, 1)
    h = torch.mm(w1, x) + b1
    h_tanh = torch.tanh(h)
    return h_tanh  # (nh, 1)


# -------------------- Main action (greedy, no learning) --------------------
@torch.no_grad()
def action(board_copy, dice, player, i, train=False, train_config=None):
    """
    Greedy micro-move policy using the trained actor.
    Returns a move sequence with shape (k,2) where k in {0,1,2}.
    """
    sim_board_env = np.copy(board_copy)
    flipped_flag = (player == -1)

    micro_moves_env = []

    # Up to 2 micro-moves per call (as in the original code)
    for k in range(2):
        global_step = 2 * i + k
        remaining_dice = get_remaining_dice(dice, global_step)
        if len(remaining_dice) == 0:
            break  # no dice left to use in this call

        # ----- board in +1 POV -----
        if flipped_flag:
            board_eff = flipped_agent.flip_board(np.copy(sim_board_env))
        else:
            board_eff = np.copy(sim_board_env)

        h_tanh = _hidden_forward(board_eff, remaining_dice)

        # ----- Actor: 156 logits + legality mask for current die -----
        logits = torch.mm(theta, h_tanh).view(-1)  # (156,)

        mask = torch.zeros(na, dtype=torch.float32, device=device)
        legal_actions = get_legal_micro_actions(board_eff, remaining_dice, player_eff=+1)

        if not legal_actions:
            # No legal single-die moves for ANY remaining die -> only reserved no-op.
            d_noop = remaining_dice[0] if len(remaining_dice) > 0 else 1
            idx_noop = 6 * 0 + (int(d_noop) - 1)
            mask[idx_noop] = 1.0
        else:
            for (src, die_used) in legal_actions:
                idx = 6 * src + (int(die_used) - 1)
                mask[idx] = 1.0

        neg_inf = torch.tensor(float("-inf"), device=device)
        logits_masked = torch.where(mask > 0, logits, neg_inf)
        pi = torch.softmax(logits_masked, dim=0)

        # ----- Greedy selection -----
        idx = int(torch.argmax(pi))

        src = idx // 6
        die = (idx % 6) + 1

        # Map (src, die) -> single env move
        if src == 0:
            env_move_single = np.array([-1, -1], dtype=np.int32)  # no-op
        else:
            dst = _map_src_die_to_dst(board_eff, die, +1, src)
            move_eff = np.array([[src, dst]], dtype=np.int32)  # (1,2) in +1 POV
            env_move_single = flipped_agent.flip_move(move_eff) if flipped_flag else move_eff
            env_move_single = env_move_single.reshape(-1, 2)[0]  # to (2,) row

        # Store actual moves (ignore no-ops in returned sequence)
        if src != 0:
            micro_moves_env.append(env_move_single)

        # Roll forward the simulated board
        next_board_env = Backgammon.update_board(sim_board_env, env_move_single, player)
        sim_board_env = next_board_env

        if Backgammon.game_over(next_board_env):
            break  # no further micro-steps after terminal

    # ----- Build move sequence for engine -----
    if len(micro_moves_env) == 0:
        return []  # empty move

    if len(micro_moves_env) == 1:
        return np.array([micro_moves_env[0]], dtype=np.int32)

    return np.array(micro_moves_env[:2], dtype=np.int32)
