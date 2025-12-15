#!/usr/bin/env python3
"""
CPU-only, inference-only PPO Conv agent for tournament.py.

Bare necessities:
- Loads weights from checkpoints/pop_best.pt
- Exposes only `action(...)`
- No training config / no training-related options
- Keeps the main speedups: batched value eval + precomputed dice tables
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import backgammon

# ----------------------------
# Configuration / constants
# ----------------------------
_DEFAULT_CHECKPOINT = "checkpoints/ppo_best.pt"

# Force CPU always
_DEVICE = torch.device("cpu")

# Flip mapping for POV transforms
_FLIP_IDX = np.array(
    [0, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13,
     12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 26, 25, 28, 27],
    dtype=np.int32,
)

# All unordered dice outcomes + weights
_DICE_ROLLS: List[Tuple[int, int]] = [
    (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6),
    (1, 2), (1, 3), (1, 4), (1, 5), (1, 6),
    (2, 3), (2, 4), (2, 5), (2, 6),
    (3, 4), (3, 5), (3, 6),
    (4, 5), (4, 6),
    (5, 6),
]
_DICE_WEIGHTS = (np.array([1 if a == b else 2 for (a, b) in _DICE_ROLLS], dtype=np.float32) / 36.0)


def _flip_board(board: np.ndarray) -> np.ndarray:
    out = np.empty(29, dtype=board.dtype)
    out[:] = -board[_FLIP_IDX]
    return out


def _flip_move(move: Sequence[Sequence[int]]) -> List[List[int]]:
    if not move.any():
        return []
    flipped: List[List[int]] = []
    for src, dst in move:
        flipped.append([int(_FLIP_IDX[int(src)]), int(_FLIP_IDX[int(dst)])])
    return flipped


def encode_board_cnn_torch(board29: torch.Tensor, n_second_roll: torch.Tensor | float | int):
    """Encode raw 29-dim boards into convolutional channels + globals."""
    if board29.dim() == 1:
        board29 = board29.unsqueeze(0)
    board29 = board29.to(dtype=torch.float32)
    batch = board29.size(0)

    points = board29[:, 1:25]
    ours = torch.clamp(points, min=0)
    opp = torch.clamp(-points, min=0)

    pos_bins = [
        (ours == 1).float(),
        (ours == 2).float(),
        ((ours >= 3) & (ours <= 5)).float(),
        (ours >= 6).float(),
    ]
    neg_bins = [
        (opp == 1).float(),
        (opp == 2).float(),
        ((opp >= 3) & (opp <= 5)).float(),
        (opp >= 6).float(),
    ]

    idx = torch.linspace(0.0, 1.0, 24, device=board29.device, dtype=torch.float32)
    idx = idx.view(1, 24).expand(batch, -1)
    home = torch.zeros_like(idx)
    home[:, :6] = 1.0

    X_points = torch.stack(pos_bins + neg_bins + [idx, home], dim=1)

    bar_p = board29[:, 25]
    bar_o = board29[:, 26]
    off_p = board29[:, 27] / 15.0
    off_o = board29[:, 28].abs() / 15.0

    if not torch.is_tensor(n_second_roll):
        n_second_roll = torch.tensor(n_second_roll, device=board29.device, dtype=torch.float32)
    else:
        n_second_roll = n_second_roll.to(device=board29.device, dtype=torch.float32)
    if n_second_roll.dim() == 0:
        n_second_roll = n_second_roll.expand(batch)
    n_second_roll = n_second_roll.reshape(batch)

    X_global = torch.stack([bar_p, bar_o, off_p, off_o, n_second_roll], dim=-1)
    return X_points, X_global


# ----------------------------
# Model definition
# ----------------------------
@dataclass
class ConvConfig:
    raw_board_dim: int = 29
    second_roll_index: int = 29
    state_dim: int = 30  # raw board + second-roll flag

    conv_in_channels: int = 10
    conv_channels: int = 96
    conv_layers: int = 4
    conv_kernel_size: int = 3
    conv_pool: str = "mean"

    model_dim: int = 640
    n_blocks: int = 8
    ff_mult: float = 2.0
    resid_dropout: float = 0.1
    delta_hidden_mult: float = 1.5
    value_hidden_mult: float = 0.5


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, ff_mult: float = 2.0, dropout: float = 0.0):
        super().__init__()
        hidden = max(dim, int(dim * ff_mult))
        self.ln = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.ln(x))


class PPOConvActorCritic(nn.Module):
    def __init__(self, cfg: ConvConfig):
        super().__init__()
        self.cfg = cfg
        self.board_dim = cfg.raw_board_dim
        self.flag_index = cfg.second_roll_index

        channels = cfg.conv_channels
        conv_layers = []
        in_ch = cfg.conv_in_channels
        for _ in range(cfg.conv_layers):
            conv_layers.append(
                nn.Conv1d(in_ch, channels, kernel_size=cfg.conv_kernel_size, padding=cfg.conv_kernel_size // 2)
            )
            conv_layers.append(nn.GELU())
            in_ch = channels
        self.conv_tower = nn.Sequential(*conv_layers)

        self.global_proj = nn.Linear(5, channels)
        self.trunk_proj = nn.Linear(2 * channels, cfg.model_dim)
        self.blocks = nn.ModuleList([
            ResMLPBlock(cfg.model_dim, ff_mult=cfg.ff_mult, dropout=cfg.resid_dropout)
            for _ in range(cfg.n_blocks)
        ])

        delta_hidden = max(cfg.model_dim, int(cfg.model_dim * cfg.delta_hidden_mult))
        self.policy_proj = nn.Linear(cfg.model_dim, delta_hidden)
        self.cand_proj = nn.Linear(cfg.model_dim, delta_hidden)

        value_hidden = max(cfg.model_dim // 2, int(cfg.model_dim * cfg.value_hidden_mult))
        self.value_head = nn.Sequential(
            nn.LayerNorm(cfg.model_dim),
            nn.Linear(cfg.model_dim, value_hidden),
            nn.GELU(),
            nn.Linear(value_hidden, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                gain = np.sqrt(2)
                if module.out_features == 1:
                    gain = 1.0
                nn.init.orthogonal_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _encode(self, boards: torch.Tensor, sec_flags: torch.Tensor) -> torch.Tensor:
        X_points, X_global = encode_board_cnn_torch(boards, sec_flags)
        feats = self.conv_tower(X_points)
        pooled = feats.max(dim=-1).values if self.cfg.conv_pool == "max" else feats.mean(dim=-1)
        globals_enc = F.gelu(self.global_proj(X_global))
        trunk = torch.cat([pooled, globals_enc], dim=-1)
        h = self.trunk_proj(trunk)
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, states: torch.Tensor, deltas: torch.Tensor, mask: torch.Tensor):
        board = states[..., :self.board_dim]
        sec_flag = states[..., self.flag_index]

        cand_states = states.unsqueeze(1) + deltas
        cand_boards = cand_states[..., :self.board_dim]
        cand_flags = cand_states[..., self.flag_index]

        batch, actions, _ = cand_boards.shape
        state_feat = self._encode(board, sec_flag)
        cand_feat = self._encode(
            cand_boards.reshape(batch * actions, self.board_dim),
            cand_flags.reshape(batch * actions),
        ).view(batch, actions, -1)

        query = self.policy_proj(state_feat).unsqueeze(1)
        keys = self.cand_proj(cand_feat)
        logits = torch.sum(query * keys, dim=-1)
        logits = logits.masked_fill(mask == 0, -1e9)

        values = self.value_head(state_feat).squeeze(-1)
        return logits, values

    def value(self, states: torch.Tensor) -> torch.Tensor:
        board = states[..., :self.board_dim]
        sec_flag = states[..., self.flag_index]
        feats = self._encode(board, sec_flag)
        return self.value_head(feats).squeeze(-1)


# ----------------------------
# Inference-only agent
# ----------------------------
class _Agent:
    def __init__(self, checkpoint_path: str | Path):
        self.cfg = ConvConfig()
        self.net = PPOConvActorCritic(self.cfg).to(_DEVICE)
        self.net.eval()
        self._load(checkpoint_path)

    def _load(self, checkpoint_path: str | Path) -> None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location=_DEVICE)
        state_dict = checkpoint.get("acnet", checkpoint)

        # handle torch.compile wrapper key prefix
        prefix = "_orig_mod."
        if isinstance(state_dict, dict) and any(k.startswith(prefix) for k in state_dict):
            state_dict = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in state_dict.items()}

        self.net.load_state_dict(state_dict)

    @staticmethod
    def _encode_state_np(board29_np: np.ndarray, moves_left: int) -> np.ndarray:
        feat = np.zeros(30, dtype=np.float32)
        feat[:29] = board29_np.astype(np.float32, copy=False)
        feat[29] = 1.0 if moves_left > 1 else 0.0
        return feat

    @staticmethod
    def _encode_batch_np(boards29_np: np.ndarray, moves_left: int) -> torch.Tensor:
        boards29_np = np.asarray(boards29_np, dtype=np.float32)
        n = boards29_np.shape[0]
        feat = np.zeros((n, 30), dtype=np.float32)
        feat[:, :29] = boards29_np
        feat[:, 29] = 1.0 if moves_left > 1 else 0.0
        return torch.as_tensor(feat, dtype=torch.float32, device=_DEVICE)

    @torch.inference_mode()
    def _lookahead1_values(self, possible_boards: Sequence[np.ndarray]) -> torch.Tensor:
        """
        1-ply lookahead:
        value(move) = E_dice[  - max_a' V(opp_after_best_reply)  ]  (or V(ours) if opp has no moves)
        """
        if not possible_boards:
            return torch.empty(0, device=_DEVICE)

        # Batch-eval OUR board values once
        my_boards_np = np.asarray(possible_boards, dtype=np.float32)  # (M, 29)
        my_vals = self.net.value(self._encode_batch_np(my_boards_np, moves_left=0)).cpu().numpy().astype(np.float32)

        all_opp_states: List[np.ndarray] = []
        move_roll_map: List[Tuple[int, int, int, int]] = []

        for move_idx, board_after in enumerate(my_boards_np):
            board_opp_pov = _flip_board(board_after)
            for dice_idx, dice in enumerate(_DICE_ROLLS):
                _, opp_boards = backgammon.legal_moves(board_opp_pov, dice, player=1)
                start = len(all_opp_states)
                if opp_boards:
                    all_opp_states.extend(np.asarray(b, dtype=np.float32) for b in opp_boards)
                end = len(all_opp_states)
                move_roll_map.append((move_idx, dice_idx, start, end))

        if not all_opp_states:
            return torch.as_tensor(my_vals, dtype=torch.float32, device=_DEVICE)

        opp_boards_np = np.asarray(all_opp_states, dtype=np.float32)
        opp_vals = self.net.value(self._encode_batch_np(opp_boards_np, moves_left=0))  # tensor on CPU

        out = np.zeros(len(possible_boards), dtype=np.float32)
        for move_idx, dice_idx, start, end in move_roll_map:
            w = float(_DICE_WEIGHTS[dice_idx])
            if start == end:
                v = float(my_vals[move_idx])
            else:
                best_reply = float(opp_vals[start:end].max().item())
                v = -best_reply
            out[move_idx] += v * w

        return torch.as_tensor(out, dtype=torch.float32, device=_DEVICE)

    @torch.inference_mode()
    def choose_move(
        self,
        board: np.ndarray,
        dice: Tuple[int, int],
        player: int,
        roll_index: int,
        use_lookahead: bool = False,
    ) -> List[List[int]]:
        board_arr = np.asarray(board, dtype=np.float32)
        board_pov = _flip_board(board_arr) if player == -1 else board_arr

        possible_moves, possible_boards = backgammon.legal_moves(board_pov, dice, player=1)
        n_actions = len(possible_moves)

        if n_actions == 0:
            return []
        if n_actions == 1:
            chosen = possible_moves[0]
            return _flip_move(chosen) if player == -1 else chosen

        # how many moves left in this turn (same logic as your original)
        moves_left = 1 + int(dice[0] == dice[1]) - int(roll_index)

        if use_lookahead:
            logits = self._lookahead1_values(possible_boards)
        else:
            # vanilla policy scoring (no training knobs)
            S = self._encode_state_np(board_pov, moves_left)
            cand_boards_np = np.asarray(possible_boards, dtype=np.float32)
            cand_states = np.zeros((n_actions, 30), dtype=np.float32)
            cand_states[:, :29] = cand_boards_np
            cand_states[:, 29] = 1.0 if (moves_left - 1) > 1 else 0.0

            deltas = cand_states - S[None, :]
            mask = np.ones(n_actions, dtype=np.float32)

            S_t = torch.as_tensor(S[None, :], dtype=torch.float32, device=_DEVICE)
            deltas_t = torch.as_tensor(deltas[None, :, :], dtype=torch.float32, device=_DEVICE)
            mask_t = torch.as_tensor(mask[None, :], dtype=torch.float32, device=_DEVICE)

            logits, _ = self.net(S_t, deltas_t, mask_t)
            logits = logits.squeeze(0)

        idx = int(torch.argmax(logits).item())
        chosen = possible_moves[idx]
        return _flip_move(chosen) if player == -1 else chosen


# ----------------------------
# Single exposed entrypoint
# ----------------------------
_AGENT: _Agent | None = None
_AGENT_CKPT: str | None = None

def action(
    board,
    dice,
    player,
    roll_index: int | None = None,
    i: int | None = None,
    use_lookahead: bool = False,
    checkpoint_path: str | None = None,
    train: bool | None = None,     # accept and ignore
    **kwargs,                      # accept anything else and ignore
):
    global _AGENT, _AGENT_CKPT

    ckpt = str(checkpoint_path or _DEFAULT_CHECKPOINT)
    if _AGENT is None or _AGENT_CKPT != ckpt:
        _AGENT = _Agent(ckpt)
        _AGENT_CKPT = ckpt

    if roll_index is not None and i is not None and roll_index != i:
        resolved_roll_index = roll_index
    elif roll_index is not None:
        resolved_roll_index = roll_index
    elif i is not None:
        resolved_roll_index = i
    else:
        resolved_roll_index = 0

    return _AGENT.choose_move(
        board=board,
        dice=tuple(dice),
        player=int(player),
        roll_index=int(resolved_roll_index),
        use_lookahead=False,
    )

__all__ = ["action"]
