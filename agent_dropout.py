#!/usr/bin/env python3
import numpy as np
import torch

try:
    import backgammon as Backgammon
except Exception:
    import Backgammon


# ---- config ----
WEIGHTS_PATH = "checkpoints/agent_dropout.pt"
NX = 207
H = NX // 2
H256 = 256


# ---- flip helpers ----
_FLIP_IDX = np.array(
    [
        0,
        24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13,
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        26, 25, 28, 27,
    ],
    dtype=np.int32,
)


def _flip_board(b: np.ndarray) -> np.ndarray:
    return -b[_FLIP_IDX]


def _flip_move(m):
    if m is None:
        return m

    # Preserve original behavior: if list/tuple and empty, return as-is.
    if isinstance(m, (list, tuple)) and len(m) == 0:
        return m

    m = np.asarray(m, dtype=np.int32)
    if m.size == 0:
        return m

    out = m.copy()
    out[:, 0] = _FLIP_IDX[out[:, 0]]
    out[:, 1] = _FLIP_IDX[out[:, 1]]
    return out


# ---- features (207) ----
def _cap4(v: np.ndarray) -> np.ndarray:
    v = np.maximum(v, 0)
    u1 = (v >= 1).astype(np.float32)
    u2 = (v >= 2).astype(np.float32)
    u3 = (v >= 3).astype(np.float32)
    u4 = np.clip((v - 3) / 2.0, 0.0, 1.0).astype(np.float32)
    return np.stack([u1, u2, u3, u4], axis=1).reshape(-1)


def _encode_state_td(b_plus1: np.ndarray) -> np.ndarray:
    pts = b_plus1[1:25].astype(np.int32)
    pos, neg = np.clip(pts, 0, None), np.clip(-pts, 0, None)

    feat = [
        _cap4(pos),  # 96
        _cap4(neg),  # 96
        np.array(
            [
                max(0.0, float(b_plus1[25])) / 15.0,   # bar us
                max(0.0, float(-b_plus1[26])) / 15.0,  # bar them
                max(0.0, float(b_plus1[27])) / 15.0,   # off us
                max(0.0, float(-b_plus1[28])) / 15.0,  # off them
            ],
            dtype=np.float32,
        ),  # 4
        np.array([1.0], dtype=np.float32),  # side-to-move flag
    ]

    idx = np.arange(1, 25, dtype=np.int32)
    pip_us = int((pos * idx).sum() + max(0, int(b_plus1[25])) * 25)
    pip_th = int((neg * (25 - idx)).sum() + max(0, -int(b_plus1[26])) * 25)

    def _longest(mask: np.ndarray) -> int:
        best = 0
        cur = 0
        for v in mask:
            cur = cur + 1 if v else 0
            if cur > best:
                best = cur
        return best

    extras = np.array(
        [
            pip_us / 400.0,
            pip_th / 400.0,
            (pip_us - pip_th) / 400.0,
            (pos == 1).sum() / 15.0,
            (neg == 1).sum() / 15.0,
            (pos[:6] >= 2).sum() / 6.0,
            (neg[18:] >= 2).sum() / 6.0,
            _longest(pos >= 2) / 6.0,
            _longest(neg >= 2) / 6.0,
            1.0 if (neg[6:].any() and pos[:18].any()) else 0.0,
        ],
        dtype=np.float32,
    )  # 10

    x = np.concatenate(feat + [extras]).astype(np.float32)

    # safety
    if x.shape[0] != NX:
        x = x[:NX] if x.shape[0] > NX else np.pad(x, (0, NX - x.shape[0]))
    return x


# ---- critic (raw tensors) ----
w1 = torch.empty(H, NX)
b1 = torch.zeros(H, 1)
w3 = torch.empty(H256, H)
b3 = torch.zeros(H256, 1)
w4 = torch.empty(H, H256)
b4 = torch.zeros(H, 1)
w2 = torch.empty(1, H)
b2 = torch.zeros(1, 1)


def _load_weights(path: str) -> None:
    s = torch.load(path, map_location="cpu")

    def _t(k: str) -> torch.Tensor:
        v = s[k]
        return v.data if hasattr(v, "data") else torch.as_tensor(v)

    for k, d in (
        ("w1", w1),
        ("b1", b1),
        ("w3", w3),
        ("b3", b3),
        ("w4", w4),
        ("b4", b4),
        ("w2", w2),
        ("b2", b2),
    ):
        d.copy_(_t(k).to(torch.float32))


_load_weights(WEIGHTS_PATH)


@torch.no_grad()
def _critic_forward(x: torch.Tensor) -> torch.Tensor:
    # x: (NX, N) -> (1, N)
    h1 = torch.mm(w1, x) + b1
    h1 = torch.relu(h1)

    h2 = torch.mm(w3, h1) + b3
    h2 = torch.relu(h2)

    h3 = torch.mm(w4, h2) + b4
    h3 = torch.relu(h3)

    y = torch.mm(w2, h3) + b2
    return torch.sigmoid(y)


# ---- public API ----
@torch.no_grad()
def action(board_copy: np.ndarray, dice, player: int, i: int = 0, **_):
    board_pov = _flip_board(board_copy) if player == -1 else board_copy
    moves, boards = Backgammon.legal_moves(board_pov, dice, player=+1)
    if not moves:
        return []

    xa = np.stack([_encode_state_td(b) for b in boards], axis=0)  # (na, NX)
    vals = _critic_forward(torch.from_numpy(xa.T)).squeeze(0)     # (na,)

    m = int(torch.argmax(vals).item())
    best = moves[m]
    return _flip_move(best) if player == -1 else best
