#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD(λ) afterstate-critic fyrir Backgammon – 2-laga Tanh net + Dropout + Hybrid features

Helstu eiginleikar:
- Afterstate-uppfærsla: uppfærum V(s_after) -> V(sp_after) fyrir SAMAN leikmann.
- Aðskilin eligibility traces fyrir hvorn leikmann (+1 og -1).
- Terminal uppfærsla í lok leiks með réttu markgildi (reward_plus1).
- 2 tanh hidden-lög + dropout fyrir sterkari value-approximation og regularization.
- Hybrid feature-encoder sem blandar point-level og global tactical upplýsingum.
- ε-greedy exploration, smooth decay.
"""

from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

# ---- engine & flip helpers ----
try:
    import backgammon as Backgammon
except Exception:
    import Backgammon  # type: ignore

import flipped_agent  # flip_board(board_np) & flip_move(move_seq)

# -------------------- Tæki --------------------

device = torch.device("cpu")
print(f"[agent_td_lambda_2layer] Using device: {device}")

# -------------------- Hybrid feature encoder --------------------

N_POINTS = 24
POINT_FEATS = 8    # fjöldi feature-a per punkt (sjá encode_hybrid)
GLOBAL_FEATS = 13  # bars/off, pip, contact, home-styrkur, teningar
NX_HYBRID = N_POINTS * POINT_FEATS + GLOBAL_FEATS  # 24*8 + 13 = 205
nx = NX_HYBRID     # input-dim í netið


def _pip_count(board: np.ndarray, player: int) -> int:
    """
    Gróf pip-tala fyrir player (+1 eða -1) á "Tesauro-like" board:
    - Fyrir +1: borðið er þegar snúið þannig að +1 ber af frá hátt index niður í 0.
    - Þetta er approx, ekki nákvæm fair dice pip.
    """
    total = 0
    for i in range(1, 25):
        v = board[i]
        if player == +1 and v > 0:
            total += int(v) * (25 - i)  # fjarlægð að borna af
        if player == -1 and v < 0:
            total += int(-v) * i       # speglað
    return total


def encode_hybrid(board: np.ndarray, dice: np.ndarray, nSecondRoll: bool) -> np.ndarray:
    """
    Hybrid encoder fyrir stöðu. Gert ráð fyrir að board sé í +1-perspective
    (þ.e. ef player = -1 var áður, þá er board búið að vera flippað).

    Skilar 1D feature-vektor með:
        - 24 punktar * 8 features = 192
        - 13 global features
    """

    feats = np.zeros(NX_HYBRID, dtype=np.float32)

    # -------- 1) Per-point features (24 * 8) --------
    # Per point i (0..23) kóðum við:
    # 0: own_norm        = min(own, 5) / 5
    # 1: opp_norm        = min(opp, 5) / 5
    # 2: own_single      = 1 ef own == 1
    # 3: opp_single      = 1 ef opp == 1
    # 4: own_strong      = 1 ef own >= 2
    # 5: opp_strong      = 1 ef opp >= 2
    # 6: own_block       = 1 ef own >= 2 og opp == 0
    # 7: opp_block       = 1 ef opp >= 2 og own == 0

    for i in range(N_POINTS):
        v = float(board[i + 1])
        own = max(v, 0.0)
        opp = max(-v, 0.0)

        own_clipped = min(own, 5.0)
        opp_clipped = min(opp, 5.0)

        base = i * POINT_FEATS

        feats[base + 0] = own_clipped / 5.0
        feats[base + 1] = opp_clipped / 5.0

        feats[base + 2] = 1.0 if own == 1.0 else 0.0
        feats[base + 3] = 1.0 if opp == 1.0 else 0.0

        feats[base + 4] = 1.0 if own >= 2.0 else 0.0
        feats[base + 5] = 1.0 if opp >= 2.0 else 0.0

        feats[base + 6] = 1.0 if (own >= 2.0 and opp == 0.0) else 0.0  # lokaður punktur
        feats[base + 7] = 1.0 if (opp >= 2.0 and own == 0.0) else 0.0  # lokaður punktur fyrir andstæðing

    # -------- 2) Global features (13) --------
    g = N_POINTS * POINT_FEATS

    # 2.1 Bars & borne off (4)
    scale_bar = 5.0
    scale_off = 15.0
    bar_plus  = float(board[25])
    bar_minus = float(board[26])
    off_plus  = float(board[27])
    off_minus = float(board[28])

    feats[g + 0] = bar_plus  / scale_bar
    feats[g + 1] = bar_minus / scale_bar
    feats[g + 2] = off_plus  / scale_off
    feats[g + 3] = off_minus / scale_off

    # 2.2 Pip counts & diff (3)
    pip_plus  = _pip_count(board, +1)
    pip_minus = _pip_count(board, -1)

    max_pip = 200.0
    feats[g + 4] = float(pip_plus)  / max_pip
    feats[g + 5] = float(pip_minus) / max_pip
    feats[g + 6] = float(pip_minus - pip_plus) / max_pip  # >0 ef +1 leiðir

    # 2.3 Contact / race indicator (1)
    # einföld approx: eru einhverir +1 checker fyrir aftan einhver -1 checker?
    contact = 0.0
    max_plus_point = 0
    min_minus_point = 25
    for i in range(1, 25):
        v = board[i]
        if v > 0 and i > max_plus_point:
            max_plus_point = i
        if v < 0 and i < min_minus_point:
            min_minus_point = i
    if max_plus_point < min_minus_point:
        # allir +1 checkers eru fyrir aftan alla -1 -> contact positíon
        contact = 1.0
    feats[g + 7] = contact

    # 2.4 Home-board styrkur (2)
    # fjöldi blockaðra punkta í home-board (19..24)
    own_home_blocks = 0.0
    opp_home_blocks = 0.0
    for i in range(19, 25):
        v = board[i]
        if v >= 2:
            own_home_blocks += 1.0
        if v <= -2:
            opp_home_blocks += 1.0

    feats[g + 8]  = own_home_blocks / 6.0
    feats[g + 9]  = opp_home_blocks / 6.0

    # 2.5 Dice features (3)
    # [die1/6, die2/6, er_double]
    d1, d2 = int(dice[0]), int(dice[1])
    feats[g + 10] = d1 / 6.0
    feats[g + 11] = d2 / 6.0
    feats[g + 12] = 1.0 if d1 == d2 else 0.0

    # nSecondRoll gætirðu líka sett inn ef þú vilt sem extra global feature,
    # en við erum nú þegar með info um doubles í feats[g+12].

    return feats

# -------------------- Stillingar --------------------


@dataclass
class CFG:
    gamma: float = 0.99
    lam: float = 0.9            # λ
    alpha: float = 3e-4         # learning-rate fyrir tanh-net
    eps_start: float = 0.10
    eps_end: float = 0.02
    eps_decay_steps: int = 200_000
    clip_e_norm: float = 10.0
    clip_param_step: float = 0.5
    hidden: int = 256           # stærð á leynilögum (við notum 2 lög núna)
    dropout: float = 0.0        # dropout probability í hidden-lögum


_cfg = CFG()
_steps = 0
_eval_mode = False

# geymum síðustu AFTERSTATE fyrir hvorn leikmann (+1/-1)
_last_afterstate: dict[int, np.ndarray | None] = {+1: None, -1: None}


def _epsilon() -> float:
    if _eval_mode:
        return 0.0
    f = min(1.0, _steps / max(1, _cfg.eps_decay_steps))
    return _cfg.eps_start + (_cfg.eps_end - _cfg.eps_start) * f

# -------------------- Critic net (Tanh, 2 lög + Dropout) --------------------


class Critic(nn.Module):
    """ Sigmoid(V) ≈ líkur á sigri (+1) úr gefnum features. """

    def __init__(self, in_dim: int = nx, h: int | None = None):
        super().__init__()
        h = _cfg.hidden if h is None else h

        # 2-laga MLP með Tanh + Dropout
        self.w1 = nn.Linear(in_dim, h, bias=True)
        self.w2 = nn.Linear(h, h, bias=True)
        self.act = nn.Tanh()
        self.dropout = nn.Dropout(_cfg.dropout)
        self.w3 = nn.Linear(h, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dropout virkar bara í training-mode (self.train()/self.eval())
        h1 = self.act(self.w1(x))
        h1 = self.dropout(h1)
        h2 = self.act(self.w2(h1))
        h2 = self.dropout(h2)
        y = self.w3(h2)
        return torch.sigmoid(y)


_critic = Critic().to(device)

# ---- Eligibility traces: tvö sett (fyrir hvorn leikmann) ----

_E: dict[int, dict[nn.Parameter, torch.Tensor]] = {
    +1: {p: torch.zeros_like(p, device=device) for p in _critic.parameters()},
    -1: {p: torch.zeros_like(p, device=device) for p in _critic.parameters()},
}


def _zero_traces(player: int | None = None) -> None:
    if player is None:
        for pl in (+1, -1):
            for p in _E[pl]:
                _E[pl][p].zero_()
    else:
        for p in _E[player]:
            _E[player][p].zero_()


def _clip_(t: torch.Tensor, max_norm: float) -> torch.Tensor:
    if max_norm is None or max_norm <= 0:
        return t
    n = t.norm().item()
    if n > max_norm:
        t.mul_(max_norm / (n + 1e-8))
    return t

# -------------------- TD(λ) uppfærsla --------------------


def _td_lambda_update(
    s_vec: np.ndarray,
    r: float,
    sp_vec: np.ndarray | None,
    done: bool,
    player: int,
) -> None:
    """
    TD(λ) update fyrir einn leikmann.

    Uppfærum V(s) í átt að r + γ V(sp).
    Notar eligibility traces E[player] yfir parameters.
    """
    if _eval_mode:
        return

    # tryggjum að dropout sé ON í training
    _critic.train()
    _critic.zero_grad(set_to_none=True)

    s_t = torch.tensor(s_vec[None, :], dtype=torch.float32, device=device, requires_grad=True)
    v_s = _critic(s_t)
    v_s.backward()  # setur .grad í parameters

    if done or sp_vec is None:
        v_sp = 0.0
    else:
        with torch.no_grad():
            sp_t = torch.tensor(sp_vec[None, :], dtype=torch.float32, device=device)
            v_sp = _critic(sp_t).item()

    delta = float(r + _cfg.gamma * v_sp - v_s.item())
    Epl = _E[player]

    for p in _critic.parameters():
        g = p.grad
        if g is None:
            continue

        # Accumulating traces
        Epl[p].mul_(_cfg.gamma * _cfg.lam).add_(g)
        _clip_(Epl[p], _cfg.clip_e_norm)

        step = Epl[p] * (_cfg.alpha * delta)
        _clip_(step, _cfg.clip_param_step)

        p.data.add_(step)

# -------------------- Stoð föll --------------------


def _enumerate_afterstates(board_eff: np.ndarray, dice: np.ndarray):
    """
    Skilar (moves, boards) þar sem boards eru AFTERSTATES fyrir player=+1
    á board_eff.
    """
    return Backgammon.legal_moves(board_eff, dice, player=+1)


def _encode_many(boards: list[np.ndarray], dice: np.ndarray, nSecondRoll: bool) -> np.ndarray:
    """
    Encoder fyrir marga afterstate-borða í einu (notað í action/select_move).
    """
    if len(boards) == 0:
        return np.zeros((0, nx), dtype=np.float32)
    X = np.zeros((len(boards), nx), dtype=np.float32)
    for i, b in enumerate(boards):
        X[i, :] = encode_hybrid(b, dice, nSecondRoll)
    return X


def _select_move(
    board_np: np.ndarray,
    dice: np.ndarray,
    player: int,
    nSecondRoll: bool,
    train: bool,
):
    """
    Velur move með greedy/ε-greedy yfir afterstate-values.
    Skilar:
        chosen_move, None, sp_feature_vec, chosen_board
    """
    # stillum netið í rétta mode fyrir dropout
    if train and (not _eval_mode):
        _critic.train()
    else:
        _critic.eval()

    if player == -1:
        board_eff = flipped_agent.flip_board(np.copy(board_np))
        flip_back = True
    else:
        board_eff = board_np
        flip_back = False

    moves, boards = _enumerate_afterstates(board_eff, dice)
    na = len(boards)
    if na == 0:
        return [], None, None, None

    X_sp = _encode_many(boards, dice, nSecondRoll)
    with torch.no_grad():
        Sp_t = torch.tensor(X_sp, dtype=torch.float32, device=device)
        vals = _critic(Sp_t).squeeze(1).cpu().numpy()

    if train and (np.random.rand() < _epsilon()):
        a_idx = np.random.randint(na)
    else:
        a_idx = int(np.argmax(vals))

    chosen_move = moves[a_idx]
    chosen_board = boards[a_idx]

    if flip_back:
        chosen_move = flipped_agent.flip_move(chosen_move)

    return chosen_move, None, X_sp[a_idx], chosen_board

# -------------------- Save / Load --------------------

DEFAULT_CKPT = Path("best.pt")
_loaded_once = False


def save(path: str = str(DEFAULT_CKPT)) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"critic": _critic.state_dict(), "steps": _steps}, p)


def load(path: str = str(DEFAULT_CKPT), map_location: str | torch.device = "cpu") -> None:
    global _loaded_once, _steps
    state = torch.load(path, map_location=map_location)
    _critic.load_state_dict(state["critic"])
    _steps = int(state.get("steps", 0))
    _loaded_once = True
    print(f"[agent_td_lambda_2layer] Loaded {path}")


def _lazy_load_if_available() -> None:
    global _loaded_once
    if _loaded_once:
        return
    if DEFAULT_CKPT.exists():
        try:
            load(str(DEFAULT_CKPT), map_location="cpu")
        except Exception as e:
            print(f"[agent_td_lambda_2layer] Warning: lazy load failed: {e}")
        _loaded_once = True

# -------------------- Public API --------------------

EXPECTS_DOUBLE_EOG = False


def set_eval_mode(is_eval: bool) -> None:
    global _eval_mode
    _eval_mode = bool(is_eval)


def episode_start() -> None:
    _zero_traces()
    _last_afterstate[+1] = None
    _last_afterstate[-1] = None


def end_episode(outcome, final_board, perspective) -> None:
    # ekkert sérstaklega að gera hér; traces hreinsuð í game_over_update
    pass


def game_over_update(final_board: np.ndarray, reward_plus1: int) -> None:
    """
    Terminal update: notar SÍÐUSTU afterstate fyrir hvorn leikmann
    reward_plus1: 1 ef +1 vann, annars 0
    """
    try:
        # +1 terminal target
        if _last_afterstate[+1] is not None:
            _td_lambda_update(
                s_vec=_last_afterstate[+1],
                r=float(reward_plus1),
                sp_vec=None,
                done=True,
                player=+1,
            )
        # -1 terminal target (andstætt)
        if _last_afterstate[-1] is not None:
            _td_lambda_update(
                s_vec=_last_afterstate[-1],
                r=float(1 - reward_plus1),
                sp_vec=None,
                done=True,
                player=-1,
            )
    except Exception as e:
        print(f"[agent_td_lambda_2layer] game_over_update warning: {e}")
    finally:
        _zero_traces()
        _last_afterstate[+1] = None
        _last_afterstate[-1] = None


def action(
    board_copy: np.ndarray,
    dice: np.ndarray,
    player: int,
    i: int,
    train: bool = False,
    train_config=None,
):
    """
    Kölluð af train.py/static agents:
    - board_copy: núverandi board (numpy array)
    - dice: tveir teningar
    - player: +1 eða -1
    - i: index fyrir doubles (0/1/2/3)
    - train: True ef í training-mode
    """
    global _steps
    _lazy_load_if_available()

    nSecondRoll_flag = bool((dice[0] == dice[1]) and (i == 0))
    move, _s_vec_unused, sp_vec, chosen_board = _select_move(
        np.copy(board_copy),
        dice,
        player,
        nSecondRoll_flag,
        train=train and (not _eval_mode),
    )

    if move is None or (isinstance(move, (list, tuple)) and len(move) == 0):
        return []

    if train and (not _eval_mode) and sp_vec is not None:
        # Afterstate-uppfærsla: prev_afterstate(player) -> sp_vec með r=0 (ekki terminal)
        prev_as = _last_afterstate[player]
        if prev_as is not None:
            _td_lambda_update(prev_as, r=0.0, sp_vec=sp_vec, done=False, player=player)

        # geymum núverandi afterstate fyrir næsta skref þessa leikmanns
        _last_afterstate[player] = sp_vec
        _steps += 1

    return move
