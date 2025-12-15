#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import importlib
import json
import time
from pathlib import Path
import numpy as np

import backgammon

RESULTS_PATH = Path("tournament_results.json")


# ---------- utilities ----------
def _is_empty_move(move):
    if move is None:
        return True
    if isinstance(move, (list, tuple)):
        return len(move) == 0
    if isinstance(move, np.ndarray):
        return move.size == 0
    return False


def _opening_toss():
    """Return (starting_player, opening_dice). Reroll on ties.
    starting_player is +1 or -1. opening_dice is (d1, d2) with d1!=d2.
    """
    while True:
        d1 = np.random.randint(1, 7)
        d2 = np.random.randint(1, 7)
        if d1 == d2:
            continue
        starter = 1 if d1 > d2 else -1
        return starter, (d1, d2)


def _points_for_winner(final_board: np.ndarray, winner: int) -> int:
    """
    1 point: normal win
    2 points: gammon (loser has borne off 0 checkers)
    3 points: backgammon (loser has borne off 0 AND has checker on bar or in winner's home board)
    No doubling cube here.
    """
    b = np.asarray(final_board, dtype=np.int32)
    assert winner in (+1, -1)
    loser = -winner

    if loser == +1:
        loser_off = int(b[27])  # +1 off
        if loser_off > 0:
            return 1
        # backgammon condition for +1 as loser: on bar OR in -1 home board (19..24 have + checkers)
        on_bar = (b[25] > 0)
        in_winner_home = np.any(b[19:25] > 0)  # + checkers in 19..24
        return 3 if (on_bar or in_winner_home) else 2

    else:
        loser_off = int(-b[28])  # -1 off stored negative
        if loser_off > 0:
            return 1
        # backgammon condition for -1 as loser: on bar OR in +1 home board (1..6 have - checkers)
        on_bar = (b[26] < 0)
        in_winner_home = np.any(b[1:7] < 0)   # - checkers in 1..6
        return 3 if (on_bar or in_winner_home) else 2


# ---------- persistence ----------
def _canonical_pair(a: str, b: str) -> str:
    return "||".join(sorted((a, b)))


def load_results(path: Path):
    if not path.exists():
        return {
            "meta": {"created": time.time()},
            "agents": [],
            "pairs": {},  # key: "a||b" canonical
        }
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_results(path: Path, data: dict):
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    tmp.replace(path)


def _ensure_agent_in_store(store: dict, name: str):
    if name not in store["agents"]:
        store["agents"].append(name)
        store["agents"].sort()


def _ensure_pair_record(store: dict, a: str, b: str):
    key = _canonical_pair(a, b)
    if key not in store["pairs"]:
        store["pairs"][key] = {
            "a": min(a, b),
            "b": max(a, b),
            "games": 0,

            # wins tracked by actual module names (directional)
            "wins": {a: 0, b: 0},
            "losses": {a: 0, b: 0},

            # points-for/against tracked per player
            "points_for": {a: 0, b: 0},
            "points_against": {a: 0, b: 0},
        }
    else:
        # make sure keys exist (in case file was created with a different agent ordering)
        rec = store["pairs"][key]
        for field in ("wins", "losses", "points_for", "points_against"):
            rec.setdefault(field, {})
            rec[field].setdefault(a, 0)
            rec[field].setdefault(b, 0)
        rec.setdefault("games", 0)


# ---------- single game ----------
def play_one_game(agent_plus, agent_minus, commentary=False):
    """
    agent_plus: module for the +1 side (must expose .action)
    agent_minus: module for the -1 side
    returns (winner, final_board)
    """
    board = backgammon.init_board()

    # Opening toss decides who starts; those dice are used for the first move.
    player, dice = _opening_toss()

    while not backgammon.game_over(board) and not backgammon.check_for_error(board):
        if commentary:
            print(f"player {player}, dice {dice}")

        agent_mod = agent_plus if player == +1 else agent_minus
        move = agent_mod.action(board.copy(), dice, player, i=0, train=False)

        if not _is_empty_move(move):
            mv = np.asarray(move, dtype=np.int32)
            board = backgammon.update_board(board, mv, player)

        player = -player
        dice = backgammon.roll_dice()

    winner = -player  # winner is the one who just moved
    return winner, board


# ---------- round robin ----------
def run_round_robin(agent_names, games_per_pair=100, commentary_every=None, seed=None, results_path: Path = RESULTS_PATH):
    """
    Adds:
      - persistent storage: only plays missing games to reach games_per_pair per unordered pair
      - PPG scoring (1/2/3) plus win matrix

    Note:
      Sides are fixed for each pairing call (A as +1, B as -1), but opening toss decides who starts.
      Over many games, both agents will experience starting/second within their fixed side.
    """
    if seed is not None:
        np.random.seed(seed)

    store = load_results(results_path)

    # import agents
    agents = {name: importlib.import_module(name) for name in agent_names}
    names = list(agents.keys())
    n = len(names)

    # ensure store has these agents
    for nm in names:
        _ensure_agent_in_store(store, nm)

    t0 = time.time()
    pair_count = 0

    for i in range(n):
        for j in range(i + 1, n):
            a_name, b_name = names[i], names[j]
            a_mod, b_mod = agents[a_name], agents[b_name]

            _ensure_pair_record(store, a_name, b_name)
            key = _canonical_pair(a_name, b_name)
            rec = store["pairs"][key]

            already = int(rec.get("games", 0))
            need = int(games_per_pair) - already
            pair_count += 1

            print(f"\n=== Pair {pair_count}: {a_name} vs {b_name} — target {games_per_pair} games ===")
            print(f"    already: {already} | to_play: {max(0, need)} | results file: {results_path}")

            if need <= 0:
                # just print current summary
                wa = rec["wins"].get(a_name, 0)
                wb = rec["wins"].get(b_name, 0)
                pfa = rec["points_for"].get(a_name, 0)
                pfb = rec["points_for"].get(b_name, 0)
                gms = max(1, rec["games"])
                print(f"    (cached) wins: {a_name} {wa} — {wb} {b_name} | "
                      f"PPG: {a_name} {pfa/gms:.3f} / {b_name} {pfb/gms:.3f}")
                continue

            p_start = time.time()

            for g in range(1, need + 1):
                # A is +1 side, B is -1 side for this pairing
                winner, final_board = play_one_game(a_mod, b_mod, commentary=False)
                #print("iter=", g)
                # winner name and loser name (by side)
                if winner == +1:
                    w_name, l_name = a_name, b_name
                else:
                    w_name, l_name = b_name, a_name

                pts = _points_for_winner(final_board, winner)

                # update record
                rec["games"] += 1
                rec["wins"][w_name] = rec["wins"].get(w_name, 0) + 1
                rec["losses"][l_name] = rec["losses"].get(l_name, 0) + 1

                rec["points_for"][w_name] = rec["points_for"].get(w_name, 0) + pts
                rec["points_against"][l_name] = rec["points_against"].get(l_name, 0) + pts

                if commentary_every and (g % commentary_every == 0):
                    wa = rec["wins"].get(a_name, 0)
                    wb = rec["wins"].get(b_name, 0)
                    gms = max(1, rec["games"])
                    ppg_a = rec["points_for"].get(a_name, 0) / gms
                    ppg_b = rec["points_for"].get(b_name, 0) / gms
                    print(f"  [{already+g}/{games_per_pair}] wins {a_name}:{wa} {b_name}:{wb} | "
                          f"PPG {a_name}:{ppg_a:.3f} {b_name}:{ppg_b:.3f}")

                # save periodically to survive interruptions
                if (g % 50) == 0:
                    save_results(results_path, store)

            save_results(results_path, store)

            dt = time.time() - p_start
            wa = rec["wins"].get(a_name, 0)
            wb = rec["wins"].get(b_name, 0)
            gms = max(1, rec["games"])
            ppg_a = rec["points_for"].get(a_name, 0) / gms
            ppg_b = rec["points_for"].get(b_name, 0) / gms
            print(f"Pair result (cumulative): {a_name} {wa} — {wb} {b_name} | "
                  f"PPG: {a_name} {ppg_a:.3f} / {b_name} {ppg_b:.3f} | "
                  f"{dt:.2f}s ({dt/max(1,need):.4f}s/new game)")

    # --------- compute overall leaderboard from stored pairs among current agents ---------
    wins_total = {nm: 0 for nm in names}
    points_for_total = {nm: 0 for nm in names}
    points_against_total = {nm: 0 for nm in names}
    games_total = {nm: 0 for nm in names}

    # head-to-head wins matrix for current names (derived)
    h2h_wins = {a: {b: 0 for b in names if b != a} for a in names}

    for i in range(n):
        for j in range(i + 1, n):
            a, b = names[i], names[j]
            key = _canonical_pair(a, b)
            rec = store["pairs"].get(key)
            if not rec:
                continue

            gms = int(rec.get("games", 0))
            if gms <= 0:
                continue

            wa = int(rec["wins"].get(a, 0))
            wb = int(rec["wins"].get(b, 0))
            pfa = int(rec["points_for"].get(a, 0))
            pfb = int(rec["points_for"].get(b, 0))
            paa = int(rec["points_against"].get(a, 0))
            pab = int(rec["points_against"].get(b, 0))

            wins_total[a] += wa
            wins_total[b] += wb

            points_for_total[a] += pfa
            points_for_total[b] += pfb
            points_against_total[a] += paa
            points_against_total[b] += pab

            games_total[a] += gms
            games_total[b] += gms

            h2h_wins[a][b] = wa
            h2h_wins[b][a] = wb

    dur = time.time() - t0

    print("\n===== FINAL LEADERBOARD (by total points, then PPG) =====")
    leaderboard = []
    for nm in names:
        gms = max(1, games_total[nm])
        ppg = points_for_total[nm] / gms
        pdg = (points_for_total[nm] - points_against_total[nm]) / gms
        leaderboard.append((nm, points_for_total[nm], ppg, pdg, wins_total[nm], games_total[nm]))

    leaderboard.sort(key=lambda x: (x[1], x[2], x[4]), reverse=True)

    for rank, (nm, pts, ppg, pdg, w, gms) in enumerate(leaderboard, 1):
        print(f"{rank:2d}. {nm:22s}  points: {pts:7d}  PPG: {ppg:6.3f}  PD/G: {pdg:7.3f}  wins: {w:6d}  games: {gms:6d}")

    print("\n===== HEAD-TO-HEAD MATRIX (wins) =====")
    header = " " * 12 + " ".join(f"{nm:>12s}" for nm in names)
    print(header)
    for a in names:
        row = [f"{a:>12s}"]
        for b in names:
            if a == b:
                cell = "—"
            else:
                cell = str(h2h_wins[a][b])
            row.append(f"{cell:>12s}")
        print(" ".join(row))

    print(f"\nResults saved to: {results_path}")
    print(f"Wall time this run: {dur:.2f}s")

    return store


# ---------- example entry point ----------
if __name__ == "__main__":
    AGENTS = [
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
    run_round_robin(AGENTS, games_per_pair=1000, commentary_every=None, seed=42, results_path=RESULTS_PATH)
