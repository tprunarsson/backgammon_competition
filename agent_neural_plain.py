#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch
import torch.nn as nn
import backgammon

DEVICE = torch.device("cpu")
STATE_DIM = 29
HIDDEN = 256

class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1)
        )

    def forward(self, x):
        return self.net(x.float())

def encode(board):
    return np.array(board, dtype=np.float32)

# Load trained weights
NET = ValueNet().to(DEVICE)
try:
    state = torch.load("checkpoints/plain_neural.pt", map_location=DEVICE)
    NET.load_state_dict(state["net"])
    NET.eval()
    print("[agent_submit] Loaded best_neural_td.pt")
except:
    print("[agent_submit] ⚠ No checkpoint found, running untrained model.")

def action(board_copy, dice, player, i=0, **_):
    moves, after_states = backgammon.legal_moves(board_copy, dice, player)
    if not moves:
        return []

    values = []
    for s in after_states:
        x = encode(s)
        v = NET(torch.tensor(x)).item()
        values.append(v)

    return moves[int(np.argmax(values))]
