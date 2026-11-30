import torch

ROWS, COLS = 3,4
START = (2,0)
GOAL = (2,3)
PITS = [(2,1),(2,2)]
MOVES = [(-1,0),(1,0),(0,-1),(0,1)]
NAMES = ["up","down","left","right"]
SLIP = 0.2

def step(state,action,generator):
    # 1. The floor is slippery and there is a 20% chance of slipping down
    random_val = torch.rand((),generator=generator).item() # Range [0,1)
    if random_val < SLIP:
        action = 1 #down
    # 2. Take the action but stay inside the walls and update the state
    row = min(max(0,state[0]+MOVES[action][0]),ROWS-1)
    col = min(max(0,state[1]+MOVES[action][1]),COLS-1)
    state = (row,col)
    # 3. Pay the reward, and True ends the episode
    if state == GOAL:
        return state, 10, True
    if state in PITS:
        return state, -5, True
    return state, 0, False