import torch
from torch.distributions import Categorical
from environment import *
import matplotlib.pyplot as plt
import numpy as np

thetas = torch.nn.Parameter(torch.zeros((ROWS,COLS,len(MOVES)))) #here 4 values for each block showing the weights
learning_rate = 0.01
optimizer = torch.optim.SGD([thetas], lr=learning_rate)
episodes = 10000
gamma = 0.9 #discount factor
generator = torch.Generator().manual_seed(42)
torch.manual_seed(42)


episode_rewards = []

for episode in range(episodes):
    # 1. Play one episode and update the state and the reward
    state, done = START, False
    log_probs, rewards = [], []
    while not done and len(rewards) < 50:
        dist = Categorical(logits=thetas[state]) #uses softmax to calculate the probs
        action = dist.sample() #pick one action randomly based on the logits higher the value more chance of picking
        # Keep the computation graph for the selected action's log-probability.
        log_probs.append(dist.log_prob(action))
        next_state, reward, done = step(state,action.item(),generator)
        rewards.append(reward)
        state = next_state

    # 2. Calculate returns backward
    G = 0.0
    returns = []
    for reward in reversed(rewards):
        G = reward + gamma * G
        returns.append(G)
    returns.reverse()
    returns = thetas.new_tensor(returns) # converting into tensor
    episode_rewards.append(returns[0].item())

    # 3. Loss function
    loss = -(torch.stack(log_probs) * returns).sum()

    # 4. Backprop
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
