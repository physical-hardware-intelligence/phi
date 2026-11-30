# Policy gradient on a slippery gridworld

The smallest honest REINFORCE: a 3×4 gridworld, a tabular softmax policy, and one SGD step per
episode. No neural network, no replay buffer, no baseline (until the last section). Everything that
makes policy gradients work — and everything that makes them noisy — is visible in 47 lines.

**Read this before** [`experiments/2026-08-02_rl-in-sim-so101.md`](../../experiments/2026-08-02_rl-in-sim-so101.md).
That one is about SAC in a GPU simulator on a real arm; this one is about *why the gradient has that
shape at all*.

## Run it

```bash
pip install torch matplotlib numpy          # no lerobot, no CUDA, no arm
python RL/simple_environment/vanilla_policy_gradient.py
```

Runs in well under a minute on a laptop CPU. Seeded (`manual_seed(42)`, plus a separate
`torch.Generator` for the slip), so two runs on the same machine give the same curve.

**Not the `phi` conda env, and it does not need one.** Same rule as [`simulation/`](../../simulation/README.md):
this is plain-pip territory, and `phi` is the environment that drives the real arm. Keep them apart.

## Environment and initial policy

<p align="center">
  <img src="images/gridworld-environment.png" width="400" alt="Gridworld environment">
  <img src="images/gridworld-initial-policy.png" width="400" alt="Initial policy">
</p>

Start bottom-left, goal +10, pits −5, 20% chance of slipping down. The policy starts at 25% for every action.

The whole MDP is [`environment.py`](environment.py) — 24 lines. `step()` does three things in order:
roll the slip, clamp the move to the walls, pay the reward. Episodes are capped at 50 steps in the
training loop, because an untrained policy will otherwise wander the top row forever.

## The math

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/policy_gradient_derivation_dark.png">
  <img src="images/policy_gradient_derivation_light.png" width="700" alt="Policy gradient derivation">
</picture>

## The algorithm (REINFORCE)

```
θ = zeros(3, 4, 4)                       # one logit per cell and action, π(a|s) = softmax(θ[s])

repeat for 10,000 episodes:
    play one episode, store log π(a_t|s_t) and r_t
    G_t = r_t + γ · G_{t+1}               # return from each step, γ = 0.9
    loss = − Σ_t log π(a_t|s_t) · G_t
    one SGD step on θ                     # learning rate 0.01
```

🔑 **`θ` is a lookup table, not a network.** `thetas[state]` indexes a 3×4×4 tensor and
`Categorical(logits=...)` softmaxes the four numbers it finds. There is no function approximation
anywhere, so nothing here can fail for the reasons deep RL fails — divergence, dead units, a bad
encoder. What is left is the *estimator*, which is the point of the exercise.

⚠️ **The loss must keep the graph.** `dist.log_prob(action)` is appended, not `.item()`-ed — the
returns `G_t` are constants multiplying it. Detach the log-prob by accident and the loss still runs,
still prints a number, and the policy never moves.

## Results

<p align="center">
  <img src="images/Plot1.png" width="400" alt="Learning curve">
  <img src="images/gridworld-trained-policy.png" width="400" alt="Trained policy">
</p>

| | Value |
|---|---|
| Average return, first 100 episodes | −2.23 |
| Average return, last 1,000 episodes | 3.77 |
| Best possible average return | 3.89 |
| Trained policy reaches the goal | 89.5% |

The agent learns to go **up and around the pits**: a slip only pushes it down, which is harmless on the top row and deadly just above the pits.

🚨 **The committed script trains and then exits — it prints nothing and plots nothing.**
Verified by re-running it 2026-11-29 (torch 2.11, laptop CPU, **6 s** for all 10,000 episodes):

- **The two return rows reproduce exactly** — `episode_rewards` holds −2.228 and 3.767. They are
  computed and then thrown away; the script has no `print`.
- **The 89.5% does not.** Nothing in this folder rolls the trained policy out greedily and counts
  goals, and nothing draws the two figures. That scoring code lives outside the repo.

⚠️ **`import matplotlib.pyplot as plt` on line 4 is unused and will stop the script dead** on any env
without matplotlib — including a bare `pip install torch`. Either install it or delete the line;
nothing in the file plots.

Anyone extending this should add the printing, the plotting and the greedy-rollout success check
*into* the script, and update this section.

## Improvement: REINFORCE with a baseline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/reinforce_baseline_dark.png">
  <img src="images/reinforce_baseline_light.png" width="740" alt="REINFORCE with a baseline">
</picture>

Not implemented in the script yet — the derivation above is the next thing to code.
