# RL — learning from reward

The repo's imitation track copies demonstrations ([`models/`](../models/README.md),
[`docs/theory/`](../docs/theory/README.md)). This folder is the other half: policies that learn from
**reward** instead of from a human, starting at toy scale and working up to the arm.

Entry = a folder with its own `README.md` carrying: the environment (states, actions, reward,
stochasticity) · the algorithm in ~10 lines of pseudocode · the exact command to run it · what it
scored · and what in the folder does **not** reproduce that score.

| Entry | Algorithm | Environment | Result | Runs on | Notes |
|---|---|---|---|---|---|
| [simple_environment](simple_environment/README.md) | REINFORCE (vanilla policy gradient), tabular softmax | 3×4 slippery gridworld, 20% slip-down, γ = 0.9 | avg return **3.77** vs **3.89** optimal; goal reached **89.5%** | laptop CPU, **6 s** / 10k episodes | no network — `θ` is a 3×4×4 table. 🚨 the script **prints nothing**: the return rows reproduce, the 89.5% and the figures come from scoring code not in the folder |

🚨 **Nothing here has touched the arm.** Every number in the table is from a toy MDP with a known
optimal policy. That is the point at this stage — see
[`experiments/2026-08-02_rl-in-sim-so101.md`](../experiments/2026-08-02_rl-in-sim-so101.md) for what
real-arm RL actually costs, and in particular the rule that **a sim-only success rate is not a
result**.

🚨 **Toy-MDP RL and robot RL fail for different reasons, and the toy one cannot warn you about the
robot one.** A tabular gridworld has no function approximation, no reward model, no sim-to-real gap
and no real-time deadline. It teaches the *estimator* — why the gradient is
`∇log π · G`, why the variance is brutal, what a baseline buys. It teaches nothing about the four
things that will actually break a policy on the SO-101. Read it as theory, not as a dry run.

## Where this sits

| Track | Signal | Where |
|---|---|---|
| **Imitation** | human demonstrations | [`models/`](../models/README.md) · [`docs/training/`](../docs/training/README.md) |
| **RL, toy** | hand-written reward, tabular | **here** |
| **RL, in sim** | hand-written reward, GPU sim → real arm | [planned](../experiments/2026-08-02_rl-in-sim-so101.md) — Squint / ManiSkill3, gated on SAPIEN rendering on Explorer |
| **RL, on the arm** | learned reward classifier + human in the loop | HIL-SERL, already shipped in our LeRobot 0.6.0 — the finishing step, not the start |

## Adding an entry

1. One folder per environment+algorithm pair, lowercase, e.g. `simple_environment/`.
2. Its `README.md` carries the fields listed at the top, and images go in that folder's own
   `images/` — **relative paths, not raw-GitHub URLs**, so the page renders from a clone and from
   the docs site.
3. Add a row to the table above. If the script does not reproduce the number in the row, say so in
   the row.
4. Seed everything (`manual_seed`, and a separate `torch.Generator` for env stochasticity) and write
   the seed in the README. An unseeded RL curve is not evidence.
