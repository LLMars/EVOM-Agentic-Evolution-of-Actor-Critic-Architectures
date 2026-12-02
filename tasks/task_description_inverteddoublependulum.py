TASK_NAME = "InvertedDoublePendulum-v5"

ENV_DESCRIPTION = """Environment: InvertedDoublePendulum-v5 (MuJoCo)

Observation Space: Box(shape=(9,), float64)
  9-dimensional continuous vector containing:
  - Cart position
  - Sines and cosines of both pole angles
  - Cart and pole velocities
  - Cart constraint force

Action Space: Box(shape=(1,), float32, low=-1.0, high=1.0)
  1-dimensional continuous action vector:
  - Horizontal force applied to the cart
  - Actions are clipped to [-1.0, 1.0]

Task Objective:
  - Keep both connected pendulums balanced upright
  - Reward = healthy_reward - distance_penalty - velocity_penalty
  - Episode terminates early when the second pole falls below the healthy height
  - Typical episode length: 1000 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 9-dimensional vector of cart and pendulum state
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 9

Action Space:
- Type: Continuous action space, 1 dimension
- Processing: PolicyNet outputs a 1-dimensional continuous action mean
- The action controls horizontal force on the cart
"""


STATE_DIM = 9
ACTION_DIM = 1
ACTION_TYPE = "continuous"


EVAL_SEEDS = [42]
MAX_EPISODE_STEPS = 1000


TRAIN_CONFIG = {
    "timesteps": 20000,
    "max_steps": 1000,
}

FULL_TRAIN_CONFIG = {
    "timesteps": 1000000,
    "max_steps": 1000,
    "eval_freq": 10000,
    "n_eval_episodes": 5,
}
