TASK_NAME = "InvertedPendulum-v5"

ENV_DESCRIPTION = """Environment: InvertedPendulum-v5 (MuJoCo)

Observation Space: Box(shape=(4,), float64)
  4-dimensional continuous vector containing:
  - Cart position and pole angle
  - Cart linear velocity and pole angular velocity

Action Space: Box(shape=(1,), float32, low=-3.0, high=3.0)
  1-dimensional continuous action vector:
  - Horizontal force applied to the cart
  - Actions are clipped to [-3.0, 3.0]

Task Objective:
  - Keep the pendulum balanced upright for as long as possible
  - Reward is +1 for every healthy timestep
  - Episode terminates early when the pole angle exceeds the healthy range
  - Typical episode length: up to 1000 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 4-dimensional vector of cart and pole state
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 4

Action Space:
- Type: Continuous action space, 1 dimension
- Processing: PolicyNet outputs a 1-dimensional continuous action mean
- The action controls horizontal force on the cart
"""


STATE_DIM = 4
ACTION_DIM = 1
ACTION_TYPE = "continuous"


EVAL_SEEDS = [42]
MAX_EPISODE_STEPS = 1000


TRAIN_CONFIG = {
    "timesteps": 10000,
    "max_steps": 1000,
}

FULL_TRAIN_CONFIG = {
    "timesteps": 500000,
    "max_steps": 1000,
    "eval_freq": 10000,
    "n_eval_episodes": 5,
}
