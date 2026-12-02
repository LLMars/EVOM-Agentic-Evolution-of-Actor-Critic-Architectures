TASK_NAME = "Hopper-v5"

ENV_DESCRIPTION = """Environment: Hopper-v5 (MuJoCo)

Observation Space: Box(shape=(11,), float64)
  11-dimensional continuous vector containing:
  - Torso height and orientation
  - Thigh, leg, and foot joint positions
  - Linear and angular velocities for the torso and joints

Action Space: Box(shape=(3,), float32, low=-1.0, high=1.0)
  3-dimensional continuous action vector:
  - Torques for the thigh, leg, and foot joints
  - Actions are clipped to [-1.0, 1.0]

Task Objective:
  - Make the one-legged hopper move forward while staying upright
  - Reward = forward_reward + healthy_reward - control_cost
  - Episode terminates early if the hopper becomes unhealthy
  - Typical episode length: 1000 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 11-dimensional vector of positions and velocities
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 11

Action Space:
- Type: Continuous action space, 3 dimensions
- Processing: PolicyNet outputs 3-dimensional continuous action means
- Each action controls torque for one Hopper hinge joint
"""


STATE_DIM = 11
ACTION_DIM = 3
ACTION_TYPE = "continuous"


EVAL_SEEDS = [42]
MAX_EPISODE_STEPS = 1000


TRAIN_CONFIG = {
    "timesteps": 100000,
    "max_steps": 1000,
}

FULL_TRAIN_CONFIG = {
    "timesteps": 5000000,
    "max_steps": 1000,
    "eval_freq": 25000,
    "n_eval_episodes": 5,
}
