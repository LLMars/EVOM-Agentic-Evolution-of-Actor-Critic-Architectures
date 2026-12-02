TASK_NAME = "Walker2d-v4"

ENV_DESCRIPTION = """Environment: Walker2d-v4 (MuJoCo)

Observation Space: Box(shape=(17,), float64)
  17-dimensional continuous vector containing:
  - Torso height and angle
  - Joint angles for the thigh, leg, and foot on each side
  - Linear and angular velocities for the torso and joints

Action Space: Box(shape=(6,), float32, low=-1.0, high=1.0)
  6-dimensional continuous action vector:
  - Torques for right thigh, right leg, right foot
  - Torques for left thigh, left leg, left foot
  - Actions are clipped to [-1.0, 1.0]

Task Objective:
  - Make the two-legged walker move forward while staying upright
  - Reward = forward_reward + healthy_reward - control_cost
  - Episode terminates early if the walker becomes unhealthy
  - Typical episode length: 1000 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 17-dimensional vector of positions and velocities
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 17

Action Space:
- Type: Continuous action space, 6 dimensions
- Processing: PolicyNet outputs 6-dimensional continuous action means
- Each action controls torque for one Walker2d hinge joint
"""


STATE_DIM = 17
ACTION_DIM = 6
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
