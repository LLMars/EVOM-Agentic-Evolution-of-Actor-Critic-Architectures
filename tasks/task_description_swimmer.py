TASK_NAME = "Swimmer-v5"

ENV_DESCRIPTION = """Environment: Swimmer-v5 (MuJoCo)

Observation Space: Box(shape=(8,), float64)
  8-dimensional continuous vector containing:
  - Body orientation and two rotor joint angles
  - Linear and angular velocities of the body and joints
  - The absolute x and y positions are excluded by default

Action Space: Box(shape=(2,), float32, low=-1.0, high=1.0)
  2-dimensional continuous action vector:
  - Torques applied to the two rotor joints between body segments
  - Actions are clipped to [-1.0, 1.0]

Task Objective:
  - Make the three-link swimmer move forward as fast as possible
  - Reward = forward_reward - control_cost
  - The task does not terminate early and truncates at 1000 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 8-dimensional vector of body/joint positions and velocities
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 8

Action Space:
- Type: Continuous action space, 2 dimensions
- Processing: PolicyNet outputs 2-dimensional continuous action means
- Each action controls torque for one Swimmer rotor joint
"""


STATE_DIM = 8
ACTION_DIM = 2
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
