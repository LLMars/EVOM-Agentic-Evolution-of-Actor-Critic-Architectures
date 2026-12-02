TASK_NAME = "Reacher-v5"

ENV_DESCRIPTION = """Environment: Reacher-v5 (MuJoCo)

Observation Space: Box(shape=(10,), float64)
  10-dimensional continuous vector containing:
  - Cosines and sines of the two arm joint angles
  - Target coordinates and arm joint velocities
  - Fingertip position relative to the target

Action Space: Box(shape=(2,), float32, low=-1.0, high=1.0)
  2-dimensional continuous action vector:
  - Torques for the two arm hinge joints
  - Actions are clipped to [-1.0, 1.0]

Task Objective:
  - Move the arm fingertip as close as possible to a random target
  - Reward = negative target distance - control cost
  - The task normally truncates at the time limit instead of terminating early
  - Typical episode length: 50 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 10-dimensional vector of arm, target, and relative fingertip state
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 10

Action Space:
- Type: Continuous action space, 2 dimensions
- Processing: PolicyNet outputs 2-dimensional continuous action means
- Each action controls torque for one Reacher arm joint
"""


STATE_DIM = 10
ACTION_DIM = 2
ACTION_TYPE = "continuous"


EVAL_SEEDS = [42]
MAX_EPISODE_STEPS = 50


TRAIN_CONFIG = {
    "timesteps": 10000,
    "max_steps": 50,
}

FULL_TRAIN_CONFIG = {
    "timesteps": 500000,
    "max_steps": 50,
    "eval_freq": 10000,
    "n_eval_episodes": 5,
}
