TASK_NAME = "Pusher-v5"

ENV_DESCRIPTION = """Environment: Pusher-v5 (MuJoCo)

Observation Space: Box(shape=(23,), float64)
  23-dimensional continuous vector containing:
  - Arm joint positions and velocities
  - Object position relative to the robot
  - Goal position and object-to-goal information

Action Space: Box(shape=(7,), float32, low=-2.0, high=2.0)
  7-dimensional continuous action vector:
  - Torques for the robot arm joints
  - Actions are clipped to [-2.0, 2.0]

Task Objective:
  - Move the robot arm to push an object toward the target goal
  - Reward balances object-goal distance, arm-object distance, and control cost
  - The task normally truncates at the time limit instead of terminating early
  - Typical episode length: 100 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 23-dimensional vector of arm, object, and goal state
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 23

Action Space:
- Type: Continuous action space, 7 dimensions
- Processing: PolicyNet outputs 7-dimensional continuous action means
- Each action controls torque for one Pusher arm joint
"""


STATE_DIM = 23
ACTION_DIM = 7
ACTION_TYPE = "continuous"


EVAL_SEEDS = [42]
MAX_EPISODE_STEPS = 100


TRAIN_CONFIG = {
    "timesteps": 10000,
    "max_steps": 100,
}

FULL_TRAIN_CONFIG = {
    "timesteps": 500000,
    "max_steps": 100,
    "eval_freq": 10000,
    "n_eval_episodes": 5,
}
