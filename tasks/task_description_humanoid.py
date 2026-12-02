TASK_NAME = "Humanoid-v5"

ENV_DESCRIPTION = """Environment: Humanoid-v5 (MuJoCo)

Observation Space: Box(shape=(348,), float64)
  348-dimensional continuous vector containing:
  - Body and joint positions and velocities
  - Body inertias and center-of-mass velocities
  - Actuator forces and external contact forces

Action Space: Box(shape=(17,), float32, low=-0.4, high=0.4)
  17-dimensional continuous action vector:
  - Torques applied to abdomen, hip, knee, shoulder, and elbow joints
  - Actions are clipped to [-0.4, 0.4]

Task Objective:
  - Make the humanoid walk forward as fast as possible without falling
  - Reward = forward_reward + healthy_reward - control_cost - contact_cost
  - The episode terminates early if the humanoid becomes unhealthy
  - Typical episode length: up to 1000 steps
"""


FIXED_STATE_ACTION = """
[Fixed State Representation and Action Space Processing]
All individuals use the same state representation and action space processing:

State Representation:
- Raw observation space: 348-dimensional vector of kinematic, inertial, actuator, and contact features
- Preprocessing: Normalized via VecNormalize, same as baseline
- Final input dimension: 348

Action Space:
- Type: Continuous action space, 17 dimensions
- Processing: PolicyNet outputs 17-dimensional continuous action means
- Each action controls torque for one Humanoid joint actuator
"""


STATE_DIM = 348
ACTION_DIM = 17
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
