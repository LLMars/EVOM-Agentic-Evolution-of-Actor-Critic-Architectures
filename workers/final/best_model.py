"""Keep the best PPO weights paired with their observation normalization."""

import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize


class BestModelEvalCallback(EvalCallback):
    def _on_step(self) -> bool:
        previous_best = self.best_mean_reward
        result = super()._on_step()
        if self.best_mean_reward > previous_best:
            normalizer = self.model.get_vec_normalize_env()
            if normalizer is None:
                raise RuntimeError("Best-model evaluation requires VecNormalize")
            normalizer.save(os.path.join(self.best_model_save_path, "vec_normalize.pkl"))
        return result


def load_best_model_and_env(save_dir: str, env_id: str, seed: int, device):
    best_dir = os.path.join(save_dir, "best_model")
    model_path = os.path.join(best_dir, "best_model.zip")
    normalizer_path = os.path.join(best_dir, "vec_normalize.pkl")
    for path in (model_path, normalizer_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Best checkpoint is missing: {path}")

    eval_env = VecNormalize.load(
        normalizer_path,
        make_vec_env(env_id, n_envs=1, seed=seed + 1),
    )
    eval_env.training = False
    eval_env.norm_reward = False
    try:
        best_model = PPO.load(model_path, device=device)
    except Exception:
        eval_env.close()
        raise
    return best_model, eval_env
