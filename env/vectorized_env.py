import numpy as np
from env.social_deduction import SocialDeductionEnv, GameConfig


class VectorizedSocialDeductionEnv:
    """Runs B parallel SocialDeductionEnv instances with auto-reset and CTDE role tracking."""

    def __init__(self, num_envs: int = 64, config: GameConfig | None = None, curriculum_level: int = 1, seed: int = 42):
        self.num_envs = num_envs
        self.envs = [
            SocialDeductionEnv(config=config, curriculum_level=curriculum_level, seed=seed + idx)
            for idx in range(num_envs)
        ]
        self.max_agents = self.envs[0].cfg.max_agents
        self.obs_dim = self.envs[0].encoder.obs_dim
        self.num_actions = self.envs[0].encoder.NUM_ACTIONS

    def set_curriculum_level(self, level: int):
        for env in self.envs:
            env.set_curriculum_level(level)

    def reset(self):
        obs_batch = np.zeros((self.num_envs, self.max_agents, self.obs_dim), dtype=np.float32)
        mask_batch = np.zeros((self.num_envs, self.max_agents, self.num_actions), dtype=bool)
        for idx, env in enumerate(self.envs):
            obs_batch[idx], mask_batch[idx] = env.reset()
        return obs_batch, mask_batch

    def step(self, actions: np.ndarray):
        """
        actions: int array of shape (num_envs, max_agents)
        Returns: obs, masks, rewards, dones, active_mask, roles_batch, completed_metrics
        """
        obs_batch = np.zeros((self.num_envs, self.max_agents, self.obs_dim), dtype=np.float32)
        mask_batch = np.zeros((self.num_envs, self.max_agents, self.num_actions), dtype=bool)
        reward_batch = np.zeros((self.num_envs, self.max_agents), dtype=np.float32)
        done_batch = np.zeros(self.num_envs, dtype=bool)
        active_batch = np.zeros((self.num_envs, self.max_agents), dtype=bool)
        roles_batch = np.zeros((self.num_envs, self.max_agents), dtype=np.int32)
        completed_metrics = []

        for idx, env in enumerate(self.envs):
            active_batch[idx, :env.num_agents] = True
            # Record ground-truth roles of the transition BEFORE auto-reset
            roles_batch[idx, :env.num_agents] = env.roles[:env.num_agents]

            obs, masks, rewards, done, info = env.step(actions[idx])
            reward_batch[idx] = rewards
            done_batch[idx] = done

            if done:
                completed_metrics.append(info["metrics"])
                obs, masks = env.reset()

            obs_batch[idx] = obs
            mask_batch[idx] = masks

        return obs_batch, mask_batch, reward_batch, done_batch, active_batch, roles_batch, completed_metrics