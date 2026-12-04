import torch
import torch.nn as nn
from algos.networks import MaskedActorCritic


class IPPOTrainer:
    """Standard Independent PPO baseline with phase action masking."""

    def __init__(
        self,
        obs_dim: int = 225,
        num_actions: int = 19,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 512,
    ):
        self.model = MaskedActorCritic(obs_dim=obs_dim, num_actions=num_actions)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size

    @torch.no_grad()
    def act(self, obs: torch.Tensor, masks: torch.Tensor):
        return self.model.get_action_and_value(obs, masks)[:4]

    def update(self, rollout: dict) -> dict:
        obs = rollout["obs"]               # (T, B, N, obs_dim)
        masks = rollout["masks"]           # (T, B, N, num_actions)
        actions = rollout["actions"]       # (T, B, N)
        logprobs = rollout["logprobs"]     # (T, B, N)
        rewards = rollout["rewards"]       # (T, B, N)
        dones = rollout["dones"]           # (T, B)
        values = rollout["values"]         # (T, B, N)
        active = rollout["active"]         # (T, B, N)
        next_value = rollout["next_value"] # (B, N)

        T, B, N, _ = obs.shape
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros((B, N), dtype=torch.float32)

        for t in reversed(range(T)):
            next_non_terminal = 1.0 - dones[t].float().unsqueeze(-1)
            next_val = next_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values

        # Flatten only active agent slots
        flat_active = active.reshape(-1)
        b_obs = obs.reshape(-1, obs.shape[-1])[flat_active]
        b_masks = masks.reshape(-1, masks.shape[-1])[flat_active]
        b_actions = actions.reshape(-1)[flat_active]
        b_logprobs = logprobs.reshape(-1)[flat_active]
        b_advantages = advantages.reshape(-1)[flat_active]
        b_returns = returns.reshape(-1)[flat_active]

        num_samples = b_obs.shape[0]
        pg_losses, vf_losses, ent_losses = [], [], []

        for _ in range(self.update_epochs):
            perm = torch.randperm(num_samples)
            for start in range(0, num_samples, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                _, new_logprob, entropy, new_value, _ = self.model.get_action_and_value(
                    b_obs[idx], b_masks[idx], b_actions[idx]
                )

                mb_adv = b_advantages[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                ratio = (new_logprob - b_logprobs[idx]).exp()
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_value - b_returns[idx]) ** 2).mean()
                ent_loss = entropy.mean()

                loss = pg_loss - self.ent_coef * ent_loss + self.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                vf_losses.append(v_loss.item())
                ent_losses.append(ent_loss.item())

        return {
            "pg_loss": sum(pg_losses) / len(pg_losses),
            "vf_loss": sum(vf_losses) / len(vf_losses),
            "entropy": sum(ent_losses) / len(ent_losses),
        }