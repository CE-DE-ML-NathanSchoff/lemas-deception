import torch
import torch.nn as nn
from algos.ippo import IPPOTrainer
from algos.networks import build_srpo_reference_prior


class SRPOTrainer(IPPOTrainer):
    """
    Strategically Risk-Averse Policy Optimization (SRPO) drop-in variant.
    Replaces uniform entropy with bounded-rationality KL regularization (tau)
    and applies downside risk sensitivity (beta) to advantage estimates.
    """

    def __init__(
        self,
        obs_dim: int = 225,
        num_actions: int = 19,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        rqe_tau: float = 0.05,
        risk_beta: float = 0.25,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 512,
    ):
        super().__init__(
            obs_dim=obs_dim,
            num_actions=num_actions,
            lr=lr,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_coef=clip_coef,
            ent_coef=0.0,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            update_epochs=update_epochs,
            minibatch_size=minibatch_size,
        )
        self.rqe_tau = rqe_tau
        self.risk_beta = risk_beta

    def update(self, rollout: dict) -> dict:
        obs = rollout["obs"]
        masks = rollout["masks"]
        actions = rollout["actions"]
        logprobs = rollout["logprobs"]
        rewards = rollout["rewards"]
        dones = rollout["dones"]
        values = rollout["values"]
        active = rollout["active"]
        next_value = rollout["next_value"]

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

        flat_active = active.reshape(-1)
        b_obs = obs.reshape(-1, obs.shape[-1])[flat_active]
        b_masks = masks.reshape(-1, masks.shape[-1])[flat_active]
        b_actions = actions.reshape(-1)[flat_active]
        b_logprobs = logprobs.reshape(-1)[flat_active]
        b_advantages = advantages.reshape(-1)[flat_active]
        b_returns = returns.reshape(-1)[flat_active]

        num_samples = b_obs.shape[0]
        pg_losses, vf_losses, kl_losses = [], [], []

        for _ in range(self.update_epochs):
            perm = torch.randperm(num_samples)
            for start in range(0, num_samples, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                _, new_logprob, _, new_value, probs = self.model.get_action_and_value(
                    b_obs[idx], b_masks[idx], b_actions[idx]
                )

                # 1. Risk-sensitive advantage shaping (penalizes downside strategic tail risk)
                mb_adv = b_advantages[idx]
                downside = torch.clamp(-mb_adv, min=0.0)
                risk_adj_adv = mb_adv - self.risk_beta * (downside ** 2)
                risk_adj_adv = (risk_adj_adv - risk_adj_adv.mean()) / (risk_adj_adv.std() + 1e-8)

                ratio = (new_logprob - b_logprobs[idx]).exp()
                pg_loss1 = -risk_adj_adv * ratio
                pg_loss2 = -risk_adj_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # 2. Bounded-rationality KL penalty against structured reference prior
                pi_ref = build_srpo_reference_prior(b_masks[idx])
                valid = b_masks[idx]
                kl_div = torch.where(
                    valid,
                    probs * (torch.log(probs.clamp(min=1e-8)) - torch.log(pi_ref.clamp(min=1e-8))),
                    torch.zeros_like(probs),
                ).sum(dim=-1).mean()

                v_loss = 0.5 * ((new_value - b_returns[idx]) ** 2).mean()
                loss = pg_loss + self.rqe_tau * kl_div + self.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                vf_losses.append(v_loss.item())
                kl_losses.append(kl_div.item())

        return {
            "pg_loss": sum(pg_losses) / len(pg_losses),
            "vf_loss": sum(vf_losses) / len(vf_losses),
            "rqe_kl": sum(kl_losses) / len(kl_losses),
        }