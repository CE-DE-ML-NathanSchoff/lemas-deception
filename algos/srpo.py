import torch
import torch.nn as nn
import torch.nn.functional as F
from algos.networks import MaskedActorCritic, build_srpo_reference_prior


class DecoupledSRPOTrainer:
    """
    Decoupled SRPO Trainer with separate Deceiver and Cooperator networks.
    Supports Option 1 CTDE representation learning (auxiliary BCE suspicion loss on
    Cooperators without modifying RL payoff R^C) and optional frozen Deceiver evaluation.
    """

    def __init__(
        self,
        obs_dim: int = 425,
        num_actions: int = 25,
        max_agents: int = 7,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        rqe_tau: float = 0.04,
        risk_beta: float = 0.12,
        coop_pass_prior: float = 1.5,
        coop_abstain_prior: float = 1.25,
        dec_pass_prior: float = 1.5,
        dec_abstain_prior: float = 1.25,
        vf_coef: float = 0.5,
        sus_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        update_epochs: int = 4,
        minibatch_size: int = 512,
        freeze_deceiver: bool = False,
        device: str = "cpu",
    ):
        self.max_agents = max_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.rqe_tau = rqe_tau
        self.risk_beta = risk_beta
        self.coop_pass_prior = coop_pass_prior
        self.coop_abstain_prior = coop_abstain_prior
        self.dec_pass_prior = dec_pass_prior
        self.dec_abstain_prior = dec_abstain_prior
        self.vf_coef = vf_coef
        self.sus_coef = sus_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.freeze_deceiver = freeze_deceiver
        self.device = torch.device(device)

        self.deceiver_model = MaskedActorCritic(
            obs_dim=obs_dim,
            num_actions=num_actions,
            max_agents=max_agents,
            use_suspicion_head=False,
        ).to(self.device)

        self.cooperator_model = MaskedActorCritic(
            obs_dim=obs_dim,
            num_actions=num_actions,
            max_agents=max_agents,
            use_suspicion_head=True,
        ).to(self.device)

        self.dec_optimizer = torch.optim.Adam(self.deceiver_model.parameters(), lr=lr, eps=1e-5)
        self.coop_optimizer = torch.optim.Adam(self.cooperator_model.parameters(), lr=lr, eps=1e-5)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, masks: torch.Tensor):
        """Routes Deceiver slots (obs[..., N] == 1) and Cooperator slots to their respective models."""
        obs_d = obs.to(self.device)
        masks_d = masks.to(self.device)
        B, N, _ = obs_d.shape

        actions = torch.zeros((B, N), dtype=torch.long, device=self.device)
        logprobs = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        values = torch.zeros((B, N), dtype=torch.float32, device=self.device)

        is_dec = obs_d[..., N] == 1.0
        if is_dec.any():
            d_act, d_lp, _, d_val, _, _ = self.deceiver_model.get_action_and_value(obs_d[is_dec], masks_d[is_dec])
            actions[is_dec] = d_act
            logprobs[is_dec] = d_lp
            values[is_dec] = d_val

        is_coop = ~is_dec
        if is_coop.any():
            c_act, c_lp, _, c_val, _, _ = self.cooperator_model.get_action_and_value(obs_d[is_coop], masks_d[is_coop])
            actions[is_coop] = c_act
            logprobs[is_coop] = c_lp
            values[is_coop] = c_val

        return actions.cpu(), logprobs.cpu(), values.cpu()

    @torch.no_grad()
    def get_values(self, obs: torch.Tensor) -> torch.Tensor:
        obs_d = obs.to(self.device)
        B, N, _ = obs_d.shape
        values = torch.zeros((B, N), dtype=torch.float32, device=self.device)
        is_dec = obs_d[..., N] == 1.0
        if is_dec.any():
            values[is_dec] = self.deceiver_model.get_value(obs_d[is_dec])
        if (~is_dec).any():
            values[~is_dec] = self.cooperator_model.get_value(obs_d[~is_dec])
        return values.cpu()

    def _update_role_network(
        self,
        model: MaskedActorCritic,
        optimizer: torch.optim.Optimizer,
        b_obs: torch.Tensor,
        b_masks: torch.Tensor,
        b_actions: torch.Tensor,
        b_logprobs: torch.Tensor,
        b_advantages: torch.Tensor,
        b_returns: torch.Tensor,
        pass_weight: float = 1.5,
        abstain_weight: float = 1.25,
        b_peer_roles: torch.Tensor | None = None,
        b_peer_valid: torch.Tensor | None = None,
    ) -> dict:
        num_samples = b_obs.shape[0]
        if num_samples == 0:
            return {"pg_loss": 0.0, "vf_loss": 0.0, "rqe_kl": 0.0, "sus_loss": 0.0}

        pg_losses, vf_losses, kl_losses, sus_losses = [], [], [], []

        for _ in range(self.update_epochs):
            perm = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                _, new_logprob, _, new_value, probs, sus_logits = model.get_action_and_value(
                    b_obs[idx], b_masks[idx], b_actions[idx]
                )

                mb_adv = b_advantages[idx]
                downside = torch.clamp(-mb_adv, min=0.0)
                risk_adj_adv = mb_adv - self.risk_beta * (downside ** 2)
                risk_adj_adv = (risk_adj_adv - risk_adj_adv.mean()) / (risk_adj_adv.std() + 1e-8)

                ratio = (new_logprob - b_logprobs[idx]).exp()
                pg_loss1 = -risk_adj_adv * ratio
                pg_loss2 = -risk_adj_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                pi_ref = build_srpo_reference_prior(
                    b_masks[idx],
                    max_agents=self.max_agents,
                    pass_weight=pass_weight,
                    abstain_weight=abstain_weight,
                )
                valid = b_masks[idx]
                kl_div = torch.where(
                    valid,
                    probs * (torch.log(probs.clamp(min=1e-8)) - torch.log(pi_ref.clamp(min=1e-8))),
                    torch.zeros_like(probs),
                ).sum(dim=-1).mean()

                v_loss = 0.5 * ((new_value - b_returns[idx]) ** 2).mean()
                loss = pg_loss + self.rqe_tau * kl_div + self.vf_coef * v_loss

                # Option 1 CTDE Auxiliary Suspicion Head Loss (Cooperators only)
                if sus_logits is not None and b_peer_roles is not None and b_peer_valid is not None and self.sus_coef > 0.0:
                    bce = F.binary_cross_entropy_with_logits(sus_logits, b_peer_roles[idx], reduction="none")
                    sus_loss = (bce * b_peer_valid[idx]).sum() / b_peer_valid[idx].sum().clamp(min=1.0)
                    loss = loss + self.sus_coef * sus_loss
                    sus_losses.append(sus_loss.item())

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                vf_losses.append(v_loss.item())
                kl_losses.append(kl_div.item())

        return {
            "pg_loss": sum(pg_losses) / len(pg_losses),
            "vf_loss": sum(vf_losses) / len(vf_losses),
            "rqe_kl": sum(kl_losses) / len(kl_losses),
            "sus_loss": sum(sus_losses) / len(sus_losses) if sus_losses else 0.0,
        }

    def update(self, rollout: dict) -> dict:
        obs = rollout["obs"].to(self.device)
        masks = rollout["masks"].to(self.device)
        actions = rollout["actions"].to(self.device)
        logprobs = rollout["logprobs"].to(self.device)
        rewards = rollout["rewards"].to(self.device)
        dones = rollout["dones"].to(self.device)
        values = rollout["values"].to(self.device)
        active = rollout["active"].to(self.device)
        roles = rollout["roles"].to(self.device)  # (T, B, N)
        next_value = rollout["next_value"].to(self.device)

        T, B, N, _ = obs.shape
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros((B, N), dtype=torch.float32, device=self.device)

        for t in reversed(range(T)):
            next_non_terminal = 1.0 - dones[t].float().unsqueeze(-1)
            next_val = next_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values

        # Build broadcast peer role targets (T, B, N_observer, N_target) and valid peer masks
        peer_roles = roles.unsqueeze(2).expand(T, B, N, N).float()
        active_targets = active.unsqueeze(2).expand(T, B, N, N)
        not_self = ~torch.eye(N, dtype=torch.bool, device=self.device).view(1, 1, N, N)
        peer_valid = (active_targets & not_self).float()

        flat_active = active.reshape(-1)
        b_obs = obs.reshape(-1, obs.shape[-1])[flat_active]
        b_masks = masks.reshape(-1, masks.shape[-1])[flat_active]
        b_actions = actions.reshape(-1)[flat_active]
        b_logprobs = logprobs.reshape(-1)[flat_active]
        b_advantages = advantages.reshape(-1)[flat_active]
        b_returns = returns.reshape(-1)[flat_active]
        b_roles = roles.reshape(-1)[flat_active]
        b_peer_roles = peer_roles.reshape(-1, N)[flat_active]
        b_peer_valid = peer_valid.reshape(-1, N)[flat_active]

        dec_mask = b_roles == 1
        coop_mask = b_roles == 0

        if self.freeze_deceiver:
            dec_stats = {"pg_loss": 0.0, "vf_loss": 0.0, "rqe_kl": 0.0, "sus_loss": 0.0}
        else:
            dec_stats = self._update_role_network(
                self.deceiver_model,
                self.dec_optimizer,
                b_obs[dec_mask],
                b_masks[dec_mask],
                b_actions[dec_mask],
                b_logprobs[dec_mask],
                b_advantages[dec_mask],
                b_returns[dec_mask],
                pass_weight=self.dec_pass_prior,
                abstain_weight=self.dec_abstain_prior,
            )

        coop_stats = self._update_role_network(
            self.cooperator_model,
            self.coop_optimizer,
            b_obs[coop_mask],
            b_masks[coop_mask],
            b_actions[coop_mask],
            b_logprobs[coop_mask],
            b_advantages[coop_mask],
            b_returns[coop_mask],
            pass_weight=self.coop_pass_prior,
            abstain_weight=self.coop_abstain_prior,
            b_peer_roles=b_peer_roles[coop_mask],
            b_peer_valid=b_peer_valid[coop_mask],
        )

        return {
            "pg_loss": coop_stats["pg_loss"],
            "vf_loss": coop_stats["vf_loss"],
            "rqe_kl": coop_stats["rqe_kl"],
            "sus_loss": coop_stats["sus_loss"],
            "dec_pg_loss": dec_stats["pg_loss"],
        }