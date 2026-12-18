import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = 2**0.5, bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MaskedActorCritic(nn.Module):
    """Actor-Critic with phase action masking and optional CTDE suspicion head."""

    def __init__(
        self,
        obs_dim: int = 425,
        num_actions: int = 25,
        max_agents: int = 7,
        hidden_dim: int = 192,
        use_suspicion_head: bool = False,
    ):
        super().__init__()
        self.max_agents = max_agents
        self.use_suspicion_head = use_suspicion_head

        self.encoder = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.policy_head = layer_init(nn.Linear(hidden_dim, num_actions), std=0.01)
        self.value_head = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

        if use_suspicion_head:
            self.suspicion_head = nn.Sequential(
                layer_init(nn.Linear(hidden_dim, hidden_dim // 2)),
                nn.Tanh(),
                layer_init(nn.Linear(hidden_dim // 2, max_agents), std=0.01),
            )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.encoder(obs)
        return self.value_head(features).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        features = self.encoder(obs)
        logits = self.policy_head(features)
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=masked_logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.value_head(features).squeeze(-1)
        sus_logits = self.suspicion_head(features) if self.use_suspicion_head else None
        return action, log_prob, entropy, value, dist.probs, sus_logits


def build_srpo_reference_prior(
    action_mask: torch.Tensor,
    max_agents: int = 7,
    pass_weight: float = 1.5,
    abstain_weight: float = 1.25,
    continue_weight: float = 1.25,
) -> torch.Tensor:
    """
    Constructs a bounded-rationality reference prior pi_ref over valid phase actions.
    Computes PASS, ABSTAIN, and CONTINUE indices dynamically from max_agents.
    """
    pass_idx = 2 * max_agents
    abstain_idx = 3 * max_agents + 1
    continue_idx = 3 * max_agents + 3

    prior_weights = torch.ones_like(action_mask, dtype=torch.float32)
    prior_weights[..., pass_idx] = pass_weight
    prior_weights[..., abstain_idx] = abstain_weight
    prior_weights[..., continue_idx] = continue_weight

    masked_weights = prior_weights * action_mask.float()
    return masked_weights / masked_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)