import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = 2**0.5, bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class MaskedActorCritic(nn.Module):
    """Shared-parameter Actor-Critic with strict phase action masking."""

    def __init__(self, obs_dim: int = 225, num_actions: int = 19, hidden_dim: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        logits = self.actor(obs)
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=masked_logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value, dist.probs


def build_srpo_reference_prior(action_mask: torch.Tensor) -> torch.Tensor:
    """
    Constructs a bounded-rationality reference prior pi_ref over valid phase actions.
    Assigns slightly higher baseline mass to cautious/non-committal actions (PASS=10,
    ABSTAIN=16, CONTINUE=18) so agents only accuse or mark when expected value justifies risk.
    """
    prior_weights = torch.ones_like(action_mask, dtype=torch.float32)
    prior_weights[..., 10] = 2.0  # PASS
    prior_weights[..., 16] = 2.0  # ABSTAIN
    prior_weights[..., 18] = 1.5  # CONTINUE

    masked_weights = prior_weights * action_mask.float()
    return masked_weights / masked_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)