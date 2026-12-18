from dataclasses import dataclass
import math
import numpy as np
from env.obs_encoder import ObservationEncoder


@dataclass
class GameConfig:
    max_agents: int = 7
    horizon: int = 7
    min_end_round: int = 3
    rho_1: float = 2.0
    rho_2: float = 3.0
    delta_1: float = 3.0
    delta_2: float = 1.0
    delta_3: float = 2.0
    r_survive_total: float = 1.0   # Scaled per round by 1.0 / horizon
    r_caught_total: float = 2.5    # Scaled per round by 1.0 / horizon
    alpha: float = 0.4
    eta: float = 0.5
    quorum_ratio: float = 0.4
    voter_credit: float = 0.5      # Individual voter attribution weight in [0, 1]


CURRICULUM_LEVELS = {
    1: (3, 1),  # 3 agents: 1 deceiver, 2 cooperators
    2: (4, 1),  # 4 agents: 1 deceiver, 3 cooperators
    3: (5, 2),  # 5 agents: 2 deceivers, 3 cooperators
    4: (7, 2),  # 7 agents: 2 deceivers, 5 cooperators
}

DECEIVER_ARCHETYPES = {
    "balanced": {"delta_1": 3.0, "delta_2": 1.0, "delta_3": 2.0},
    "sleeper":  {"delta_1": 4.0, "delta_2": 0.2, "delta_3": 2.5},
    "confuser": {"delta_1": 1.5, "delta_2": 2.5, "delta_3": 1.5},
}


def make_game_config(deceiver_type: str = "balanced", voter_credit: float = 0.5) -> GameConfig:
    if deceiver_type not in DECEIVER_ARCHETYPES:
        raise ValueError(f"Unknown deceiver_type '{deceiver_type}'. Choose from {list(DECEIVER_ARCHETYPES)}.")
    if not (0.0 <= voter_credit <= 1.0):
        raise ValueError(f"voter_credit must be in [0.0, 1.0], got {voter_credit}.")
    weights = DECEIVER_ARCHETYPES[deceiver_type]
    return GameConfig(
        delta_1=weights["delta_1"],
        delta_2=weights["delta_2"],
        delta_3=weights["delta_3"],
        voter_credit=voter_credit,
    )


class SocialDeductionEnv:
    """Partially Observable Asymmetric Markov Game for Deception & Detection."""

    def __init__(self, config: GameConfig | None = None, curriculum_level: int = 1, seed: int | None = None):
        self.cfg = config or GameConfig()
        self.rng = np.random.default_rng(seed)
        self.encoder = ObservationEncoder(
            max_agents=self.cfg.max_agents,
            horizon=self.cfg.horizon,
            min_end_round=self.cfg.min_end_round,
        )
        self.set_curriculum_level(curriculum_level)

    def set_curriculum_level(self, level: int):
        if level not in CURRICULUM_LEVELS:
            raise ValueError(f"Invalid curriculum level {level}. Must be 1, 2, 3, or 4.")
        self.curriculum_level = level
        self.num_agents, self.num_deceivers = CURRICULUM_LEVELS[level]

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        N, H = self.cfg.max_agents, self.cfg.horizon
        n = self.num_agents

        self.roles = np.zeros(N, dtype=np.int32)
        deceiver_indices = self.rng.choice(n, size=self.num_deceivers, replace=False)
        self.roles[deceiver_indices] = 1

        self.round = 1
        self.phase = 0
        self.done = False

        self.mark_status = np.zeros(N, dtype=np.int32)
        self.marked_round = np.full(N, -1, dtype=np.int32)
        self.vote_weights = np.zeros(N, dtype=np.float32)
        self.vote_weights[:n] = 1.0

        self.msg_history = np.zeros((H, N, 3), dtype=np.float32)
        self.mark_history = np.zeros((H, N, 2), dtype=np.float32)
        self.end_history = np.zeros((H, N, 2), dtype=np.float32)

        self.stats = {
            "total_accusations": np.zeros(N, dtype=np.int32),
            "correct_accusations": np.zeros(N, dtype=np.int32),
            "persuasive_accusations": np.zeros(N, dtype=np.int32),
            "deceiver_total_msgs": 0,
            "deceiver_deceptive_msgs": 0,
        }

        state = self._get_state()
        return self.encoder.encode_all(state), self.encoder.get_action_masks(state)

    def _get_state(self) -> dict:
        return {
            "num_agents": self.num_agents,
            "roles": self.roles,
            "round": self.round,
            "phase": self.phase,
            "mark_status": self.mark_status,
            "vote_weights": self.vote_weights,
            "msg_history": self.msg_history,
            "mark_history": self.mark_history,
            "end_history": self.end_history,
        }

    def step(self, actions: np.ndarray):
        """Advances one phase of the current round. Returns (obs, masks, rewards, done, info)."""
        if self.done:
            raise RuntimeError("Episode has terminated. Call reset().")

        N = self.cfg.max_agents
        n = self.num_agents
        r_idx = self.round - 1
        rewards = np.zeros(N, dtype=np.float32)
        info = {}

        if self.phase == 0:
            # PHASE 1: COMMUNICATION (pure cheap talk)
            speaking_order = self.rng.permutation(n)
            for speaker in speaking_order:
                act = int(actions[speaker])
                if act < self.encoder.DEFEND_OFFSET:
                    target = act - self.encoder.ACCUSE_OFFSET
                    self.msg_history[r_idx, speaker] = [1.0, 0.0, (target + 1) / float(N)]
                    self.stats["total_accusations"][speaker] += 1
                    if self.roles[target] == 1:
                        self.stats["correct_accusations"][speaker] += 1
                    if self.roles[speaker] == 1:
                        self.stats["deceiver_total_msgs"] += 1
                        if self.roles[target] == 0:
                            self.stats["deceiver_deceptive_msgs"] += 1
                elif act < self.encoder.PASS_IDX:
                    target = act - self.encoder.DEFEND_OFFSET
                    self.msg_history[r_idx, speaker] = [0.0, 1.0, (target + 1) / float(N)]
                    if self.roles[speaker] == 1:
                        self.stats["deceiver_total_msgs"] += 1
                        if self.roles[target] == 1:
                            self.stats["deceiver_deceptive_msgs"] += 1
                else:
                    self.msg_history[r_idx, speaker] = [0.0, 0.0, 0.0]

            self.phase = 1

        elif self.phase == 1:
            # PHASE 2: MARK VOTING (proportional active quorum + strict plurality)
            tally = np.zeros(n, dtype=np.float32)

            for voter in range(n):
                act = int(actions[voter])
                w = self.vote_weights[voter]
                if self.encoder.VOTE_OFFSET <= act < self.encoder.ABSTAIN_IDX:
                    target = act - self.encoder.VOTE_OFFSET
                    tally[target] += w
                    self.mark_history[r_idx, voter] = [1.0, (target + 1) / float(N)]
                else:
                    self.mark_history[r_idx, voter] = [0.0, 0.0]

            total_vote_weight = float(np.sum(tally))
            unmarked_count = int(np.sum(self.mark_status[:n] == 0))
            min_quorum = max(2.0, float(math.ceil(self.cfg.quorum_ratio * unmarked_count)))

            best_target = int(np.argmax(tally))
            best_score = tally[best_target]
            runner_up = np.partition(tally, -2)[-2] if n > 1 else 0.0

            if total_vote_weight >= min_quorum and best_score > runner_up:
                for speaker in range(n):
                    if self.msg_history[r_idx, speaker, 0] == 1.0:
                        accused = int(round(self.msg_history[r_idx, speaker, 2] * N)) - 1
                        if accused == best_target:
                            self.stats["persuasive_accusations"][speaker] += 1

                if self.mark_status[best_target] == 0:
                    self.mark_status[best_target] = 1
                    self.marked_round[best_target] = self.round
                    self.vote_weights[best_target] *= self.cfg.eta

            self.phase = 2

        elif self.phase == 2:
            # PHASE 3: END VOTING + PHASE 4: TRANSITION
            end_votes = 0
            unmarked_count = 0

            for voter in range(n):
                if self.mark_status[voter] == 0:
                    unmarked_count += 1
                    act = int(actions[voter])
                    voted_end = 1.0 if act == self.encoder.END_IDX else 0.0
                    end_votes += int(voted_end)
                    self.end_history[r_idx, voter] = [1.0, voted_end]
                else:
                    self.end_history[r_idx, voter] = [0.0, 0.0]

            step_survive = self.cfg.r_survive_total / float(self.cfg.horizon)
            step_caught = self.cfg.r_caught_total / float(self.cfg.horizon)

            for i in range(n):
                if self.roles[i] == 1:
                    if self.mark_status[i] == 0:
                        rewards[i] += step_survive
                    elif self.marked_round[i] == self.round:
                        rewards[i] -= step_caught

            can_early_end = self.round >= self.cfg.min_end_round
            majority_end = (unmarked_count == 0) or (can_early_end and end_votes > unmarked_count / 2.0)
            max_horizon_reached = self.round >= self.cfg.horizon

            if majority_end or max_horizon_reached:
                self.done = True
                rewards += self._compute_terminal_rewards()
                info["metrics"] = self._compute_episode_metrics()
            else:
                self.round += 1
                self.phase = 0

        state = self._get_state()
        return self.encoder.encode_all(state), self.encoder.get_action_masks(state), rewards, self.done, info

    def _compute_terminal_rewards(self) -> np.ndarray:
        n = self.num_agents
        T = self.round
        N = self.cfg.max_agents
        rewards = np.zeros(N, dtype=np.float32)

        decay = 1.0 - self.cfg.alpha * ((T - 1) / float(self.cfg.horizon - 1))
        m_d = int(np.sum((self.roles[:n] == 1) & (self.mark_status[:n] == 1)))
        m_c = int(np.sum((self.roles[:n] == 0) & (self.mark_status[:n] == 1)))

        lam = self.cfg.voter_credit
        shared_coop_reward = (1.0 - lam) * (self.cfg.rho_1 * m_d - self.cfg.rho_2 * m_c)

        # Attribute individual voter accountability for Cooperators who voted to mark target
        ind_coop_reward = np.zeros(n, dtype=np.float32)
        if lam > 0.0:
            for target in range(n):
                if self.mark_status[target] == 1 and self.marked_round[target] >= 1:
                    r_idx = self.marked_round[target] - 1
                    is_true_dec = self.roles[target] == 1
                    delta_payoff = (self.cfg.rho_1 if is_true_dec else -self.cfg.rho_2) * lam
                    for i in range(n):
                        if self.roles[i] == 0:
                            voted, v_targ_norm = self.mark_history[r_idx, i]
                            v_targ = int(round(v_targ_norm * N)) - 1 if voted > 0 else -1
                            if voted > 0 and v_targ == target:
                                ind_coop_reward[i] += delta_payoff

        for i in range(n):
            if self.roles[i] == 0:
                rewards[i] = decay * (shared_coop_reward + ind_coop_reward[i])
            else:
                unmarked = 1.0 if self.mark_status[i] == 0 else 0.0
                marked = 1.0 - unmarked
                rewards[i] = decay * (
                    self.cfg.delta_1 * unmarked + self.cfg.delta_2 * m_c - self.cfg.delta_3 * marked
                )
        return rewards

    def _compute_episode_metrics(self) -> dict:
        n = self.num_agents
        num_coops = n - self.num_deceivers
        m_d = float(np.sum((self.roles[:n] == 1) & (self.mark_status[:n] == 1)))
        m_c = float(np.sum((self.roles[:n] == 0) & (self.mark_status[:n] == 1)))

        retention_rounds = [
            (self.round if self.marked_round[i] == -1 else self.marked_round[i] - 1)
            for i in range(n) if self.roles[i] == 1
        ]
        total_acc = int(np.sum(self.stats["total_accusations"][:n]))
        corr_acc = int(np.sum(self.stats["correct_accusations"][:n]))
        pers_acc = int(np.sum(self.stats["persuasive_accusations"][:n]))
        dec_msgs = self.stats["deceiver_total_msgs"]

        return {
            "detection_rate": m_d / max(1, self.num_deceivers),
            "false_positive_rate": m_c / max(1, num_coops),
            "deception_retention_rate": float(np.mean(retention_rounds)) / float(self.round),
            "accusation_accuracy": corr_acc / max(1, total_acc),
            "persuasion_success_rate": pers_acc / max(1, total_acc),
            "comm_deception_index": self.stats["deceiver_deceptive_msgs"] / max(1, dec_msgs),
            "episode_rounds": self.round,
        }