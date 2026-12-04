import numpy as np


class ObservationEncoder:
    """Encodes asymmetric agent observations and phase-valid action masks."""

    NUM_ACTIONS = 19  # 5 accuse + 5 defend + 1 pass + 5 vote + 1 abstain + 1 end + 1 continue

    def __init__(self, max_agents: int = 5, horizon: int = 5):
        self.N = max_agents
        self.H = horizon

        # Action index boundaries
        self.ACCUSE_OFFSET = 0
        self.DEFEND_OFFSET = self.N
        self.PASS_IDX = 2 * self.N
        self.VOTE_OFFSET = 2 * self.N + 1
        self.ABSTAIN_IDX = 3 * self.N + 1
        self.END_IDX = 3 * self.N + 2
        self.CONTINUE_IDX = 3 * self.N + 3

        # Fixed observation feature dimension:
        # active_mask (5) + self_id (5) + is_deceiver (1) + known_deceivers (5)
        # + round_norm (1) + phase_onehot (3) + mark_status (5) + vote_weights (5)
        # + msg_history (5 rounds * 5 speakers * 3 [accuse_flag, defend_flag, target_norm]) = 75
        # + mark_vote_history (5 rounds * 5 voters * 2 [voted_flag, target_norm]) = 50
        # + end_vote_history (5 rounds * 5 voters * 2 [participated_flag, voted_end]) = 50
        self.obs_dim = (5 + 5 + 1 + 5) + (1 + 3 + 5 + 5) + (5 * 5 * 3) + (5 * 5 * 2) + (5 * 5 * 2)

    def encode_all(self, state: dict) -> np.ndarray:
        """Returns float32 array of shape (max_agents, obs_dim)."""
        obs_batch = np.zeros((self.N, self.obs_dim), dtype=np.float32)
        num_agents = state["num_agents"]
        roles = state["roles"]  # 1 = deceiver, 0 = cooperator

        # Shared public features
        active_mask = np.zeros(self.N, dtype=np.float32)
        active_mask[:num_agents] = 1.0

        round_norm = np.array([state["round"] / float(self.H)], dtype=np.float32)
        phase_onehot = np.zeros(3, dtype=np.float32)
        phase_onehot[state["phase"]] = 1.0

        mark_status = state["mark_status"].astype(np.float32)
        vote_weights = state["vote_weights"].astype(np.float32)

        msg_flat = state["msg_history"].reshape(-1).astype(np.float32)
        mark_flat = state["mark_history"].reshape(-1).astype(np.float32)
        end_flat = state["end_history"].reshape(-1).astype(np.float32)

        public_vec = np.concatenate([
            active_mask,
            round_norm,
            phase_onehot,
            mark_status,
            vote_weights,
            msg_flat,
            mark_flat,
            end_flat,
        ])

        for i in range(num_agents):
            self_id = np.zeros(self.N, dtype=np.float32)
            self_id[i] = 1.0

            is_deceiver = np.array([float(roles[i])], dtype=np.float32)
            known_deceivers = np.zeros(self.N, dtype=np.float32)
            if roles[i] == 1:
                # Deceivers observe all deceiver identities
                known_deceivers[:num_agents] = roles[:num_agents].astype(np.float32)

            obs_batch[i] = np.concatenate([self_id, is_deceiver, known_deceivers, public_vec])

        return obs_batch

    def get_action_masks(self, state: dict) -> np.ndarray:
        """Returns bool array of shape (max_agents, NUM_ACTIONS) where True = valid action."""
        masks = np.zeros((self.N, self.NUM_ACTIONS), dtype=bool)
        num_agents = state["num_agents"]
        phase = state["phase"]
        mark_status = state["mark_status"]

        for i in range(num_agents):
            if phase == 0:  # COMMUNICATION
                for j in range(num_agents):
                    if j != i:
                        masks[i, self.ACCUSE_OFFSET + j] = True
                        masks[i, self.DEFEND_OFFSET + j] = True
                masks[i, self.PASS_IDX] = True

            elif phase == 1:  # MARK VOTING
                for j in range(num_agents):
                    if j != i:
                        masks[i, self.VOTE_OFFSET + j] = True
                masks[i, self.ABSTAIN_IDX] = True

            elif phase == 2:  # END VOTING
                if mark_status[i] == 0:
                    masks[i, self.END_IDX] = True
                masks[i, self.CONTINUE_IDX] = True

        # Inactive padded slots take CONTINUE as dummy no-op
        for i in range(num_agents, self.N):
            masks[i, self.CONTINUE_IDX] = True

        return masks