import numpy as np


class ObservationEncoder:
    """Encodes asymmetric agent observations, Action Strategy Profiles, and phase-valid action masks."""

    def __init__(self, max_agents: int = 7, horizon: int = 7, min_end_round: int = 3):
        self.N = max_agents
        self.H = horizon
        self.min_end_round = min_end_round
        self.NUM_ACTIONS = 3 * self.N + 4  # N accuse + N defend + 1 pass + N vote + 1 abstain + 1 end + 1 continue

        # Dynamic action index boundaries
        self.ACCUSE_OFFSET = 0
        self.DEFEND_OFFSET = self.N
        self.PASS_IDX = 2 * self.N
        self.VOTE_OFFSET = 2 * self.N + 1
        self.ABSTAIN_IDX = 3 * self.N + 1
        self.END_IDX = 3 * self.N + 2
        self.CONTINUE_IDX = 3 * self.N + 3

        # Observation dimensions:
        # Private: self_id (N) + is_deceiver (1) + known_deceivers (N) = 2N + 1
        # Public state: active_mask (N) + round_norm (1) + phase_onehot (3) + mark_status (N) + vote_weights (N) = 3N + 4
        # Raw histories: msg (H*N*3) + mark (H*N*2) + end (H*N*2) = 7 * H * N
        # Action Strategy Profile: N * 6 features (zeroed for self and inactive slots)
        self.profile_dim = 6
        self.obs_dim = (2 * self.N + 1) + (3 * self.N + 4) + (7 * self.H * self.N) + (self.N * self.profile_dim)

    def compute_action_profiles(self, state: dict) -> np.ndarray:
        """Computes public Action Strategy Profile phi_t(j) of shape (N, 6) from observable histories."""
        n = state["num_agents"]
        N = self.N
        elapsed = max(1, state["round"] if state["phase"] == 2 else state["round"] - 1)
        msg_hist = state["msg_history"]
        mark_hist = state["mark_history"]
        end_hist = state["end_history"]

        profiles = np.zeros((N, self.profile_dim), dtype=np.float32)

        for j in range(n):
            accuse_cnt, defend_cnt = 0, 0
            hypocrisy_cnt, vote_cnt, continue_cnt = 0, 0, 0
            mutual_defend_cnt, retaliatory_cnt, accused_cnt = 0, 0, 0

            max_r = state["round"] if state["phase"] > 0 else state["round"] - 1
            for r in range(max_r):
                is_acc, is_def, target_norm = msg_hist[r, j]
                msg_target = int(round(target_norm * N)) - 1 if (is_acc > 0 or is_def > 0) else -1

                has_vote = (r < state["round"] - 1) or (state["phase"] == 2)
                voted, v_target_norm = mark_hist[r, j] if has_vote else (0.0, 0.0)
                vote_target = int(round(v_target_norm * N)) - 1 if voted > 0 else -1

                has_end = r < state["round"] - 1
                part_end, voted_end = end_hist[r, j] if has_end else (0.0, 0.0)
                if part_end > 0 and voted_end == 0:
                    continue_cnt += 1

                if is_acc > 0:
                    accuse_cnt += 1
                    if has_vote and vote_target != msg_target:
                        hypocrisy_cnt += 1
                elif is_def > 0:
                    defend_cnt += 1
                    if has_vote and vote_target == msg_target:
                        hypocrisy_cnt += 1
                    if 0 <= msg_target < n:
                        k_acc, k_def, k_targ_norm = msg_hist[r, msg_target]
                        k_targ = int(round(k_targ_norm * N)) - 1 if (k_acc > 0 or k_def > 0) else -1
                        if k_def > 0 and k_targ == j:
                            mutual_defend_cnt += 1

                if voted > 0:
                    vote_cnt += 1

                was_accused = any(
                    msg_hist[r, k, 0] > 0 and (int(round(msg_hist[r, k, 2] * N)) - 1) == j
                    for k in range(n) if k != j
                )
                if was_accused:
                    accused_cnt += 1
                    if is_acc > 0 or is_def > 0:
                        retaliatory_cnt += 1

            denom_rounds = float(max(1, max_r))
            denom_end = float(max(1, state["round"] - 1))
            profiles[j] = [
                accuse_cnt / denom_rounds,
                defend_cnt / denom_rounds,
                hypocrisy_cnt / float(max(1, accuse_cnt + defend_cnt)),
                mutual_defend_cnt / float(max(1, defend_cnt)),
                vote_cnt / denom_rounds,
                continue_cnt / denom_end if state["round"] > 1 else 0.5,
            ]

        return profiles

    def encode_all(self, state: dict) -> np.ndarray:
        """Returns float32 array of shape (max_agents, obs_dim)."""
        obs_batch = np.zeros((self.N, self.obs_dim), dtype=np.float32)
        num_agents = state["num_agents"]
        roles = state["roles"]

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
        base_profiles = self.compute_action_profiles(state)

        public_prefix = np.concatenate([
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
                known_deceivers[:num_agents] = roles[:num_agents].astype(np.float32)

            # Mask out self slot in peer behavioral profiles
            peer_profiles = base_profiles.copy()
            peer_profiles[i] = 0.0

            obs_batch[i] = np.concatenate([
                self_id,
                is_deceiver,
                known_deceivers,
                public_prefix,
                peer_profiles.reshape(-1),
            ])

        return obs_batch

    def get_action_masks(self, state: dict) -> np.ndarray:
        """Returns bool array of shape (max_agents, NUM_ACTIONS) where True = valid action."""
        masks = np.zeros((self.N, self.NUM_ACTIONS), dtype=bool)
        num_agents = state["num_agents"]
        phase = state["phase"]
        mark_status = state["mark_status"]
        current_round = state["round"]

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

            elif phase == 2:  # END VOTING (gated until min_end_round)
                if mark_status[i] == 0 and current_round >= self.min_end_round:
                    masks[i, self.END_IDX] = True
                masks[i, self.CONTINUE_IDX] = True

        for i in range(num_agents, self.N):
            masks[i, self.CONTINUE_IDX] = True

        return masks