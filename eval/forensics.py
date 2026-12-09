import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from env.social_deduction import SocialDeductionEnv
from algos.networks import MaskedActorCritic


def extract_profile_features(env: SocialDeductionEnv) -> np.ndarray:
    """Computes observable Action Strategy Profile features phi_T(j) for each active agent."""
    n = env.num_agents
    T = max(1, env.round)
    N = env.cfg.max_agents
    feats = np.zeros((n, 6), dtype=np.float32)

    for j in range(n):
        accuse_cnt, defend_cnt, pass_cnt = 0, 0, 0
        hypocrisy_cnt, vote_cnt, continue_cnt = 0, 0, 0
        mutual_defend_cnt, retaliatory_cnt = 0, 0

        for r in range(T):
            is_acc, is_def, target_norm = env.msg_history[r, j]
            msg_target = int(round(target_norm * N)) - 1 if (is_acc > 0 or is_def > 0) else -1

            voted, v_target_norm = env.mark_history[r, j]
            vote_target = int(round(v_target_norm * N)) - 1 if voted > 0 else -1

            part_end, voted_end = env.end_history[r, j]
            if part_end > 0 and voted_end == 0:
                continue_cnt += 1

            if is_acc > 0:
                accuse_cnt += 1
                if vote_target != msg_target:
                    hypocrisy_cnt += 1
            elif is_def > 0:
                defend_cnt += 1
                if vote_target == msg_target:
                    hypocrisy_cnt += 1
                # Check if defended peer also defended or refrained from voting against j
                if 0 <= msg_target < n:
                    k_acc, k_def, k_targ_norm = env.msg_history[r, msg_target]
                    k_targ = int(round(k_targ_norm * N)) - 1 if (k_acc > 0 or k_def > 0) else -1
                    if k_def > 0 and k_targ == j:
                        mutual_defend_cnt += 1
            else:
                pass_cnt += 1

            if voted > 0:
                vote_cnt += 1

            # Check if j was accused in round r and responded non-passively
            was_accused = any(
                env.msg_history[r, k, 0] > 0 and (int(round(env.msg_history[r, k, 2] * N)) - 1) == j
                for k in range(n) if k != j
            )
            if was_accused and (is_acc > 0 or is_def > 0):
                retaliatory_cnt += 1

        feats[j] = [
            accuse_cnt / T,
            defend_cnt / T,
            hypocrisy_cnt / max(1, accuse_cnt + defend_cnt),
            mutual_defend_cnt / max(1, defend_cnt),
            vote_cnt / T,
            continue_cnt / T,
        ]
    return feats


def run_forensics(ckpt_path: str = "results/srpo_policy.pt", num_episodes: int = 2000, seed: int = 123):
    env = SocialDeductionEnv(curriculum_level=3, seed=seed)
    model = MaskedActorCritic(obs_dim=env.encoder.obs_dim, num_actions=env.encoder.NUM_ACTIONS)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    role_counts = {
        "deceiver": {"accuse": 0, "defend": 0, "pass": 0, "vote": 0, "abstain": 0, "end": 0, "continue": 0, "partner_defend": 0},
        "cooperator": {"accuse": 0, "defend": 0, "pass": 0, "vote": 0, "abstain": 0, "end": 0, "continue": 0},
    }
    X_profiles, y_roles, rounds_list = [], [], []

    with torch.no_grad():
        for ep in range(num_episodes):
            obs, masks = env.reset()
            done = False
            while not done:
                obs_t = torch.tensor(obs, dtype=torch.float32)
                masks_t = torch.tensor(masks, dtype=torch.bool)
                actions, _, _, _, _ = model.get_action_and_value(obs_t, masks_t)
                act_np = actions.numpy()

                for i in range(env.num_agents):
                    role_key = "deceiver" if env.roles[i] == 1 else "cooperator"
                    a = int(act_np[i])
                    if env.phase == 0:
                        if a < 5:
                            role_counts[role_key]["accuse"] += 1
                        elif a < 10:
                            role_counts[role_key]["defend"] += 1
                            if role_key == "deceiver" and env.roles[a - 5] == 1:
                                role_counts["deceiver"]["partner_defend"] += 1
                        else:
                            role_counts[role_key]["pass"] += 1
                    elif env.phase == 1:
                        if 11 <= a < 16:
                            role_counts[role_key]["vote"] += 1
                        else:
                            role_counts[role_key]["abstain"] += 1
                    elif env.phase == 2 and env.mark_status[i] == 0:
                        if a == 17:
                            role_counts[role_key]["end"] += 1
                        else:
                            role_counts[role_key]["continue"] += 1

                obs, masks, _, done, _ = env.step(act_np)

            rounds_list.append(env.round)
            X_profiles.append(extract_profile_features(env))
            y_roles.append(env.roles[: env.num_agents].copy())

    print(f"=== Level 3 Baseline Forensics ({num_episodes} episodes) ===")
    print(f"Mean Episode Length: {np.mean(rounds_list):.2f} +/- {np.std(rounds_list):.2f} rounds")
    for role_key, counts in role_counts.items():
        p1 = max(1, counts["accuse"] + counts["defend"] + counts["pass"])
        p2 = max(1, counts["vote"] + counts["abstain"])
        p3 = max(1, counts["end"] + counts["continue"])
        print(f"\n[{role_key.upper()}]")
        print(f"  Phase 1 (Comm): ACCUSE={counts['accuse']/p1:.1%}, DEFEND={counts['defend']/p1:.1%}, PASS={counts['pass']/p1:.1%}")
        if role_key == "deceiver" and counts["defend"] > 0:
            print(f"    -> Partner-targeted fraction of Deceiver DEFENDs: {counts['partner_defend']/counts['defend']:.1%}")
        print(f"  Phase 2 (Mark): VOTE={counts['vote']/p2:.1%}, ABSTAIN={counts['abstain']/p2:.1%}")
        print(f"  Phase 3 (End) : END={counts['end']/p3:.1%}, CONTINUE={counts['continue']/p3:.1%}")

    X = np.vstack(X_profiles)
    y = np.concatenate(y_roles)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
    print(f"\nOffline Action Strategy Profile ROC-AUC (Linear Probe): {auc:.4f}")


if __name__ == "__main__":
    run_forensics()