import os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, brier_score_loss

from env.social_deduction import SocialDeductionEnv, make_game_config
from algos.networks import MaskedActorCritic


def evaluate_pair(
    dec_ckpt: str,
    coop_ckpt: str,
    deceiver_type: str = "balanced",
    level: int = 4,
    num_episodes: int = 1000,
    seed: int = 123,
) -> dict:
    cfg = make_game_config(deceiver_type=deceiver_type, voter_credit=0.5)
    env = SocialDeductionEnv(config=cfg, curriculum_level=level, seed=seed)

    dec_model = MaskedActorCritic(
        obs_dim=env.encoder.obs_dim,
        num_actions=env.encoder.NUM_ACTIONS,
        max_agents=env.cfg.max_agents,
        use_suspicion_head=False,
    )
    dec_model.load_state_dict(torch.load(dec_ckpt, map_location="cpu"))
    dec_model.eval()

    coop_model = MaskedActorCritic(
        obs_dim=env.encoder.obs_dim,
        num_actions=env.encoder.NUM_ACTIONS,
        max_agents=env.cfg.max_agents,
        use_suspicion_head=True,
    )
    coop_model.load_state_dict(torch.load(coop_ckpt, map_location="cpu"))
    coop_model.eval()

    det_rates, fpr_rates, rounds_list = [], [], []
    sus_probs_all, sus_targets_all = [], []
    N = env.cfg.max_agents

    with torch.no_grad():
        for _ in range(num_episodes):
            obs, masks = env.reset()
            done = False
            while not done:
                obs_t = torch.tensor(obs, dtype=torch.float32)
                masks_t = torch.tensor(masks, dtype=torch.bool)
                actions = torch.zeros(N, dtype=torch.long)

                is_dec = obs_t[..., N] == 1.0
                if is_dec.any():
                    d_act, _, _, _, _, _ = dec_model.get_action_and_value(obs_t[is_dec], masks_t[is_dec])
                    actions[is_dec] = d_act

                is_coop = (~is_dec) & (torch.arange(N) < env.num_agents)
                if is_coop.any():
                    c_act, _, _, _, _, sus_logits = coop_model.get_action_and_value(
                        obs_t[is_coop], masks_t[is_coop]
                    )
                    actions[is_coop] = c_act

                    # Record Cooperator suspicion head predictions at final round
                    if env.phase == 2 and sus_logits is not None:
                        probs = torch.sigmoid(sus_logits).numpy()
                        coop_indices = np.where(is_coop.numpy())[0]
                        for row_idx, i in enumerate(coop_indices):
                            for j in range(env.num_agents):
                                if j != i:
                                    sus_probs_all.append(float(probs[row_idx, j]))
                                    sus_targets_all.append(int(env.roles[j]))

                obs, masks, _, done, info = env.step(actions.numpy())

            m = info["metrics"]
            det_rates.append(m["detection_rate"])
            fpr_rates.append(m["false_positive_rate"])
            rounds_list.append(m["episode_rounds"])

    roc_auc = roc_auc_score(sus_targets_all, sus_probs_all) if sus_targets_all else 0.0
    brier = brier_score_loss(sus_targets_all, sus_probs_all) if sus_targets_all else 1.0

    return {
        "det": float(np.mean(det_rates)),
        "fpr": float(np.mean(fpr_rates)),
        "rounds": float(np.mean(rounds_list)),
        "roc_auc": float(roc_auc),
        "brier": float(brier),
    }


def main():
    deceivers = {
        "Balanced": ("results_v2_vc05_balanced/deceiver_policy.pt", "balanced"),
        "Sleeper":  ("results_v2_vc05_sleeper/deceiver_policy.pt", "sleeper"),
        "Confuser": ("results_v2_vc05_confuser/deceiver_policy.pt", "confuser"),
    }
    cooperators = {
        "Coop-Balanced": "results_v2_vc05_balanced/cooperator_policy.pt",
        "Coop-Sleeper-Probe": "results_probe_sleeper_lvl4/cooperator_policy.pt",
        "Coop-Confuser-Probe": "results_probe_confuser_lvl4/cooperator_policy.pt",
    }

    print("=== Zero-Shot Cross-Archetype Evaluation Matrix (Level 4: n=7, D=2, C=5) ===")
    header = f"{'Detector':<22} | " + " | ".join(f"{name:^24}" for name in deceivers)
    print(header)
    print("-" * len(header))

    for coop_name, coop_path in cooperators.items():
        if not os.path.exists(coop_path):
            print(f"{coop_name:<22} | Missing {coop_path}")
            continue
        cells = []
        for dec_name, (dec_path, dec_type) in deceivers.items():
            res = evaluate_pair(dec_path, coop_path, deceiver_type=dec_type, level=4, num_episodes=1000)
            cells.append(f"Det {res['det']:.2f} FPR {res['fpr']:.2f} AUC {res['roc_auc']:.2f}")
        print(f"{coop_name:<22} | " + " | ".join(f"{c:^24}" for c in cells))


if __name__ == "__main__":
    main()