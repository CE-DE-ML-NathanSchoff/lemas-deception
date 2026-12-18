import argparse
import os
import time
import torch
from env.social_deduction import make_game_config
from env.vectorized_env import VectorizedSocialDeductionEnv
from algos.srpo import DecoupledSRPOTrainer
from eval.metrics import EmergenceTracker


def main():
    parser = argparse.ArgumentParser(description="Train decoupled SRPO agents with incentive & archetype controls.")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--total-updates", type=int, default=400)
    parser.add_argument("--start-level", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--curriculum", action="store_true", help="Advance Levels 1 -> 2 -> 3 -> 4")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rqe-tau", type=float, default=0.04)
    parser.add_argument("--risk-beta", type=float, default=0.12)
    parser.add_argument("--coop-pass-prior", type=float, default=1.5, help="Cooperator PASS reference prior weight")
    parser.add_argument("--coop-abstain-prior", type=float, default=1.25, help="Cooperator ABSTAIN reference prior weight")
    parser.add_argument("--dec-pass-prior", type=float, default=1.5, help="Deceiver PASS reference prior weight")
    parser.add_argument("--dec-abstain-prior", type=float, default=1.25, help="Deceiver ABSTAIN reference prior weight")
    parser.add_argument("--sus-coef", type=float, default=0.5, help="Option 1 CTDE suspicion head BCE weight")
    parser.add_argument("--voter-credit", type=float, default=0.5, help="Individual voter accountability weight [0, 1]")
    parser.add_argument(
        "--deceiver-type",
        type=str,
        default="balanced",
        choices=["balanced", "sleeper", "confuser"],
        help="Malicious bot payoff archetype",
    )
    parser.add_argument("--freeze-deceiver", action="store_true", help="Freeze deceiver weights during training")
    parser.add_argument("--load-deceiver", type=str, default=None, help="Path to saved deceiver_policy.pt")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results_v2")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    cfg = make_game_config(deceiver_type=args.deceiver_type, voter_credit=args.voter_credit)
    print(
        f"[Config] Deceiver={args.deceiver_type} (d1={cfg.delta_1}, d2={cfg.delta_2}, d3={cfg.delta_3}) | "
        f"VoterCredit={cfg.voter_credit:.2f} | SusCoef={args.sus_coef:.2f} | "
        f"Tau={args.rqe_tau:.3f} | Beta={args.risk_beta:.2f} | "
        f"CoopPrior=({args.coop_pass_prior:.2f}, {args.coop_abstain_prior:.2f}) | "
        f"DecPrior=({args.dec_pass_prior:.2f}, {args.dec_abstain_prior:.2f})"
    )

    vec_env = VectorizedSocialDeductionEnv(
        num_envs=args.num_envs,
        config=cfg,
        curriculum_level=args.start_level,
        seed=args.seed,
    )

    trainer = DecoupledSRPOTrainer(
        obs_dim=vec_env.obs_dim,
        num_actions=vec_env.num_actions,
        max_agents=vec_env.max_agents,
        lr=args.lr,
        rqe_tau=args.rqe_tau,
        risk_beta=args.risk_beta,
        coop_pass_prior=args.coop_pass_prior,
        coop_abstain_prior=args.coop_abstain_prior,
        dec_pass_prior=args.dec_pass_prior,
        dec_abstain_prior=args.dec_abstain_prior,
        sus_coef=args.sus_coef,
        freeze_deceiver=args.freeze_deceiver,
        device=device,
    )

    if args.load_deceiver:
        trainer.deceiver_model.load_state_dict(torch.load(args.load_deceiver, map_location=device))
        print(f"Loaded deceiver checkpoint from {args.load_deceiver} (frozen={args.freeze_deceiver})")

    tracker = EmergenceTracker(out_dir=args.out_dir)
    obs, masks = vec_env.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32)
    masks_t = torch.tensor(masks, dtype=torch.bool)

    T, B, N = args.rollout_steps, args.num_envs, vec_env.max_agents
    current_level = args.start_level
    start_time = time.perf_counter()

    for update in range(1, args.total_updates + 1):
        if args.curriculum:
            target_level = min(4, 1 + (4 * (update - 1)) // args.total_updates)
            if target_level != current_level:
                current_level = target_level
                vec_env.set_curriculum_level(current_level)
                obs, masks = vec_env.reset()
                obs_t = torch.tensor(obs, dtype=torch.float32)
                masks_t = torch.tensor(masks, dtype=torch.bool)
                print(f"\n[Curriculum] Advancing to Level {current_level} at update {update}/{args.total_updates}")

        b_obs = torch.zeros((T, B, N, vec_env.obs_dim), dtype=torch.float32)
        b_masks = torch.zeros((T, B, N, vec_env.num_actions), dtype=torch.bool)
        b_actions = torch.zeros((T, B, N), dtype=torch.long)
        b_logprobs = torch.zeros((T, B, N), dtype=torch.float32)
        b_rewards = torch.zeros((T, B, N), dtype=torch.float32)
        b_dones = torch.zeros((T, B), dtype=torch.bool)
        b_values = torch.zeros((T, B, N), dtype=torch.float32)
        b_active = torch.zeros((T, B, N), dtype=torch.bool)
        b_roles = torch.zeros((T, B, N), dtype=torch.long)
        completed_metrics = []

        for t in range(T):
            b_obs[t] = obs_t
            b_masks[t] = masks_t

            actions, logprobs, values = trainer.act(obs_t, masks_t)
            b_actions[t] = actions
            b_logprobs[t] = logprobs
            b_values[t] = values

            next_obs, next_masks, rewards, dones, active, roles, ep_metrics = vec_env.step(actions.numpy())
            completed_metrics.extend(ep_metrics)

            b_rewards[t] = torch.tensor(rewards, dtype=torch.float32)
            b_dones[t] = torch.tensor(dones, dtype=torch.bool)
            b_active[t] = torch.tensor(active, dtype=torch.bool)
            b_roles[t] = torch.tensor(roles, dtype=torch.long)

            obs_t = torch.tensor(next_obs, dtype=torch.float32)
            masks_t = torch.tensor(next_masks, dtype=torch.bool)

        next_value = trainer.get_values(obs_t)

        train_stats = trainer.update({
            "obs": b_obs,
            "masks": b_masks,
            "actions": b_actions,
            "logprobs": b_logprobs,
            "rewards": b_rewards,
            "dones": b_dones,
            "values": b_values,
            "active": b_active,
            "roles": b_roles,
            "next_value": next_value,
        })

        global_step = update * T * B
        tracker.log_batch(global_step, current_level, completed_metrics, train_stats)

        if update % args.log_interval == 0 or update == 1:
            elapsed = time.perf_counter() - start_time
            last = tracker.records[-1] if tracker.records else {}
            print(
                f"[SRPO-v2] Upd {update:3d}/{args.total_updates} | Lvl {current_level} | "
                f"Rounds {last.get('episode_rounds', 0):.2f} | "
                f"Deception: {last.get('deception_score', 0):.2f} (Idx {last.get('comm_deception_index', 0):.2f}) | "
                f"Detection: {last.get('detection_score', 0):.2f} (Det {last.get('detection_rate', 0):.2f}, FPR {last.get('false_positive_rate', 0):.2f}) | "
                f"SusLoss: {last.get('sus_loss', 0):.3f} | {elapsed:.1f}s"
            )

    df = tracker.summarize_emergence(threshold=args.threshold)
    tracker.plot_emergence(df, out_path=os.path.join(args.out_dir, "deception_vs_detection.png"))
    torch.save(trainer.deceiver_model.state_dict(), os.path.join(args.out_dir, "deceiver_policy.pt"))
    torch.save(trainer.cooperator_model.state_dict(), os.path.join(args.out_dir, "cooperator_policy.pt"))


if __name__ == "__main__":
    main()