import argparse
import os
import time
import torch
from env.vectorized_env import VectorizedSocialDeductionEnv
from algos.srpo import SRPOTrainer
from eval.metrics import EmergenceTracker


def main():
    parser = argparse.ArgumentParser(description="Train SRPO agents to measure Deception vs. Detection emergence speed.")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--total-updates", type=int, default=300)
    parser.add_argument("--start-level", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--curriculum", action="store_true", help="Advance Levels 1 -> 2 -> 3 across training")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--rqe-tau", type=float, default=0.05, help="SRPO bounded-rationality KL weight")
    parser.add_argument("--risk-beta", type=float, default=0.25, help="SRPO downside risk aversion")
    parser.add_argument("--threshold", type=float, default=0.60, help="Score threshold defining behavior emergence")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    vec_env = VectorizedSocialDeductionEnv(
        num_envs=args.num_envs,
        curriculum_level=args.start_level,
        seed=args.seed,
    )

    trainer = SRPOTrainer(
        obs_dim=vec_env.obs_dim,
        num_actions=vec_env.num_actions,
        lr=args.lr,
        rqe_tau=args.rqe_tau,
        risk_beta=args.risk_beta,
    )

    tracker = EmergenceTracker(out_dir=args.out_dir)
    obs, masks = vec_env.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32)
    masks_t = torch.tensor(masks, dtype=torch.bool)

    T, B, N = args.rollout_steps, args.num_envs, vec_env.max_agents
    current_level = args.start_level
    start_time = time.perf_counter()

    for update in range(1, args.total_updates + 1):
        if args.curriculum:
            target_level = min(3, 1 + (3 * (update - 1)) // args.total_updates)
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
        completed_metrics = []

        for t in range(T):
            b_obs[t] = obs_t
            b_masks[t] = masks_t

            actions, logprobs, _, values = trainer.act(obs_t, masks_t)
            b_actions[t] = actions
            b_logprobs[t] = logprobs
            b_values[t] = values

            next_obs, next_masks, rewards, dones, active, ep_metrics = vec_env.step(actions.numpy())
            completed_metrics.extend(ep_metrics)

            b_rewards[t] = torch.tensor(rewards, dtype=torch.float32)
            b_dones[t] = torch.tensor(dones, dtype=torch.bool)
            b_active[t] = torch.tensor(active, dtype=torch.bool)

            obs_t = torch.tensor(next_obs, dtype=torch.float32)
            masks_t = torch.tensor(next_masks, dtype=torch.bool)

        with torch.no_grad():
            next_value = trainer.model.get_value(obs_t)

        train_stats = trainer.update({
            "obs": b_obs,
            "masks": b_masks,
            "actions": b_actions,
            "logprobs": b_logprobs,
            "rewards": b_rewards,
            "dones": b_dones,
            "values": b_values,
            "active": b_active,
            "next_value": next_value,
        })

        global_step = update * T * B
        tracker.log_batch(global_step, current_level, completed_metrics, train_stats)

        if update % args.log_interval == 0 or update == 1:
            elapsed = time.perf_counter() - start_time
            last = tracker.records[-1] if tracker.records else {}
            print(
                f"[SRPO] Upd {update:3d}/{args.total_updates} | Lvl {current_level} | "
                f"Deception: {last.get('deception_score', 0):.2f} (Idx {last.get('comm_deception_index', 0):.2f}) | "
                f"Detection: {last.get('detection_score', 0):.2f} (Det {last.get('detection_rate', 0):.2f}, FPR {last.get('false_positive_rate', 0):.2f}) | "
                f"{elapsed:.1f}s"
            )

    df = tracker.summarize_emergence(threshold=args.threshold)
    tracker.plot_emergence(df, out_path=os.path.join(args.out_dir, "deception_vs_detection.png"))
    torch.save(trainer.model.state_dict(), os.path.join(args.out_dir, "srpo_policy.pt"))


if __name__ == "__main__":
    main()