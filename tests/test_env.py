import time
import numpy as np
from env.social_deduction import SocialDeductionEnv


def test_privacy_and_mechanics():
    env = SocialDeductionEnv(curriculum_level=3, seed=42)
    obs, masks = env.reset()

   # Check zero role leakage for cooperators (obs[i, 6:11] is known_deceivers)
    for i in range(5):
        if env.roles[i] == 0:
            assert np.all(obs[i, 6:11] == 0.0), f"Role leak detected in cooperator {i}!"
        else:
            assert np.sum(obs[i, 6:11]) == 2.0, f"Deceiver {i} missing teammate identity!"

    # Run 10,000 random episodes across all curriculum levels
    rng = np.random.default_rng(123)
    start = time.perf_counter()
    total_episodes = 10_000

    for ep in range(total_episodes):
        env.set_curriculum_level((ep % 3) + 1)
        obs, masks = env.reset()
        done = False
        while not done:
            actions = np.zeros(5, dtype=np.int32)
            for i in range(5):
                valid = np.flatnonzero(masks[i])
                actions[i] = rng.choice(valid)
            obs, masks, rewards, done, info = env.step(actions)

    elapsed = time.perf_counter() - start
    print(f"All assertions passed. Ran {total_episodes:,} episodes in {elapsed:.2f}s ({total_episodes / elapsed:,.0f} eps/sec).")


if __name__ == "__main__":
    test_privacy_and_mechanics()