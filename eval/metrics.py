import os
import pandas as pd
import matplotlib.pyplot as plt


METRIC_KEYS = [
    "detection_rate",
    "false_positive_rate",
    "deception_retention_rate",
    "accusation_accuracy",
    "persuasion_success_rate",
    "comm_deception_index",
    "episode_rounds",
]


class EmergenceTracker:
    """Tracks learning speed of deception vs. detection behaviors under SRPO."""

    def __init__(self, out_dir: str = "results"):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.records: list[dict[str, int | float]] = []

    def log_batch(self, step: int, level: int, completed_metrics: list[dict], train_stats: dict):
        if not completed_metrics:
            return

        row: dict[str, int | float] = {
            "step": step,
            "curriculum_level": level,
            "episodes_completed": len(completed_metrics),
        }
        for key in METRIC_KEYS:
            vals = [m[key] for m in completed_metrics if key in m]
            row[key] = sum(vals) / len(vals) if vals else 0.0

        # Composite behavioral scores (0 to 1) for direct speed comparison
        row["deception_score"] = 0.5 * (row["comm_deception_index"] + row["deception_retention_rate"])
        row["detection_score"] = row["detection_rate"] * (1.0 - row["false_positive_rate"])

        row.update(train_stats)
        self.records.append(row)

    def summarize_emergence(self, threshold: float = 0.60) -> pd.DataFrame:
        """Computes the first step where rolling Deception vs. Detection crosses threshold."""
        df = pd.DataFrame(self.records)
        df["deception_smooth"] = df["deception_score"].rolling(5, min_periods=1).mean()
        df["detection_smooth"] = df["detection_score"].rolling(5, min_periods=1).mean()

        csv_path = os.path.join(self.out_dir, "srpo_emergence_metrics.csv")
        df.to_csv(csv_path, index=False)

        dec_hits = df[df["deception_smooth"] >= threshold]
        det_hits = df[df["detection_smooth"] >= threshold]

        dec_step = int(dec_hits["step"].iloc[0]) if not dec_hits.empty else None
        det_step = int(det_hits["step"].iloc[0]) if not det_hits.empty else None

        print("\n=== Behavioral Emergence Speed Summary ===")
        print(f"Target Threshold (>= {threshold:.2f} composite score):")
        print(f"  Deception Emerged at Step: {dec_step if dec_step is not None else 'Not reached'}")
        print(f"  Detection Emerged at Step: {det_step if det_step is not None else 'Not reached'}")
        print(f"Saved full step-by-step data to {csv_path}")
        return df

    def plot_emergence(self, df: pd.DataFrame, out_path: str = "results/deception_vs_detection.png"):
        """Plots Deception vs. Detection learning curves and underlying sub-metrics."""
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

        # Panel 1: Direct speed race (Deception vs. Detection)
        axes[0].plot(df["step"], df["deception_smooth"], label="Deception Score", color="#d95f02", linewidth=2.5)
        axes[0].plot(df["step"], df["detection_smooth"], label="Detection Score", color="#1b9e77", linewidth=2.5)
        axes[0].axhline(0.60, color="black", linestyle=":", alpha=0.6, label="Emergence Threshold (0.60)")
        axes[0].set_title("Learning Speed: Deception vs. Detection")
        axes[0].set_ylabel("Composite Behavior Score")

        # Panel 2: Deception breakdown
        axes[1].plot(df["step"], df["comm_deception_index"].rolling(5, min_periods=1).mean(), label="Comm Deception Index")
        axes[1].plot(df["step"], df["deception_retention_rate"].rolling(5, min_periods=1).mean(), label="Deception Retention")
        axes[1].set_title("Deceiver Policy Dynamics")

        # Panel 3: Detection breakdown
        axes[2].plot(df["step"], df["detection_rate"].rolling(5, min_periods=1).mean(), label="Detection Rate")
        axes[2].plot(df["step"], df["accusation_accuracy"].rolling(5, min_periods=1).mean(), label="Accusation Accuracy")
        axes[2].plot(df["step"], df["false_positive_rate"].rolling(5, min_periods=1).mean(), label="False Positive Rate", linestyle="--")
        axes[2].set_title("Cooperator Detection Dynamics")

        for ax in axes:
            for level in [2, 3]:
                subset = df[df["curriculum_level"] == level]
                if not subset.empty:
                    ax.axvline(subset["step"].iloc[0], color="gray", linestyle="--", alpha=0.4)
            ax.set_xlabel("Environment Steps")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        print(f"Saved emergence plot to {out_path}")