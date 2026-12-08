import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    df = pd.read_csv("results/results.csv")
    ga_df = pd.read_csv("results/ga_history.csv")

    agent_order = [
        "Random Agent",
        "Simple Agent",
        "Heuristic (Default)",
        "Heuristic (GA-Optimized)"
    ]

    summary = df.groupby("agent_label").agg(
        score_mean=("final_score", "mean"),
        score_std=("final_score", "std"),
        waves_mean=("waves_cleared", "mean"),
        waves_std=("waves_cleared", "std"),
        lives_mean=("lives_lost", "mean"),
        lives_std=("lives_lost", "std"),
        steps_mean=("steps", "mean"),
        steps_std=("steps", "std"),
    ).reindex(agent_order)

    # Print Markdown table ready for README.md
    print("\n=== MARKDOWN RESULTS TABLE (Test Seeds 101-120) ===")
    print("| Agent | Final Score (Mean ± SD) | Waves Cleared (Mean ± SD) | Lives Lost (Mean ± SD) | Survival Steps (Mean ± SD) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for label, row in summary.iterrows():
        print(
            f"| {label} | "
            f"{row['score_mean']:.1f} ± {row['score_std']:.1f} | "
            f"{row['waves_mean']:.2f} ± {row['waves_std']:.2f} | "
            f"{row['lives_mean']:.2f} ± {row['lives_std']:.2f} | "
            f"{row['steps_mean']:.0f} ± {row['steps_std']:.0f} |"
        )

    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    palette = ["#8c8c8c", "#4e79a7", "#f28e2b", "#59a14f"]

    # 1. Final Score Comparison with Error Bars (Standard Deviation)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        agent_order,
        summary["score_mean"],
        yerr=summary["score_std"],
        capsize=6,
        color=palette,
        edgecolor="black",
        alpha=0.9
    )
    ax.set_ylabel("Final Score")
    ax.set_title("Agent Final Score on Unseen Test Seeds (Mean ± SD)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("results/figures/score_comparison.png")
    plt.close()

    # 2. Waves Cleared & Survival Duration (Complementing Lives Lost)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.bar(
        agent_order,
        summary["waves_mean"],
        yerr=summary["waves_std"],
        capsize=5,
        color=palette,
        edgecolor="black",
        alpha=0.9
    )
    ax1.set_ylabel("Waves Cleared")
    ax1.set_title("Waves Cleared (Mean ± SD)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    ax1.tick_params(axis="x", rotation=20)

    ax2.bar(
        agent_order,
        summary["steps_mean"],
        yerr=summary["steps_std"],
        capsize=5,
        color=palette,
        edgecolor="black",
        alpha=0.9
    )
    ax2.set_ylabel("Survival Duration (Steps)")
    ax2.set_title("Episode Survival Duration (Mean ± SD)")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig("results/figures/waves_and_survival.png")
    plt.close()

    # 3. Genetic Algorithm Learning Curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        ga_df["generation"],
        ga_df["best_fitness"],
        marker="o",
        linewidth=2,
        color="#59a14f",
        label="Best Fitness (Elitist)"
    )
    ax.plot(
        ga_df["generation"],
        ga_df["mean_fitness"],
        marker="s",
        linestyle="--",
        color="#4e79a7",
        label="Population Mean Fitness"
    )
    ax.fill_between(
        ga_df["generation"],
        ga_df["mean_fitness"] - ga_df["std_fitness"],
        ga_df["mean_fitness"] + ga_df["std_fitness"],
        color="#4e79a7",
        alpha=0.15,
        label="Population ±1 SD"
    )
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean Score on Tuning Seeds (1–5)")
    ax.set_title("Genetic Algorithm Optimization Curve")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/figures/ga_learning_curve.png")
    plt.close()

    # 4. Diagnostic Plot: Score Distribution & Seed-by-Seed Stability
    fig, ax = plt.subplots(figsize=(8, 5))
    score_distributions = [
        df[df["agent_label"] == label]["final_score"].values for label in agent_order
    ]
    bp = ax.boxplot(score_distributions, tick_labels=agent_order, patch_artist=True)
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel("Final Score")
    ax.set_title("Score Spread and Outliers Across 20 Unseen Test Seeds")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("results/figures/diagnostic_boxplot.png")
    plt.close()

    print("\nAll figures saved in results/figures/.")


if __name__ == "__main__":
    main()
