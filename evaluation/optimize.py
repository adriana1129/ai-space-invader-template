import csv
import json
import os
import time
from typing import List, Tuple

import numpy as np
from evaluation.evaluate import run_episode

# Search space bounds for [danger_distance, danger_height, shoot_distance]
BOUNDS = np.array([
    [0.5, 3.0],  # danger_distance
    [1.0, 5.0],  # danger_height
    [0.2, 1.5]   # shoot_distance
], dtype=float)

DEFAULT_PARAMS = np.array([1.5, 3.0, 0.5], dtype=float)


def evaluate_fitness(individual: np.ndarray, tuning_seeds: List[int]) -> float:
    """Computes mean final_score across all optimization (tuning) seeds."""
    scores = [
        run_episode("heuristic", game_seed=seed, params=tuple(individual))["final_score"]
        for seed in tuning_seeds
    ]
    return float(np.mean(scores))


def run_genetic_algorithm(
    pop_size: int = 16,
    generations: int = 15,
    mutation_prob: float = 0.2,
    tournament_size: int = 3,
    tuning_seeds: List[int] = list(range(1, 6)),
    ga_seed: int = 42
) -> Tuple[np.ndarray, float, List[dict]]:
    """
    Optimizes HeuristicAgent parameters using a real-coded Genetic Algorithm
    with tournament selection, arithmetic blend crossover, Gaussian mutation, and elitism.
    """
    rng = np.random.default_rng(ga_seed)
    num_genes = len(BOUNDS)

    # Initialize population within bounds and seed index 0 with default parameters
    population = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], size=(pop_size, num_genes))
    population[0] = DEFAULT_PARAMS.copy()

    history = []
    best_overall_ind = DEFAULT_PARAMS.copy()
    best_overall_fit = -np.inf

    for gen in range(generations):
        t0 = time.time()
        fitness = np.array([evaluate_fitness(ind, tuning_seeds) for ind in population])

        gen_best_idx = int(np.argmax(fitness))
        gen_best_fit = float(fitness[gen_best_idx])
        gen_mean_fit = float(np.mean(fitness))
        gen_std_fit = float(np.std(fitness))

        if gen_best_fit > best_overall_fit:
            best_overall_fit = gen_best_fit
            best_overall_ind = population[gen_best_idx].copy()

        elapsed = time.time() - t0
        history.append({
            "generation": gen + 1,
            "best_fitness": round(gen_best_fit, 2),
            "mean_fitness": round(gen_mean_fit, 2),
            "std_fitness": round(gen_std_fit, 2),
            "best_danger_distance": round(float(best_overall_ind[0]), 4),
            "best_danger_height": round(float(best_overall_ind[1]), 4),
            "best_shoot_distance": round(float(best_overall_ind[2]), 4),
            "elapsed_sec": round(elapsed, 2)
        })

        print(
            f"Gen {gen + 1:02d}/{generations:02d} | "
            f"Best: {gen_best_fit:6.1f} | Mean: {gen_mean_fit:6.1f} ± {gen_std_fit:5.1f} | "
            f"Params: {np.round(best_overall_ind, 3)} ({elapsed:.1f}s)"
        )

        # Elitism: preserve the best individual of the current generation
        next_population = [population[gen_best_idx].copy()]

        while len(next_population) < pop_size:
            # Tournament selection for two parents
            idx1 = rng.choice(pop_size, size=tournament_size, replace=False)
            parent1 = population[idx1[np.argmax(fitness[idx1])]]

            idx2 = rng.choice(pop_size, size=tournament_size, replace=False)
            parent2 = population[idx2[np.argmax(fitness[idx2])]]

            # Arithmetic (blend) crossover
            alpha = rng.uniform(0.0, 1.0, size=num_genes)
            child = alpha * parent1 + (1.0 - alpha) * parent2

            # Per-gene Gaussian mutation with boundary clipping
            for g in range(num_genes):
                if rng.random() < mutation_prob:
                    gene_span = BOUNDS[g, 1] - BOUNDS[g, 0]
                    child[g] += rng.normal(0.0, 0.15 * gene_span)

            child = np.clip(child, BOUNDS[:, 0], BOUNDS[:, 1])
            next_population.append(child)

        population = np.array(next_population)

    return best_overall_ind, best_overall_fit, history


def evaluate_all_agents(
    best_params: Tuple[float, float, float],
    test_seeds: List[int],
    ga_seed: int
) -> List[dict]:
    """Evaluates all baseline and heuristic configurations on unseen test seeds."""
    configurations = [
        ("random", "Random Agent", (0.0, 0.0, 0.0)),
        ("simple", "Simple Agent", (0.0, 0.0, 0.0)),
        ("heuristic", "Heuristic (Default)", tuple(DEFAULT_PARAMS)),
        ("heuristic", "Heuristic (GA-Optimized)", best_params),
    ]

    results = []
    for agent_type, label, params in configurations:
        print(f"Evaluating {label} across {len(test_seeds)} test seeds...")
        for seed in test_seeds:
            row = run_episode(
                agent_type=agent_type,
                game_seed=seed,
                agent_seed=seed,
                params=params
            )
            row["agent_label"] = label
            row["ga_seed"] = ga_seed if "GA" in label else None
            results.append(row)

    return results


if __name__ == "__main__":
    os.makedirs("results/figures", exist_ok=True)

    GA_SEED = 42
    POP_SIZE = 16
    GENERATIONS = 15
    MUTATION_PROB = 0.2
    TUNING_SEEDS = list(range(1, 6))       # Seeds 1-5 used strictly for GA optimization
    TEST_SEEDS = list(range(101, 121))     # Unseen seeds 101-120 for final evaluation

    print("Starting Genetic Algorithm optimization...")
    best_ind, best_fit, ga_history = run_genetic_algorithm(
        pop_size=POP_SIZE,
        generations=GENERATIONS,
        mutation_prob=MUTATION_PROB,
        tuning_seeds=TUNING_SEEDS,
        ga_seed=GA_SEED
    )
    best_params = tuple(float(x) for x in np.round(best_ind, 4))

    # Save GA history
    with open("results/ga_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ga_history[0].keys())
        writer.writeheader()
        writer.writerows(ga_history)

    # Save best parameters and experimental metadata
    metadata = {
        "ga_seed": GA_SEED,
        "population_size": POP_SIZE,
        "generations": GENERATIONS,
        "mutation_probability": MUTATION_PROB,
        "tuning_seeds": TUNING_SEEDS,
        "test_seeds": TEST_SEEDS,
        "best_tuning_mean_score": round(best_fit, 2),
        "best_params": {
            "danger_distance": best_params[0],
            "danger_height": best_params[1],
            "shoot_distance": best_params[2]
        }
    }
    with open("results/best_params.json", "w") as f:
        json.dump(metadata, f, indent=4)

    # Evaluate on unseen test seeds
    final_results = evaluate_all_agents(best_params, TEST_SEEDS, GA_SEED)
    with open("results/results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=final_results[0].keys())
        writer.writeheader()
        writer.writerows(final_results)

    print("\nDone! Saved results/ga_history.csv, results/best_params.json, and results/results.csv.")
