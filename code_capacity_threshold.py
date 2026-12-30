#!/usr/bin/env python3
"""
Code-capacity Monte Carlo study for nhongphuc/quantum-decoder.

Noise model:
    Each data qubit independently receives an X component with probability p
    and a Z component with probability p. X and Z components are sampled
    independently (so this is not the standard single-parameter depolarizing
    channel).

Run from the directory containing union_find_decoder.py:
    python code_capacity_threshold.py

For a more careful threshold estimate:
    python code_capacity_threshold.py --trials 5000 --distances 3 5 7 9 11

Requires:
    numpy, matplotlib
"""

import argparse
import csv
import time

import matplotlib.pyplot as plt
import numpy as np

from union_find_decoder import UnionFindDecoder


def logical_failure(decoder, error_x, error_z):
    """Return whether the residual error has a nontrivial logical component."""
    syndrome_z = (decoder.H_Z @ error_x) & 1
    syndrome_x = (decoder.H_X @ error_z) & 1

    correction_x, correction_z = decoder.decode_pauli(syndrome_x, syndrome_z)

    residual_x = error_x ^ correction_x
    residual_z = error_z ^ correction_z

    # The residual must have zero syndrome; otherwise the decoder failed
    # to return a valid correction.
    if np.any((decoder.H_Z @ residual_x) & 1):
        raise RuntimeError("X residual has nonzero Z-check syndrome")
    if np.any((decoder.H_X @ residual_z) & 1):
        raise RuntimeError("Z residual has nonzero X-check syndrome")

    # A zero-syndrome residual is a logical failure if it anticommutes
    # with the corresponding opposite-type logical operator.
    fail_x = int(np.dot(residual_x, decoder.logical_z) & 1)
    fail_z = int(np.dot(residual_z, decoder.logical_x) & 1)
    return bool(fail_x or fail_z)


def run_distance(distance, probabilities, trials, rng):
    decoder = UnionFindDecoder(distance)
    n = decoder.n_physical_qubits
    rates = []
    errors = []

    for p in probabilities:
        failures = 0
        for _ in range(trials):
            error_x = (rng.random(n) < p).astype(np.uint8)
            error_z = (rng.random(n) < p).astype(np.uint8)
            failures += logical_failure(decoder, error_x, error_z)

        rate = failures / trials
        # Binomial standard error, useful as a quick visual uncertainty estimate.
        standard_error = np.sqrt(rate * (1.0 - rate) / trials)
        rates.append(rate)
        errors.append(standard_error)

        print(
            f"d={distance:2d}, p={p:.3f}: "
            f"P_L={rate:.5f} +/- {standard_error:.5f} "
            f"({failures}/{trials})"
        )

    return np.asarray(rates), np.asarray(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", nargs="+", type=int,
                        default=[3, 5, 7, 9],
                        help="odd code distances (default: 3 5 7 9)")
    parser.add_argument("--trials", type=int, default=1000,
                        help="Monte Carlo samples per p and distance")
    parser.add_argument("--p-min", type=float, default=0.02)
    parser.add_argument("--p-max", type=float, default=0.16)
    parser.add_argument("--p-step", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", default="union_find_code_capacity.png")
    parser.add_argument("--csv", default="union_find_code_capacity.csv")
    args = parser.parse_args()

    if args.trials <= 0:
        parser.error("--trials must be positive")
    if any(d < 3 or d % 2 == 0 for d in args.distances):
        parser.error("all distances must be odd integers >= 3")
    if not (0 <= args.p_min < args.p_max <= 1) or args.p_step <= 0:
        parser.error("require 0 <= p-min < p-max <= 1 and p-step > 0")

    probabilities = np.arange(
        args.p_min, args.p_max + 0.5 * args.p_step, args.p_step
    )
    rng = np.random.default_rng(args.seed)

    all_results = {}
    start = time.perf_counter()

    for distance in args.distances:
        rates, errors = run_distance(
            distance, probabilities, args.trials, rng
        )
        all_results[distance] = (rates, errors)

    elapsed = time.perf_counter() - start
    print(f"\nSimulation completed in {elapsed:.1f} seconds.")

    # Save numerical data as well as the figure for reproducibility.
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["distance", "physical_error_probability",
                         "logical_failure_rate", "binomial_standard_error",
                         "trials"])
        for distance, (rates, errors) in all_results.items():
            for p, rate, error in zip(probabilities, rates, errors):
                writer.writerow([distance, p, rate, error, args.trials])

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for distance, (rates, errors) in all_results.items():
        ax.errorbar(
            probabilities, rates, yerr=errors,
            marker="o", markersize=4, capsize=2, linewidth=1.4,
            label=f"d = {distance}"
        )

    ax.plot([probabilities[0], probabilities[-1]],
            [0.5, 0.5], linestyle=":", linewidth=1, color="0.5")
    ax.set_xlabel("Physical X / Z component error probability, p")
    ax.set_ylabel("Logical failure probability, $P_L$")
    ax.set_title("Union-Find decoder: code-capacity noise")
    ax.set_xlim(probabilities[0], probabilities[-1])
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(title="Code distance")
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)
    print(f"Plot saved to: {args.output}")
    print(f"Data saved to: {args.csv}")


if __name__ == "__main__":
    main()
