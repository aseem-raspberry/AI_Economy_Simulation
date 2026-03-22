#!/usr/bin/env python3
"""
main.py — CLI entry point for the Monte Carlo AI-Economy Simulation.
===================================================================

Usage
-----
    python main.py                            # baseline run (10k paths)
    python main.py --paths 50000 --seed 123   # custom paths & seed
    python main.py --sobol                    # include Sobol sensitivity
    python main.py --sobol-n 128              # higher Sobol resolution

All plots are written to the 'plots/' sub-directory.
"""

import argparse
import time

from simulation import SimulationConfig, run_simulation, print_summary
from analysis import plot_fan_charts, plot_terminal_distributions, run_sobol_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monte Carlo AI-Economy Co-Evolution Simulation"
    )
    parser.add_argument("--paths", type=int, default=10_000,
                        help="Number of Monte Carlo paths (default: 10,000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed (default: 42)")
    parser.add_argument("--periods", type=int, default=10,
                        help="Number of 6-month periods (default: 10)")
    parser.add_argument("--sobol", action="store_true",
                        help="Run Sobol sensitivity analysis")
    parser.add_argument("--sobol-n", type=int, default=64,
                        help="Sobol N parameter (default: 64)")
    parser.add_argument("--out-dir", type=str, default="plots",
                        help="Output directory for plots (default: plots)")
    args = parser.parse_args()

    # ── Baseline simulation ──────────────────────────────────────────────
    config = SimulationConfig(
        n_paths=args.paths,
        seed=args.seed,
        n_periods=args.periods,
    )

    print(f"\n▶ Running baseline simulation ({config.n_paths:,} paths, "
          f"{config.n_periods} periods, seed={config.seed}) …")
    t0 = time.perf_counter()
    results = run_simulation(config)
    elapsed = time.perf_counter() - t0
    print(f"  Done in {elapsed:.2f}s\n")

    # ── Summary statistics ───────────────────────────────────────────────
    print_summary(results)

    # ── Plots ────────────────────────────────────────────────────────────
    print("\n▶ Generating fan charts …")
    plot_fan_charts(results, out_dir=args.out_dir)

    print("\n▶ Generating terminal distributions …")
    plot_terminal_distributions(results, out_dir=args.out_dir)

    # ── Sobol sensitivity (optional) ─────────────────────────────────────
    if args.sobol:
        print(f"\n▶ Running Sobol sensitivity analysis (N={args.sobol_n}) …")
        t0 = time.perf_counter()
        run_sobol_analysis(
            base_config=config,
            n_sobol=args.sobol_n,
            out_dir=args.out_dir,
        )
        elapsed = time.perf_counter() - t0
        print(f"  Sobol analysis completed in {elapsed:.1f}s")

    print("\n✅ All done. Plots are in '{}/'\n".format(args.out_dir))


if __name__ == "__main__":
    main()
