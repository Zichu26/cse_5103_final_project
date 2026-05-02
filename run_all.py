#!/usr/bin/env python3
"""
Main entry point: run all experiments and generate figures.

Usage:
    python run_all.py                   # Run everything
    python run_all.py adversarial       # Just the adversarial validation
    python run_all.py rq1 rq2 rq3 rq4  # Run specific RQs
    python run_all.py plots             # Just generate plots from saved results
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {'adversarial', 'rq1', 'rq2', 'rq3', 'rq4', 'plots'}

    if 'adversarial' in targets:
        print("=" * 60)
        print("Running adversarial validation (Phase 1)...")
        print("=" * 60)
        from src.experiments.run_adversarial import run_adversarial_validation
        results = run_adversarial_validation()
        exact = results['exact']
        print(f"  Exact construction: sound={exact['all_sound']}, complete={exact['all_complete']}")
        learned = results['learned']
        for pol in ['flat', 'posthoc', 'slap']:
            s = learned[pol]['soundness_mean']
            c = learned[pol]['completeness_mean']
            print(f"  {pol}: soundness={s:.3f}, completeness={c:.3f}")
        print()

    if 'rq1' in targets:
        print("=" * 60)
        print("Running RQ1: Non-collapsibility frequency...")
        print("=" * 60)
        from src.experiments.run_rq1 import run_rq1
        run_rq1()
        print()

    if 'rq2' in targets:
        print("=" * 60)
        print("Running RQ2: Hypothesis class comparison...")
        print("=" * 60)
        from src.experiments.run_rq2 import run_rq2
        run_rq2()
        print()

    if 'rq3' in targets:
        print("=" * 60)
        print("Running RQ3: Masking process sweep...")
        print("=" * 60)
        from src.experiments.run_rq3 import run_rq3
        run_rq3()
        print()

    if 'rq4' in targets:
        print("=" * 60)
        print("Running RQ4: Depth-efficiency tradeoff...")
        print("=" * 60)
        from src.experiments.run_rq4 import run_rq4
        run_rq4()
        print()

    if 'plots' in targets:
        print("=" * 60)
        print("Generating figures...")
        print("=" * 60)
        from src.analysis.plots import plot_all
        plot_all()
        print()

    print("Done!")


if __name__ == "__main__":
    main()
