"""
Analysis plots for the presentation.

Required figures:
1. Completeness vs. depth — one line per hypothesis class, faceted by masking (RQ2 + RQ4)
2. Error rate vs. sample size — log-x (Thm 8.6 validation)
3. Soundness comparison: Flat vs PostHoc vs SLAP — bar chart per masking regime (RQ3)
4. Adversarial construction sanity plot — headline result
"""

from __future__ import annotations
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = {
    'flat': '#2196F3',
    'posthoc': '#FF9800',
    'posthoc_d2': '#FF9800',
    'slap': '#4CAF50',
    'slap_d2': '#4CAF50',
    'monotone_conjunction': '#2196F3',
    'monotone_disjunction': '#9C27B0',
    'halfspace': '#FF5722',
    'decision_list': '#009688',
}


def plot_completeness_vs_depth(results_path: str, output_path: str):
    """
    Figure 1: Completeness vs depth for RQ4.
    One line per dataset, x = depth, y = completeness.
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax_idx, ds_name in enumerate(['adult', 'mushroom']):
        ax = axes[ax_idx]
        ds_results = [r for r in results if r['dataset'] == ds_name]

        # Group by sample size, plot completeness vs depth
        sample_sizes = sorted(set(r['n_train'] for r in ds_results))

        for m in sample_sizes:
            m_results = [r for r in ds_results if r['n_train'] == m]
            m_results.sort(key=lambda r: r['depth'])
            depths = [r['depth'] for r in m_results]
            comp = [r['completeness_mean'] for r in m_results]
            ci = [r['completeness_ci95'] for r in m_results]
            ax.errorbar(depths, comp, yerr=ci, marker='o', label=f'm={m}', capsize=3)

        ax.set_xlabel('Policy Depth (d)')
        ax.set_ylabel('Completeness Rate')
        ax.set_title(f'{ds_name.capitalize()} Dataset')
        ax.set_xticks([1, 2, 3])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('RQ4: Completeness vs. Policy Depth', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_error_vs_sample_size(results_path: str, output_path: str):
    """
    Figure 2: Error rate (1 - soundness) vs sample size, log-x.
    Validates Thm 8.6: error drops polynomially per layer.
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax_idx, ds_name in enumerate(['adult', 'mushroom']):
        ax = axes[ax_idx]
        ds_results = [r for r in results if r['dataset'] == ds_name]

        for depth in [1, 2, 3]:
            d_results = [r for r in ds_results if r['depth'] == depth]
            d_results.sort(key=lambda r: r['n_train'])
            ms = [r['n_train'] for r in d_results]
            errors = [1.0 - r['soundness_mean'] for r in d_results]
            ax.plot(ms, errors, marker='s', label=f'd={depth}')

        ax.set_xlabel('Sample Size (m)')
        ax.set_ylabel('Error Rate (1 - Soundness)')
        ax.set_title(f'{ds_name.capitalize()} Dataset')
        ax.set_xscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle('RQ4: Error Rate vs. Sample Size (Thm 8.6)', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_soundness_comparison(results_path: str, output_path: str):
    """
    Figure 3: Soundness comparison — Flat vs PostHoc vs SLAP.
    Bar chart per masking regime.
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, ds_name in enumerate(['adult', 'mushroom']):
        ax = axes[ax_idx]
        ds_results = [r for r in results if r['dataset'] == ds_name]

        masking_types = sorted(set(r['masking'] for r in ds_results))
        policies = ['flat', 'posthoc_d2', 'slap_d2']
        policy_labels = ['Flat', 'PostHoc(d=2)', 'SLAP(d=2)']

        x = np.arange(len(masking_types))
        width = 0.25

        for i, (pol, pol_label) in enumerate(zip(policies, policy_labels)):
            vals = []
            errs = []
            for mask in masking_types:
                r = next((r for r in ds_results if r['masking'] == mask and r['policy'] == pol), None)
                if r:
                    vals.append(r['soundness_mean'])
                    errs.append(r['soundness_ci95'])
                else:
                    vals.append(0)
                    errs.append(0)

            ax.bar(x + i * width, vals, width, yerr=errs, label=pol_label,
                   color=COLORS.get(pol, '#999'), capsize=3)

        ax.set_xlabel('Masking Process')
        ax.set_ylabel('Soundness Rate')
        ax.set_title(f'{ds_name.capitalize()} Dataset')
        ax.set_xticks(x + width)
        ax.set_xticklabels(masking_types, rotation=20, fontsize=8)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('RQ3: Soundness — Flat vs PostHoc vs SLAP (Thm 8.5)', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_adversarial_sanity(results_path: str, output_path: str):
    """
    Figure 4: Adversarial construction sanity plot.
    Shows: flat fails, SLAP succeeds on Thm 8.4 data.
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    learned = results.get('learned', {})

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    policies = ['flat', 'posthoc', 'slap']
    labels = ['Flat', 'PostHoc(d=2)', 'SLAP(d=2)']
    colors = [COLORS['flat'], COLORS['posthoc'], COLORS['slap']]

    # Soundness
    ax = axes[0]
    sound_vals = [learned.get(p, {}).get('soundness_mean', 0) for p in policies]
    bars = ax.bar(labels, sound_vals, color=colors)
    ax.set_ylabel('Soundness Rate')
    ax.set_title('Soundness on Thm 8.4 Data')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    for bar, val in zip(bars, sound_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)

    # Completeness
    ax = axes[1]
    comp_vals = [learned.get(p, {}).get('completeness_mean', 0) for p in policies]
    bars = ax.bar(labels, comp_vals, color=colors)
    ax.set_ylabel('Completeness Rate')
    ax.set_title('Completeness on Thm 8.4 Data')
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    for bar, val in zip(bars, comp_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)

    fig.suptitle('Theorem 8.4 Validation: Flat Fails, SLAP Succeeds', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_rq2_delta_completeness(results_path: str, output_path: str):
    """
    RQ2: Delta-completeness by hypothesis class.
    Bar chart showing the completeness gain from chaining for each class.
    """
    with open(results_path, 'r') as f:
        results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax_idx, ds_name in enumerate(['adult', 'mushroom']):
        ax = axes[ax_idx]
        ds_results = [r for r in results if r['dataset'] == ds_name]

        learners = [r['learner'] for r in ds_results]
        deltas = [r['delta_completeness_mean'] for r in ds_results]
        cis = [r['delta_completeness_ci95'] for r in ds_results]
        colors_list = [COLORS.get(l, '#999') for l in learners]

        bars = ax.bar(range(len(learners)), deltas, yerr=cis, color=colors_list, capsize=3)
        ax.set_xticks(range(len(learners)))
        ax.set_xticklabels([l.replace('_', '\n') for l in learners], fontsize=8)
        ax.set_ylabel('Delta Completeness (SLAP - Flat)')
        ax.set_title(f'{ds_name.capitalize()} Dataset')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('RQ2: Which Hypothesis Class Benefits Most from Chaining?', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_all(results_dir: str = "results", output_dir: str = "results/figures"):
    """Generate all figures from saved experiment results."""
    os.makedirs(output_dir, exist_ok=True)

    # Figure 1 + 2: from RQ4 results
    rq4_path = os.path.join(results_dir, 'rq4', 'rq4_results.json')
    if os.path.exists(rq4_path):
        plot_completeness_vs_depth(rq4_path, os.path.join(output_dir, 'fig1_completeness_vs_depth.png'))
        plot_error_vs_sample_size(rq4_path, os.path.join(output_dir, 'fig2_error_vs_sample_size.png'))

    # Figure 3: from RQ3 results
    rq3_path = os.path.join(results_dir, 'rq3', 'rq3_results.json')
    if os.path.exists(rq3_path):
        plot_soundness_comparison(rq3_path, os.path.join(output_dir, 'fig3_soundness_comparison.png'))

    # Figure 4: from adversarial results
    adv_path = os.path.join(results_dir, 'adversarial', 'adversarial_results.json')
    if os.path.exists(adv_path):
        plot_adversarial_sanity(adv_path, os.path.join(output_dir, 'fig4_adversarial_sanity.png'))

    # RQ2 plot
    rq2_path = os.path.join(results_dir, 'rq2', 'rq2_results.json')
    if os.path.exists(rq2_path):
        plot_rq2_delta_completeness(rq2_path, os.path.join(output_dir, 'fig5_rq2_delta_completeness.png'))

    print("All figures generated.")
