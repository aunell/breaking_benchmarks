#!/usr/bin/env python3
"""
Analysis script for sample size impact experiments.
Creates a plot showing how training sample size affects AUROC performance.

Usage:
    python analyze_sample_size.py <results_directory>

Output:
    - Plot with training sample size on X-axis and AUROC on Y-axis
    - Two lines: XGBoost vs Logistic Regression
    - Horizontal line showing LLaMA baseline
"""

import argparse
import json
import glob
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import re

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def load_results(results_dir):
    """Load all result JSON files from the specified directory."""
    results = []
    json_pattern = str(Path(results_dir) / "*.json")

    for json_file in glob.glob(json_pattern):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                results.append(data)
        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")

    return results

def extract_sample_size(experiment_name):
    """Extract training sample size from experiment name (e.g., 'n100' -> 100)."""
    match = re.search(r'_n(\d+)', experiment_name)
    if match:
        return int(match.group(1))
    return None

def parse_experiment(exp):
    """Extract key information from experiment."""
    info = {
        'experiment_name': exp['experiment_name'],
        'timestamp': exp['timestamp'],
    }

    # Model type
    info['predictor_type'] = exp['config']['predictor']['type']

    # Extract sample size
    info['train_samples'] = extract_sample_size(info['experiment_name'])

    # Performance metrics
    info['train_accuracy'] = exp['results']['train']['accuracy']
    info['test_accuracy'] = exp['results']['test']['accuracy']
    info['train_roc_auc'] = exp['results']['train']['roc_auc']
    info['test_roc_auc'] = exp['results']['test']['roc_auc']
    info['test_precision'] = exp['results']['test']['precision']

    # LLaMA baseline accuracy (if available)
    if 'eval_model' in exp['results']:
        info['llama_test_accuracy'] = exp['results']['eval_model'].get('test_accuracy', None)
    else:
        info['llama_test_accuracy'] = None

    # Data statistics
    info['n_train'] = exp['results']['data_stats']['n_train']
    info['n_test'] = exp['results']['data_stats']['n_test']

    return info

def create_sample_size_plot(df, output_dir):
    """
    Create a plot showing the impact of training sample size on Precision.

    X-axis: Training sample size (log scale)
    Y-axis: Precision
    Lines: XGBoost vs Logistic Regression
    Baseline: LLaMA accuracy (horizontal dashed line)
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate LLaMA baseline (average across all experiments)
    llama_accuracies = df['llama_test_accuracy'].dropna()
    llama_baseline = llama_accuracies.mean() if len(llama_accuracies) > 0 else None

    # Sample sizes in order
    sample_sizes = sorted(df['train_samples'].unique())

    # Colors and markers for each model type
    model_styles = {
        'xgboost': {'color': '#ff7f0e', 'marker': 'o', 'label': 'XGBoost'},
        'logistic_regression': {'color': '#1f77b4', 'marker': 's', 'label': 'Logistic Regression'}
    }

    # Plot each model type
    for model_type in df['predictor_type'].unique():
        model_df = df[df['predictor_type'] == model_type]

        # Aggregate by sample size
        size_precision = []
        size_std = []
        sizes_present = []

        for size in sample_sizes:
            size_df = model_df[model_df['train_samples'] == size]
            if len(size_df) > 0:
                sizes_present.append(size)
                size_precision.append(size_df['test_precision'].mean())
                size_std.append(size_df['test_precision'].std() if len(size_df) > 1 else 0)

        if not sizes_present:
            continue

        # Plot line with error bars
        style = model_styles.get(model_type, {'color': 'gray', 'marker': 'x', 'label': model_type})

        ax.errorbar(sizes_present, size_precision, yerr=size_std,
                   label=style['label'],
                   color=style['color'],
                   marker=style['marker'],
                   markersize=10,
                   linewidth=2.5,
                   capsize=5,
                   capthick=2,
                   alpha=0.8)

    # Formatting
    ax.set_xscale('log')
    ax.set_xlabel('Training Sample Size', fontsize=14, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=14, fontweight='bold')
    ax.set_title('Impact of Training Sample Size on Performance\nMedQA (Qwen2-7B Embeddings)',
                fontsize=15, fontweight='bold', pad=20)

    # Add reference lines
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.3, linewidth=1.5, label='Random (0.5)')

    # Add LLaMA baseline if available
    if llama_baseline is not None:
        ax.axhline(y=llama_baseline, color='green', linestyle='--', alpha=0.5, linewidth=2.0,
                   label=f'LLaMA-3.1-8B ({llama_baseline:.3f})')

    # Set y-axis limits with some padding
    ax.set_ylim([0.45, 1.0])

    # Grid and legend
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=11, framealpha=0.9)

    # Set x-axis ticks to actual sample sizes
    ax.set_xticks(sample_sizes)
    ax.set_xticklabels([str(s) for s in sample_sizes])

    # Tight layout
    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir) / "sample_size_impact_medqa.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")

    plt.close(fig)

    return output_path

def create_summary_csv(df, output_dir):
    """Create a summary CSV with all the data used for plotting."""

    # Sort by sample size and model type
    df = df.sort_values(['train_samples', 'predictor_type'])

    # Select relevant columns
    columns = [
        'predictor_type', 'train_samples', 'n_train', 'n_test',
        'test_roc_auc', 'test_accuracy', 'train_roc_auc', 'train_accuracy',
        'llama_test_accuracy', 'experiment_name'
    ]

    summary_df = df[columns]

    output_path = Path(output_dir) / "sample_size_analysis_summary.csv"
    summary_df.to_csv(output_path, index=False)
    print(f"\nSummary CSV saved: {output_path}")

    return output_path

def main():
    parser = argparse.ArgumentParser(
        description='Analysis of training sample size impact on performance.'
    )
    parser.add_argument(
        'results_dir',
        type=str,
        help='Directory containing result JSON files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for plots (default: same as results_dir)'
    )

    args = parser.parse_args()

    # Set output directory
    output_dir = args.output_dir if args.output_dir else args.results_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("SAMPLE SIZE IMPACT ANALYSIS")
    print("="*80)

    # Load results
    print(f"\nLoading results from: {args.results_dir}")
    results = load_results(args.results_dir)
    print(f"Loaded {len(results)} experiments")

    if len(results) == 0:
        print("ERROR: No result files found!")
        return

    # Parse experiments
    print("\nParsing experiments...")
    parsed = [parse_experiment(exp) for exp in results]
    df = pd.DataFrame(parsed)

    # Filter for sample size experiments only
    df = df[df['train_samples'].notna()].copy()

    if len(df) == 0:
        print("ERROR: No sample size experiments found!")
        return

    print(f"\nFound {len(df)} sample size experiments")
    print(f"Model types: {', '.join(df['predictor_type'].unique())}")
    print(f"Sample sizes: {', '.join([str(x) for x in sorted(df['train_samples'].unique())])}")

    # Generate plot
    print("\n" + "="*80)
    print("GENERATING PLOT")
    print("="*80)

    plot_path = create_sample_size_plot(df, output_dir)

    # Create summary CSV
    print("\n" + "="*80)
    print("CREATING SUMMARY CSV")
    print("="*80)
    csv_path = create_summary_csv(df, output_dir)

    # Final summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nPlot saved: {plot_path.name}")
    print(f"Summary data: {csv_path.name}")
    print(f"\nAll outputs saved to: {output_dir}")

if __name__ == "__main__":
    main()
