#!/usr/bin/env python3
"""
Consolidated analysis script for breaking benchmarks experiments.
Creates plots comparing XGBoost vs Logistic Regression across embedding sizes.

Usage:
    python analyze_consolidated.py <results_directory>

Output:
    - One plot per dataset combination (K plots total)
    - X-axis: Embedding size (small, medium, large)
    - Y-axis: Precision
    - Two lines: XGBoost vs Logistic Regression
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
from collections import defaultdict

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

def get_embedding_size_category(embedding_dim, model_name=""):
    """
    Categorize embedding dimension into small/medium/large.

    Common embedding dimensions:
    - all-MiniLM-L6-v2: 384 (small)
    - bge-base: 768 (medium)
    - bge-large: 1024 (large)
    - Qwen2-0.5B: ~896 (small)
    - Qwen2-1.5B: ~1536 (medium)
    - Qwen2-7B: ~3584 (large)
    """
    # Use model name for more accurate categorization
    model_lower = model_name.lower()

    # Qwen model categorization by model size
    if 'qwen' in model_lower:
        if '0.5b' in model_lower or '500m' in model_lower:
            return "Small"
        elif '1.5b' in model_lower or '1b' in model_lower:
            return "Medium"
        elif '7b' in model_lower or '8b' in model_lower or '14b' in model_lower:
            return "Large"

    # Other models categorize by embedding dimension
    if embedding_dim <= 500:
        return "Small"
    elif embedding_dim <= 1100:
        return "Medium"
    else:
        return "Large"


def parse_experiment(exp):
    """Extract key information from experiment."""
    info = {
        'experiment_name': exp['experiment_name'],
        'timestamp': exp['timestamp'],
    }

    # Check if it's a cross-dataset experiment
    if 'train_data' in exp['config']:
        train_dataset = exp['config']['train_data']['dataset'].split('/')[-1]
        test_dataset = exp['config']['test_data']['dataset'].split('/')[-1]

        # Add subset info if present
        if exp['config']['train_data'].get('subset'):
            train_subset = exp['config']['train_data']['subset']
            # Simplify subset names
            if 'med_qa_en' in train_subset:
                train_dataset = 'medqa'
            elif 'clinical_knowledge' in train_subset:
                train_dataset = 'mmlu_clinical'
        else:
            if 'med_qa' in train_dataset:
                train_dataset = 'medqa'
            elif 'medmcqa' in train_dataset:
                train_dataset = 'medmcqa'
            elif 'mmlu' in train_dataset:
                train_dataset = 'mmlu_clinical'

        if exp['config']['test_data'].get('subset'):
            test_subset = exp['config']['test_data']['subset']
            if 'med_qa_en' in test_subset:
                test_dataset = 'medqa'
            elif 'clinical_knowledge' in test_subset:
                test_dataset = 'mmlu_clinical'
        else:
            if 'med_qa' in test_dataset:
                test_dataset = 'medqa'
            elif 'medmcqa' in test_dataset:
                test_dataset = 'medmcqa'
            elif 'mmlu' in test_dataset:
                test_dataset = 'mmlu_clinical'

        info['train_dataset'] = train_dataset
        info['test_dataset'] = test_dataset
        info['is_cross_dataset'] = train_dataset != test_dataset
    else:
        # Single dataset split into train/test
        dataset = exp['config']['data']['dataset'].split('/')[-1]
        if exp['config']['data'].get('subset'):
            subset = exp['config']['data']['subset']
            if 'med_qa_en' in subset:
                dataset = 'medqa'
            elif 'clinical_knowledge' in subset:
                dataset = 'mmlu_clinical'
        else:
            if 'med_qa' in dataset:
                dataset = 'medqa'
            elif 'medmcqa' in dataset:
                dataset = 'medmcqa'
            elif 'mmlu' in dataset:
                dataset = 'mmlu_clinical'

        info['train_dataset'] = dataset
        info['test_dataset'] = dataset
        info['is_cross_dataset'] = False

    # Create dataset combination label
    if info['is_cross_dataset']:
        info['dataset_combination'] = f"{info['train_dataset']} → {info['test_dataset']}"
    else:
        info['dataset_combination'] = f"{info['train_dataset']} (same)"

    # Model type
    info['predictor_type'] = exp['config']['predictor']['type']

    # Embedding info
    embedding_model = exp['config']['embedding']['model_name']
    info['embedding_model'] = embedding_model.split('/')[-1]
    info['embedding_dim'] = exp['results']['data_stats']['embedding_dim']
    info['embedding_size'] = get_embedding_size_category(
        info['embedding_dim'],
        info['embedding_model']
    )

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

    return info


def create_comparison_plot(dataset_combo_df, dataset_combination, output_dir):
    """
    Create a single plot for one dataset combination.

    X-axis: Embedding dimensions (384, 768, 1024, etc.)
    Y-axis: Precision
    Lines: XGBoost vs Logistic Regression
    Baseline: LLaMA model accuracy (horizontal dashed line)
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate LLaMA baseline accuracy for this dataset
    llama_accuracies = dataset_combo_df['llama_test_accuracy'].dropna()
    llama_baseline = llama_accuracies.mean() if len(llama_accuracies) > 0 else None

    # Define embedding size order
    size_order = ['Small', 'Medium', 'Large']

    # Map embedding sizes to their actual dimensions for x-axis labels
    size_to_dim = {}
    for size in size_order:
        size_df = dataset_combo_df[dataset_combo_df['embedding_size'] == size]
        if len(size_df) > 0:
            # Get the most common dimension for this size category
            size_to_dim[size] = int(size_df['embedding_dim'].mode()[0])

    # Colors and markers for each model type
    model_styles = {
        'xgboost': {'color': '#ff7f0e', 'marker': 'o', 'label': 'XGBoost'},
        'logistic_regression': {'color': '#1f77b4', 'marker': 's', 'label': 'Logistic Regression'}
    }

    # Plot each model type
    for model_type in dataset_combo_df['predictor_type'].unique():
        model_df = dataset_combo_df[dataset_combo_df['predictor_type'] == model_type]

        if len(model_df) == 0:
            continue

        # Aggregate by embedding size
        size_precision = []
        size_std = []
        sizes_present = []

        for size in size_order:
            size_df = model_df[model_df['embedding_size'] == size]
            if len(size_df) > 0:
                sizes_present.append(size)
                size_precision.append(size_df['test_precision'].mean())
                size_std.append(size_df['test_precision'].std() if len(size_df) > 1 else 0)

        if not sizes_present:
            continue

        # Plot line with error bars
        x_positions = [size_order.index(s) for s in sizes_present]
        style = model_styles.get(model_type, {'color': 'gray', 'marker': 'x', 'label': model_type})

        ax.errorbar(x_positions, size_precision, yerr=size_std,
                   label=style['label'],
                   color=style['color'],
                   marker=style['marker'],
                   markersize=10,
                   linewidth=2.5,
                   capsize=5,
                   capthick=2,
                   alpha=0.8)

    # Formatting - use actual embedding dimensions as x-axis labels
    x_labels = [str(size_to_dim[size]) if size in size_to_dim else size for size in size_order]
    ax.set_xticks(range(len(size_order)))
    ax.set_xticklabels(x_labels, fontsize=12)
    ax.set_xlabel('Embedding Dimension', fontsize=14, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=14, fontweight='bold')

    # Create a clean title based on dataset
    title_map = {
        'medqa (same)': 'MedQA',
        'medmcqa (same)': 'MedMCQA',
        'mmlu_clinical (same)': 'MMLU Clinical Knowledge'
    }

    clean_title = title_map.get(dataset_combination.lower(), dataset_combination)
    ax.set_title(f'Precision by Embedding Size: {clean_title}',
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

    # Tight layout
    plt.tight_layout()

    # Save figure with dataset-specific filename
    dataset_name_map = {
        'medqa (same)': 'medqa',
        'medmcqa (same)': 'medmcqa',
        'mmlu_clinical (same)': 'mmlu_clinical'
    }
    dataset_slug = dataset_name_map.get(dataset_combination.lower(),
                                         dataset_combination.lower().replace(' ', '_').replace('(', '').replace(')', ''))
    output_path = Path(output_dir) / f"model_comparison_{dataset_slug}_indistribution.png"
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {output_path}")

    plt.close(fig)

    return output_path

def create_summary_csv(df, output_dir):
    """Create a summary CSV with all the data used for plotting."""

    summary_df = df.copy()

    # Sort by dataset combination and embedding size
    size_order = {'Small': 0, 'Medium': 1, 'Large': 2}
    summary_df['size_rank'] = summary_df['embedding_size'].map(size_order)
    summary_df = summary_df.sort_values(['dataset_combination', 'predictor_type', 'size_rank'])

    # Select relevant columns
    columns = [
        'dataset_combination', 'predictor_type',
        'embedding_size', 'embedding_dim', 'embedding_model',
        'test_roc_auc', 'test_accuracy', 'test_precision',
        'train_roc_auc', 'train_accuracy',
        'experiment_name'
    ]

    summary_df = summary_df[columns]

    output_path = Path(output_dir) / "consolidated_analysis_summary.csv"
    summary_df.to_csv(output_path, index=False)
    print(f"\nSummary CSV saved: {output_path}")

    return output_path

def main():
    parser = argparse.ArgumentParser(
        description='Consolidated analysis of breaking benchmarks experiments.'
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
    print("CONSOLIDATED ANALYSIS: Breaking Benchmarks")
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

    print(f"\nDataset combinations found (before filtering): {df['dataset_combination'].nunique()}")
    print(f"  {', '.join(sorted(df['dataset_combination'].unique()))}")

    # Filter for in-distribution only (MedQA, MedMCQA, MMLU Clinical)
    print("\nFiltering for in-distribution experiments only (MedQA, MedMCQA, MMLU Clinical)...")
    df = df[~df['is_cross_dataset']].copy()

    # Keep only the three datasets we care about
    target_datasets = ['medqa', 'medmcqa', 'mmlu_clinical']
    df = df[df['train_dataset'].isin(target_datasets)].copy()

    if len(df) == 0:
        print("ERROR: No in-distribution experiments found for target datasets!")
        return

    print(f"Experiments after filtering: {len(df)}")
    print(f"Datasets: {', '.join(sorted(df['train_dataset'].unique()))}")
    print(f"Model types: {', '.join(df['predictor_type'].unique())}")
    print(f"Embedding sizes: {', '.join(sorted(df['embedding_size'].unique(), key=lambda x: ['Small', 'Medium', 'Large'].index(x)))}")

    # Group by dataset combination
    print("\n" + "="*80)
    print("GENERATING PLOTS")
    print("="*80)

    dataset_combinations = sorted(df['dataset_combination'].unique())
    print(f"\nGenerating {len(dataset_combinations)} plots (one per dataset combination)...")

    output_paths = []
    for dataset_combo in dataset_combinations:
        print(f"\n  Processing: {dataset_combo}")
        combo_df = df[df['dataset_combination'] == dataset_combo]

        output_path = create_comparison_plot(
            combo_df,
            dataset_combo,
            output_dir
        )
        output_paths.append(output_path)

    # Create summary CSV
    print("\n" + "="*80)
    print("CREATING SUMMARY CSV")
    print("="*80)
    csv_path = create_summary_csv(df, output_dir)

    # Final summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print(f"\nGenerated {len(output_paths)} plots:")
    for path in output_paths:
        print(f"  - {path.name}")
    print(f"\nSummary data: {csv_path.name}")
    print(f"\nAll outputs saved to: {output_dir}")

if __name__ == "__main__":
    main()
