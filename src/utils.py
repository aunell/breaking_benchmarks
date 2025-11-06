"""
Utility functions for configuration, logging, and results management.
"""

import logging
import json
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load experiment configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(log_level: str = "INFO", log_file: str = None) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to save logs to file

    Returns:
        Logger instance
    """
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Set up root logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (if specified)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def save_results(
    results: Dict[str, Any],
    config: Dict[str, Any],
    output_dir: str,
    experiment_name: str
) -> str:
    """
    Save experiment results to JSON file.

    Args:
        results: Results dictionary containing metrics
        config: Experiment configuration
        output_dir: Directory to save results
        experiment_name: Name of the experiment

    Returns:
        Path to saved results file
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Combine config and results
    output = {
        'experiment_name': experiment_name,
        'timestamp': timestamp,
        'config': config,
        'results': results
    }

    # Save to file
    filename = f"{experiment_name}_{timestamp}.json"
    filepath = output_path / filename

    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2)

    return str(filepath)


def print_results(results: Dict[str, Any]):
    """
    Pretty print experiment results.

    Args:
        results: Results dictionary containing metrics
    """
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS")
    print("="*80)

    # Train metrics
    print("\nTrain Set Performance:")
    print(f"  Accuracy: {results['train']['accuracy']:.4f}")
    print(f"  ROC-AUC:  {results['train']['roc_auc']:.4f}")

    # Test metrics
    print("\nTest Set Performance:")
    print(f"  Accuracy:  {results['test']['accuracy']:.4f}")
    print(f"  ROC-AUC:   {results['test']['roc_auc']:.4f}")
    print(f"  Precision: {results['test']['precision']:.4f}")
    print(f"  Recall:    {results['test']['recall']:.4f}")
    print(f"  F1-Score:  {results['test']['f1']:.4f}")

    # Classification report
    if 'classification_report' in results['test']:
        print("\nDetailed Classification Report:")
        report = results['test']['classification_report']

        for label in ['Incorrect', 'Correct']:
            if label.lower() in report:
                metrics = report[label.lower()]
                print(f"\n  {label}:")
                print(f"    Precision: {metrics['precision']:.4f}")
                print(f"    Recall:    {metrics['recall']:.4f}")
                print(f"    F1-Score:  {metrics['f1-score']:.4f}")
                print(f"    Support:   {metrics['support']}")

    print("\n" + "="*80)
