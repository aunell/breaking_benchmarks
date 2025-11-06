#!/usr/bin/env python3
"""
Main experiment runner for MedQA performance prediction.

Usage:
    python run_experiment.py --config configs/example_config.yaml
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from utils import load_config, setup_logging, save_results, print_results
from data_loader import load_medqa_data, split_data, load_separate_train_test_data
from embedder import TextEmbedder
from evaluator import ModelEvaluator
from predictors import create_predictor


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Run MedQA performance prediction experiment"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML file"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip experiment if results file already exists (default: True)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-run even if results exist"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Override output directory from config file"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override output directory if specified
    if args.output_dir:
        config['experiment']['output_dir'] = args.output_dir

    # Setup logging
    experiment_name = config['experiment']['name']
    log_level = config.get('logging', {}).get('level', 'INFO')
    save_logs = config.get('logging', {}).get('save_logs', False)

    log_file = None
    if save_logs:
        log_file = f"logs/{experiment_name}.log"

    logger = setup_logging(log_level, log_file)

    # Check if results already exist
    output_dir = Path(config['experiment']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Look for existing results files with this experiment name
    existing_results = list(output_dir.glob(f"{experiment_name}_*.json"))

    if existing_results and not args.force:
        logger.info("="*80)
        logger.info(f"Results already exist for: {experiment_name}")
        logger.info(f"Found: {existing_results[0]}")
        logger.info("Skipping experiment (use --force to re-run)")
        logger.info("="*80)
        print(f"SKIPPED: {experiment_name} (results already exist)")
        return

    logger.info("="*80)
    logger.info(f"Starting experiment: {experiment_name}")
    logger.info("="*80)

    # Set random seed
    import numpy as np
    np.random.seed(config['experiment']['seed'])

    # 1. Load data
    logger.info("\n" + "="*80)
    logger.info("STEP 1: Loading Data")
    logger.info("="*80)

    # Check if using separate train/test datasets
    if 'train_data' in config and 'test_data' in config:
        # Use separate datasets for train and test
        logger.info("Using separate train and test datasets")
        (questions_train, questions_test,
         choices_train, choices_test,
         answers_train, answers_test) = load_separate_train_test_data(
            train_config=config['train_data'],
            test_config=config['test_data']
        )
    else:
        # Use single dataset with split
        questions, choices_list, answers = load_medqa_data(
            dataset_name=config['data']['dataset'],
            subset=config['data']['subset'],
            split=config['data']['split'],
            max_samples=config['data'].get('max_samples')
        )

        # 2. Split data
        logger.info("\n" + "="*80)
        logger.info("STEP 2: Splitting Data")
        logger.info("="*80)

        (questions_train, questions_test,
         choices_train, choices_test,
         answers_train, answers_test) = split_data(
            questions=questions,
            choices_list=choices_list,
            answers=answers,
            test_size=config['data']['test_size'],
            random_state=config['experiment']['seed']
        )

    # 3. Embed questions
    logger.info("\n" + "="*80)
    logger.info("STEP 3: Embedding Questions")
    logger.info("="*80)

    embedder = TextEmbedder(
        model_name=config['embedding']['model_name'],
        batch_size=config['embedding']['batch_size'],
        max_length=config['embedding']['max_length']
    )

    X_train = embedder.embed(questions_train)
    X_test = embedder.embed(questions_test)

    # Clean up embedder
    del embedder

    # 4. Evaluate model to get labels
    logger.info("\n" + "="*80)
    logger.info("STEP 4: Evaluating Model for Labels")
    logger.info("="*80)

    evaluator = ModelEvaluator(
        model_name=config['evaluation']['model_name'],
        batch_size=config['evaluation']['batch_size'],
        max_new_tokens=config['evaluation']['max_new_tokens']
    )

    y_train = evaluator.evaluate(questions_train, choices_train, answers_train)
    y_test = evaluator.evaluate(questions_test, choices_test, answers_test)

    # Clean up evaluator
    del evaluator

    # Store evaluation accuracy
    eval_train_accuracy = float(y_train.mean())
    eval_test_accuracy = float(y_test.mean())

    # 5. Train predictor
    logger.info("\n" + "="*80)
    logger.info("STEP 5: Training Predictor")
    logger.info("="*80)

    predictor = create_predictor(
        predictor_type=config['predictor']['type'],
        config=config['predictor']
    )

    predictor.fit(X_train, y_train)

    # 6. Evaluate predictor
    logger.info("\n" + "="*80)
    logger.info("STEP 6: Evaluating Predictor")
    logger.info("="*80)

    results = predictor.evaluate(X_train, y_train, X_test, y_test)

    # Add evaluation model accuracy to results
    results['eval_model'] = {
        'train_accuracy': eval_train_accuracy,
        'test_accuracy': eval_test_accuracy
    }

    # Add data statistics
    results['data_stats'] = {
        'n_train': len(questions_train),
        'n_test': len(questions_test),
        'embedding_dim': X_train.shape[1]
    }

    # Print results
    print_results(results)

    # 7. Save results
    logger.info("\n" + "="*80)
    logger.info("STEP 7: Saving Results")
    logger.info("="*80)

    output_path = save_results(
        results=results,
        config=config,
        output_dir=config['experiment']['output_dir'],
        experiment_name=experiment_name
    )

    logger.info(f"Results saved to: {output_path}")

    logger.info("\n" + "="*80)
    logger.info("EXPERIMENT COMPLETE!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
