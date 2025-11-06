# Breaking Benchmarks: MedQA Performance Prediction

This project provides a scalable framework for predicting LLM performance on medical questions using embedding-based features and classical ML predictors.

## Project Structure

```
breaking_benchmarks/
├── configs/                          # Experiment configuration files
│   ├── example_config.yaml          # Template configuration
│   ├── exp_logreg_small_embed_small_data.yaml
│   ├── exp_logreg_large_embed_small_data.yaml
│   ├── exp_xgboost_small_embed_small_data.yaml
│   └── exp_xgboost_large_embed_large_data.yaml
├── src/                             # Source code
│   ├── __init__.py
│   ├── data_loader.py              # Data loading and preprocessing
│   ├── embedder.py                 # Text embedding
│   ├── evaluator.py                # LLM evaluation
│   ├── predictors.py               # Predictor models (LogReg, XGBoost)
│   └── utils.py                    # Utilities
├── results/                         # Experiment results (auto-generated)
├── logs/                           # Experiment logs (auto-generated)
├── run_experiment.py               # Main experiment runner
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### Running a Single Experiment

```bash
python run_experiment.py --config configs/exp_logreg_small_embed_small_data.yaml
```

### Running Multiple Experiments

You can create a batch script to run multiple experiments:

```bash
#!/bin/bash

# Run all comparison experiments
for config in configs/exp_*.yaml; do
    echo "Running experiment: $config"
    python run_experiment.py --config "$config"
done
```

## Experimental Design

This framework allows you to compare the impact of:

1. **Predictor Type**: Logistic Regression vs XGBoost
2. **Embedding Model Size**:
   - Small: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions)
   - Large: `BAAI/bge-large-en-v1.5` (1024 dimensions)
3. **Sample Size**: 1000, 10000, or full dataset

### Pre-configured Experiments

- `exp_logreg_small_embed_small_data.yaml`: Baseline (LogReg + small embedding + 1k samples)
- `exp_logreg_large_embed_small_data.yaml`: Test impact of larger embeddings
- `exp_xgboost_small_embed_small_data.yaml`: Test impact of XGBoost predictor
- `exp_xgboost_large_embed_large_data.yaml`: Full comparison (XGBoost + large embedding + 10k samples)

## Configuration

Each experiment is defined by a YAML configuration file. Key parameters:

```yaml
experiment:
  name: "my_experiment"    # Experiment identifier
  seed: 42                 # Random seed for reproducibility
  output_dir: "results"    # Output directory

data:
  max_samples: 1000        # Number of samples (null for full dataset)
  test_size: 0.2          # Train/test split ratio

embedding:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  batch_size: 32

evaluation:
  model_name: "meta-llama/Llama-3.1-8B-Instruct"
  batch_size: 1

predictor:
  type: "logistic_regression"  # or "xgboost"

  # Predictor-specific parameters
  logistic_regression:
    max_iter: 1000
    C: 1.0

  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
```

## Results

Results are automatically saved to the `results/` directory with the following structure:

```json
{
  "experiment_name": "...",
  "timestamp": "...",
  "config": { ... },
  "results": {
    "train": {
      "accuracy": 0.xx,
      "roc_auc": 0.xx
    },
    "test": {
      "accuracy": 0.xx,
      "roc_auc": 0.xx,
      "precision": 0.xx,
      "recall": 0.xx,
      "f1": 0.xx
    },
    "eval_model": {
      "train_accuracy": 0.xx,
      "test_accuracy": 0.xx
    }
  }
}
```

## Workflow

1. **Load Data**: Load MedQA dataset from HuggingFace
2. **Split Data**: Create train/test splits
3. **Embed Questions**: Generate embeddings using specified model
4. **Evaluate LLM**: Get ground truth labels from LLM evaluation
5. **Train Predictor**: Train LogReg or XGBoost on embeddings
6. **Evaluate**: Compute metrics on train and test sets
7. **Save Results**: Export results to JSON

## Example Output

```
================================================================================
EXPERIMENT RESULTS
================================================================================

Train Set Performance:
  Accuracy: 0.8450
  ROC-AUC:  0.9123

Test Set Performance:
  Accuracy:  0.8350
  ROC-AUC:   0.9012
  Precision: 0.8567
  Recall:    0.9012
  F1-Score:  0.8784

Detailed Classification Report:

  Incorrect:
    Precision: 0.7845
    Recall:    0.7234
    F1-Score:  0.7528
    Support:   450

  Correct:
    Precision: 0.8567
    Recall:    0.9012
    F1-Score:  0.8784
    Support:   550

================================================================================
```

## Extending the Framework

### Adding a New Predictor

1. Create a new class in [src/predictors.py](src/predictors.py) that inherits from `BasePredictor`
2. Implement `fit()`, `predict()`, and `predict_proba()` methods
3. Update `create_predictor()` factory function

### Adding a New Metric

1. Update the `evaluate()` method in `BasePredictor` class in [src/predictors.py](src/predictors.py)
2. Add metric calculation to the results dictionary

### Custom Embedding Features

1. Modify [src/embedder.py](src/embedder.py) to extract additional features
2. Combine with existing embeddings before training

## Notes

- The framework caches nothing by default - each run re-computes embeddings and evaluations
- GPU is recommended for embedding and LLM evaluation
- Results include both the predictor performance and the base LLM accuracy
- All experiments are reproducible via the `seed` parameter

## License

MIT
