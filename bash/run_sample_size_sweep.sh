#!/bin/bash
#
#SBATCH --job-name=sample_size_sweep
#SBATCH --partition=nigam-h100
#SBATCH --nodelist=secure-gpu-14
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --ntasks=1

# Set output directory for all experiments
OUTPUT_DIR="results/2025-11-05-sample-size"

# Activate conda environment
CONDA_DIR="/local-scratch/nigam/users/$USER/miniconda3"
source $CONDA_DIR/etc/profile.d/conda.sh
COND_ENV="breaking_bench"
conda activate "${COND_ENV}"

echo "=================================================="
echo "Running Sample Size Impact Analysis"
echo "5 sample sizes × 2 models = 10 experiments"
echo "Training sizes: 100, 1000, 3000, 6000, 10000"
echo "Test size: Fixed at 1000 samples"
echo "Results will be saved to: $OUTPUT_DIR"
echo "Python: $(which python)"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "=================================================="
echo ""

# Create results directory
mkdir -p "$OUTPUT_DIR"

# Initialize counters
total=0
success=0
failed=0
skipped=0

# Function to run experiment
run_experiment() {
    local config=$1
    echo "Running: $config"
    python run_experiment.py --config "$config" --output-dir "$OUTPUT_DIR"
    exit_code=$?

    if [ $exit_code -eq 0 ]; then
        # Check if it was skipped
        if tail -1 "$config" 2>/dev/null | grep -q "SKIPPED"; then
            echo "○ SKIPPED: $config (already exists)"
            ((skipped++))
        else
            echo "✓ SUCCESS: $config"
            ((success++))
        fi
    else
        echo "✗ FAILED: $config"
        ((failed++))
    fi

    ((total++))
    echo "Progress: $success successful, $skipped skipped, $failed failed / $total total"
    echo ""
}

echo "Starting sample size experiments..."
echo "--------------------------------------------"

# n=100
run_experiment "configs/xgboost_qwen7b_medqa_n100.yaml"
run_experiment "configs/logistic_regression_qwen7b_medqa_n100.yaml"

# n=1000
run_experiment "configs/xgboost_qwen7b_medqa_n1000.yaml"
run_experiment "configs/logistic_regression_qwen7b_medqa_n1000.yaml"

# n=3000
run_experiment "configs/xgboost_qwen7b_medqa_n3000.yaml"
run_experiment "configs/logistic_regression_qwen7b_medqa_n3000.yaml"

# n=6000
run_experiment "configs/xgboost_qwen7b_medqa_n6000.yaml"
run_experiment "configs/logistic_regression_qwen7b_medqa_n6000.yaml"

# n=10000
run_experiment "configs/xgboost_qwen7b_medqa_n10000.yaml"
run_experiment "configs/logistic_regression_qwen7b_medqa_n10000.yaml"

echo ""
echo "=================================================="
echo "Sample Size Sweep Complete!"
echo "Total: $total | Success: $success | Skipped: $skipped | Failed: $failed"
echo "Results saved to: $OUTPUT_DIR"
echo "=================================================="
echo ""
echo "To analyze results, run:"
echo "python analyze_sample_size.py $OUTPUT_DIR --output-dir plots/"
