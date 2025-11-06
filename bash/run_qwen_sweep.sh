#!/bin/bash
#
#SBATCH --job-name=qwen_sweep
#SBATCH --partition=nigam-h100
#SBATCH --nodelist=secure-gpu-14
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --ntasks=1

# Set output directory for all experiments
OUTPUT_DIR="results/2025-11-05"

# Activate conda environment
CONDA_DIR="/local-scratch/nigam/users/$USER/miniconda3"
source $CONDA_DIR/etc/profile.d/conda.sh
COND_ENV="breaking_bench"
conda activate "${COND_ENV}"

echo "=================================================="
echo "Running Qwen Embedding Size Sweep"
echo "3 datasets × 3 sizes × 2 models = 18 experiments"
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

echo "Starting MedQA experiments..."
echo "--------------------------------------------"
# MedQA - Small (Qwen2-0.5B)
run_experiment "configs/xgboost_qwen05b_medqa_only.yaml"
run_experiment "configs/logistic_regression_qwen05b_medqa_only.yaml"

# MedQA - Medium (Qwen2-1.5B)
run_experiment "configs/xgboost_qwen15b_medqa_only.yaml"
run_experiment "configs/logistic_regression_qwen15b_medqa_only.yaml"

# MedQA - Large (Qwen2-7B)
run_experiment "configs/xgboost_qwen7b_medqa_only.yaml"
run_experiment "configs/logistic_regression_qwen7b_medqa_only.yaml"

echo ""
echo "Starting MedMCQA experiments..."
echo "--------------------------------------------"
# MedMCQA - Small (Qwen2-0.5B)
run_experiment "configs/xgboost_qwen05b_medmcqa_only.yaml"
run_experiment "configs/logistic_regression_qwen05b_medmcqa_only.yaml"

# MedMCQA - Medium (Qwen2-1.5B)
run_experiment "configs/xgboost_qwen15b_medmcqa_only.yaml"
run_experiment "configs/logistic_regression_qwen15b_medmcqa_only.yaml"

# MedMCQA - Large (Qwen2-7B)
run_experiment "configs/xgboost_qwen7b_medmcqa_only.yaml"
run_experiment "configs/logistic_regression_qwen7b_medmcqa_only.yaml"

echo ""
echo "Starting MMLU Clinical Knowledge experiments..."
echo "--------------------------------------------"
# MMLU - Small (Qwen2-0.5B)
run_experiment "configs/xgboost_qwen05b_mmlu_only.yaml"
run_experiment "configs/logistic_regression_qwen05b_mmlu_only.yaml"

# MMLU - Medium (Qwen2-1.5B)
run_experiment "configs/xgboost_qwen15b_mmlu_only.yaml"
run_experiment "configs/logistic_regression_qwen15b_mmlu_only.yaml"

# MMLU - Large (Qwen2-7B)
run_experiment "configs/xgboost_qwen7b_mmlu_only.yaml"
run_experiment "configs/logistic_regression_qwen7b_mmlu_only.yaml"

echo ""
echo "=================================================="
echo "Qwen Embedding Size Sweep Complete!"
echo "Total: $total | Success: $success | Skipped: $skipped | Failed: $failed"
echo "Results saved to: $OUTPUT_DIR"
echo "=================================================="
echo ""
echo "To analyze results, run:"
echo "python analyze_consolidated.py $OUTPUT_DIR --output-dir plots/"
