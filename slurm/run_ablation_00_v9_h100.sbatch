#!/bin/bash
# ==============================================================================
# SLURM Job Script: Model 00 v9 5-Component Leave-One-Out Ablation Study (H100)
# Target Variants (all 10 deterministic seeds, exact v9 HPO hyperparameters):
#   1. v9_no_multiscale : V9_USE_MULTISCALE=0
#   2. v9_no_nonneg     : V9_NON_NEGATIVE=0
#   3. v9_no_peak_loss  : V9_PEAK_WEIGHT=0, V9_UNDER_ASYM=0
#   4. v9_no_eeo        : V9_USE_EEO=0
#   5. v9_no_ortho      : V9_USE_ORTHO=0
# (Full Model 00 v9 baseline already pre-computed in outputs/alr_fix/)
# Target Hardware: compute4 node (NVIDIA H100 80GB HBM3, Erawan HPC)
# Partition      : gpu-h100 (requested: 12:00:00)
# Output Rule    : Strict Root-Level Artifact Invariant (no subfolder creation)
# ==============================================================================
#SBATCH --job-name=ablation_00_v9_h100
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00

mkdir -p logs

DATASETS="${DATASETS:-acn_caltech_ready_v3 acn_jpl_ready_v3}"

echo "=============================================================================="
echo "SLURM Job ID        : $SLURM_JOB_ID"
echo "Allocated Node      : $SLURMD_NODENAME"
echo "Partition           : $SLURM_JOB_PARTITION"
echo "Job Name            : $SLURM_JOB_NAME"
echo "Start Time          : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Working Directory   : $(pwd)"
echo "Target Hardware     : NVIDIA H100 80GB HBM3 (Hopper, compute4)"
echo "Target Task         : Model 00 v9 5-Pillar Leave-One-Out Ablation Study"
echo "Datasets            : ${DATASETS}"
echo "Output Directory    : $(pwd) (Root strictly)"
echo "Unified Log File    : logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
echo "=============================================================================="

# 1. Environment & CUDA Setup
if command -v module &> /dev/null; then
    module purge
    module load cuda/12.4 2>/dev/null || module load cuda 2>/dev/null || true
fi

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f "../environment/.venv/bin/activate" ]; then
    source ../environment/.venv/bin/activate
elif [ -f "../.venv/bin/activate" ]; then
    source ../.venv/bin/activate
elif [ -d "$HOME/project/my-model/.venv" ]; then
    source "$HOME/project/my-model/.venv/bin/activate"
elif [ -f "$HOME/.venv/bin/activate" ]; then
    source "$HOME/.venv/bin/activate"
else
    echo "Warning: No virtualenv found, using default python: $(which python)"
fi

echo "Python Executable   : $(which python)"

# 2. Strict Hardware Assertion: NVIDIA H100 Verification
echo "------------------------------------------------------------------------------"
echo "Checking GPU Hardware..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
    echo "Detected Primary GPU: ${GPU_NAME}"
    if [[ "${GPU_NAME}" != *"H100"* ]]; then
        echo "❌ FATAL ERROR: Detected GPU '${GPU_NAME}' is NOT an NVIDIA H100!"
        exit 1
    fi
    echo "✅ Confirmed: Running strictly on NVIDIA H100 80GB HBM3."
fi
echo "------------------------------------------------------------------------------"

# 3. High-Performance Hopper & H100 Settings (FP32 + TF32, No BF16, No torch.compile)
export PYTHONUNBUFFERED=1
export NVIDIA_TF32_OVERRIDE=1
export TORCH_CUDA_ARCH_LIST="9.0"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export OMP_NUM_THREADS=16

python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA Available: {torch.cuda.is_available()}'); print(f'Device 0: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'No GPU detected')"

TOTAL_START=$(date +%s)
FAILED=0

run_ablation() {
    local ds=$1
    local tag=$2
    local use_ms=$3
    local use_nn=$4
    local use_eeo=$5
    local use_ortho=$6
    local peak_w=$7
    local under_a=$8
    local t_start=$(date +%s)

    echo ""
    echo "=============================================================================="
    echo ">>> [STARTED]  ${tag} on ${ds} at $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================================================================="

    if [ -n "${peak_w}" ]; then
        DATASET_TARGET="${ds}"         ABLATION_TAG="${tag}"         V9_USE_MULTISCALE="${use_ms}"         V9_NON_NEGATIVE="${use_nn}"         V9_USE_EEO="${use_eeo}"         V9_USE_ORTHO="${use_ortho}"         V9_PEAK_WEIGHT="${peak_w}"         V9_UNDER_ASYM="${under_a}"         python -u 00_tfm_custom_pytorch.py
    else
        DATASET_TARGET="${ds}"         ABLATION_TAG="${tag}"         V9_USE_MULTISCALE="${use_ms}"         V9_NON_NEGATIVE="${use_nn}"         V9_USE_EEO="${use_eeo}"         V9_USE_ORTHO="${use_ortho}"         python -u 00_tfm_custom_pytorch.py
    fi

    local exit_code=$?
    local t_end=$(date +%s)
    local diff_t=$((t_end - t_start))
    local elapsed_min=$((diff_t / 60))

    if [ ${exit_code} -eq 0 ]; then
        echo ">>> [FINISHED] ${tag} on ${ds} COMPLETED in ${elapsed_min}m (${diff_t}s)"
    else
        echo ">>> [FAILED]   ${tag} on ${ds} FAILED with exit code ${exit_code} after ${elapsed_min}m (${diff_t}s)"
        FAILED=1
    fi
}

for ds in ${DATASETS}; do
    run_ablation "${ds}" "v9_no_multiscale" "0" "1" "1" "1" ""  ""
    run_ablation "${ds}" "v9_no_nonneg"     "1" "0" "1" "1" ""  ""
    run_ablation "${ds}" "v9_no_peak_loss"  "1" "1" "1" "1" "0" "0"
    run_ablation "${ds}" "v9_no_eeo"        "1" "1" "0" "1" ""  ""
    run_ablation "${ds}" "v9_no_ortho"      "1" "1" "1" "0" ""  ""
done

TOTAL_END=$(date +%s)
TOTAL_DIFF=$((TOTAL_END - TOTAL_START))
TOTAL_HOURS=$((TOTAL_DIFF / 3600))
TOTAL_MIN=$(((TOTAL_DIFF % 3600) / 60))

echo "=============================================================================="
if [ ${FAILED} -eq 0 ]; then
    echo ">>> MODEL 00 v9 5-PILLAR ABLATION STUDY COMPLETED SUCCESSFULLY"
else
    echo ">>> MODEL 00 v9 5-PILLAR ABLATION STUDY COMPLETED WITH FAILURES"
fi
echo "Total Elapsed Time  : ${TOTAL_HOURS}h ${TOTAL_MIN}m (${TOTAL_DIFF}s)"
echo "Finished at         : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="

exit ${FAILED}
