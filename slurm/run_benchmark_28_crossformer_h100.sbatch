#!/bin/bash
# ==============================================================================
# SLURM Job Script: 10-Seed Benchmark for Canonical Crossformer (Model 28)
# Target Hardware: compute4 node (NVIDIA H100 80GB HBM3, Erawan HPC)
# Partition      : gpu-h100 (Max timelimit: up to 5 days, requested: 12:00:00)
# Dataset Target : ACN Caltech V3 (acn_caltech_ready_v3) & ACN JPL V3 (acn_jpl_ready_v3)
# Execution Mode : 10-Seed Robustness Evaluation ([42, 123, 456, ..., 9999])
# Output Rule    : Strict Root-Level Artifact Invariant (no subfolder creation)
#                  Outputs saved directly to root (.):
#                  28_crossformer_baseline_pytorch_{caltech,jpl}_results.json
#                  28_crossformer_baseline_pytorch_{caltech,jpl}_best.pt
#                  28_crossformer_baseline_pytorch_{caltech,jpl}_predictions.npz
#                  and compatibility 28_crossformer_baseline_pytorch_results.json
# ==============================================================================
#SBATCH --job-name=bench_28_crossformer_h100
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

echo "=============================================================================="
echo "SLURM Job ID        : $SLURM_JOB_ID"
echo "Allocated Node      : $SLURMD_NODENAME"
echo "Partition           : $SLURM_JOB_PARTITION"
echo "Job Name            : $SLURM_JOB_NAME"
echo "Start Time          : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Working Directory   : $(pwd)"
echo "Target Hardware     : NVIDIA H100 80GB HBM3 (Hopper, compute4)"
echo "Target Model        : 28_crossformer_baseline_pytorch.py (Canonical ICLR 2023)"
echo "Output Directory    : Root directory ($(pwd)) strictly"
echo "Unified Log File    : logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
echo "=============================================================================="

# 1. Environment & CUDA Setup
if command -v module &> /dev/null; then
    module purge
    module load cuda/12.4 2>/dev/null || module load cuda 2>/dev/null || true
fi

# Activate Virtual Environment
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
        echo "The job configuration strictly enforces execution on an H100 node (compute4)."
        echo "Aborting job to maintain benchmark fidelity."
        exit 1
    fi
    echo "✅ Confirmed: Running strictly on NVIDIA H100 80GB HBM3."
fi
echo "------------------------------------------------------------------------------"

# 3. High-Performance Hopper & H100 Settings
export PYTHONUNBUFFERED=1
export NVIDIA_TF32_OVERRIDE=1
export TORCH_CUDA_ARCH_LIST="9.0"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export OMP_NUM_THREADS=16

python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA Available: {torch.cuda.is_available()}'); print(f'Device 0: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'No GPU detected')"

TOTAL_START=$(date +%s)
FAILED=0

run_dataset() {
    local target=$1
    local label=$2
    local start_t=$(date +%s)

    echo ""
    echo "=============================================================================="
    echo ">>> [STARTED]  Model 28 Canonical Crossformer on ${label} (${target}) at $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================================================================="

    DATASET_TARGET="${target}" python -u 28_crossformer_baseline_pytorch.py
    local exit_code=$?
    local end_t=$(date +%s)
    local diff_t=$((end_t - start_t))
    local elapsed_min=$((diff_t / 60))

    if [ ${exit_code} -eq 0 ]; then
        echo ">>> [FINISHED] ${label} COMPLETED in ${elapsed_min}m (${diff_t}s)"
    else
        echo ">>> [FAILED]   ${label} FAILED with exit code ${exit_code} after ${elapsed_min}m (${diff_t}s)"
        FAILED=1
    fi
}

run_dataset "acn_caltech_ready_v3" "ACN Caltech V3"
run_dataset "acn_jpl_ready_v3"     "ACN JPL V3"

TOTAL_END=$(date +%s)
TOTAL_DIFF=$((TOTAL_END - TOTAL_START))
TOTAL_HOURS=$((TOTAL_DIFF / 3600))
TOTAL_MIN=$(((TOTAL_DIFF % 3600) / 60))

echo "=============================================================================="
if [ ${FAILED} -eq 0 ]; then
    echo ">>> MODEL 28 CANONICAL CROSSFORMER BENCHMARK COMPLETED (Caltech V3 + JPL V3)"
else
    echo ">>> MODEL 28 CANONICAL CROSSFORMER BENCHMARK COMPLETED WITH FAILURES"
fi
echo "Total Elapsed Time  : ${TOTAL_HOURS}h ${TOTAL_MIN}m ($TOTAL_DIFF seconds)"
echo "Finished at         : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="

exit ${FAILED}
