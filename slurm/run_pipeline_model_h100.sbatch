#!/bin/bash
# ==============================================================================
# SLURM Job Script: Generic End-to-End HPO -> Parsimony -> 10-Seed Pipeline
# Target Models  : Any active model (00,01,06,07,10,13,17,24,27,28) or 'all'
# Usage Examples :
#   sbatch --export=ALL,MODEL_ID=28 slurm/run_pipeline_model_h100.sbatch
#   sbatch --export=ALL,MODEL_ID=28,SKIP_HPO=auto slurm/run_pipeline_model_h100.sbatch
#   sbatch --export=ALL,MODEL_ID=07,DATASETS="acn_caltech_ready_v3" slurm/run_pipeline_model_h100.sbatch
#   sbatch --export=ALL,MODELS="01 06 07 10 13 17 24 27 28" slurm/run_pipeline_model_h100.sbatch
#   sbatch --export=ALL,MODEL_ID=all slurm/run_pipeline_model_h100.sbatch
# Target Hardware: compute4 node (NVIDIA H100 80GB HBM3, Erawan HPC)
# Partition      : gpu-h100 (Max timelimit: up to 5 days, requested: 72:00:00)
# Output Rule    : Strict Root-Level Artifact Invariant (no subfolder creation)
# ==============================================================================
#SBATCH --job-name=pipe_model_h100
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=72:00:00

mkdir -p logs

MODEL_ID="${MODEL_ID:-28}"
MODELS="${MODELS:-${MODEL_ID}}"
TARGET_MODELS=$(echo "${MODELS}" | tr ',:' '  ')
DATASETS="${DATASETS:-acn_caltech_ready_v3 acn_jpl_ready_v3}"
EPSILON="${EPSILON:-0.01}"
MIN_DROPOUT="${MIN_DROPOUT:-0.10}"
SELECTION_MODE="${SELECTION_MODE:-safest}"
SKIP_HPO="${SKIP_HPO:-0}"

echo "=============================================================================="
echo "SLURM Job ID        : $SLURM_JOB_ID"
echo "Allocated Node      : $SLURMD_NODENAME"
echo "Partition           : $SLURM_JOB_PARTITION"
echo "Job Name            : $SLURM_JOB_NAME"
echo "Start Time          : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Working Directory   : $(pwd)"
echo "Target Hardware     : NVIDIA H100 80GB HBM3 (Hopper, compute4)"
echo "Pipeline Target     : MODELS=${TARGET_MODELS} | DATASETS=${DATASETS} | EPSILON=${EPSILON} | MIN_DROPOUT=${MIN_DROPOUT} | MODE=${SELECTION_MODE} | SKIP_HPO=${SKIP_HPO}"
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

for mid in ${TARGET_MODELS}; do
    for ds in ${DATASETS}; do
        step_start=$(date +%s)
        echo ""
        echo "=============================================================================="
        echo ">>> [STARTED]  MODEL_ID=${mid} on ${ds} at $(date '+%Y-%m-%d %H:%M:%S')"
        echo "=============================================================================="

        skip_flag=""
        if [ "${SKIP_HPO}" = "1" ] || [ "${SKIP_HPO}" = "true" ]; then
            skip_flag="--skip-hpo"
        elif [ "${SKIP_HPO}" = "auto" ] && [ "${mid}" != "all" ]; then
            ds_tag=$(python -c "from pipeline.dataset_router import resolve_dataset_tag; print(resolve_dataset_tag('${ds}'))")
            if ls ${mid}_hpo_*_best_params_${ds_tag}.json 1>/dev/null 2>&1; then
                echo ">>> [SKIP_HPO]  Found existing root HPO JSON for MODEL_ID=${mid} (${ds_tag}) -> passing --skip-hpo"
                skip_flag="--skip-hpo"
            fi
        fi

        python -u pipeline/run_hpo_to_benchmark.py --model "${mid}" --dataset "${ds}" --epsilon "${EPSILON}" --min-dropout "${MIN_DROPOUT}" --selection-mode "${SELECTION_MODE}" ${skip_flag}
        exit_code=$?

        step_end=$(date +%s)
        diff_t=$((step_end - step_start))
        elapsed_min=$((diff_t / 60))

        if [ ${exit_code} -eq 0 ]; then
            echo ">>> [FINISHED] MODEL_ID=${mid} on ${ds} COMPLETED in ${elapsed_min}m (${diff_t}s)"
        else
            echo ">>> [FAILED]   MODEL_ID=${mid} on ${ds} FAILED with exit code ${exit_code} after ${elapsed_min}m (${diff_t}s)"
            FAILED=1
        fi
    done
done

TOTAL_END=$(date +%s)
TOTAL_DIFF=$((TOTAL_END - TOTAL_START))
TOTAL_HOURS=$((TOTAL_DIFF / 3600))
TOTAL_MIN=$(((TOTAL_DIFF % 3600) / 60))

echo "=============================================================================="
if [ ${FAILED} -eq 0 ]; then
    echo ">>> PIPELINE COMPLETED SUCCESSFULLY (MODELS=${TARGET_MODELS})"
else
    echo ">>> PIPELINE COMPLETED WITH FAILURES (MODELS=${TARGET_MODELS})"
fi
echo "Total Elapsed Time  : ${TOTAL_HOURS}h ${TOTAL_MIN}m ($TOTAL_DIFF seconds)"
echo "Finished at         : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="

exit ${FAILED}
