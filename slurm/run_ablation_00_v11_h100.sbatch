#!/bin/bash
# ==============================================================================
# SLURM Job Script: Model 00 v11 8-Component Leave-One-Out Ablation Study (H100)
# Target Variants (10 deterministic seeds each, using v11 PARAMS_JSON):
#   1. v11_no_rms_revin      : V11_USE_RMS_REVIN=0      (drops Zero-Preserving RMS RevIN + Scale Highway)
#   2. v11_no_stretched_gate : V11_USE_STRETCHED_GATE=0 (reverts stretched STE gate to plain sigmoid)
#   3. v11_no_balanced_huber : V11_BALANCED_HUBER=0     (reverts 2*beta-balanced Huber to raw SmoothL1)
#   4. v11_no_eeo            : V9_USE_EEO=0             (disables Endogenous-Exogenous dual-stream cross-attn)
#   5. v11_no_ortho          : V9_USE_ORTHO=0           (sets all orthogonal regularizations to 0)
#   6. v11_no_zero_inflated  : V10_USE_ZERO_INFLATED=0  (reverts ZeroInflatedGatedHeadV11 to single-stream readout)
#   7. v11_no_nonneg         : V9_NON_NEGATIVE=0        (disables Softplus non-negative physical constraint)
#   8. v11_no_peak_loss      : V9_PEAK_WEIGHT=0, V9_UNDER_ASYM=0
#
# Target Hardware: compute4 node (NVIDIA H100 80GB HBM3, Erawan HPC)
# Partition      : gpu-h100 (requested: 28:00:00)
# Output Rule    : Strict Root-Level Artifact Invariant (no subfolder creation)
#
# Usage Examples:
#   sbatch slurm/run_ablation_00_v11_h100.sbatch
#   DATASETS="acn_caltech_ready_v3 acn_jpl_ready_v3 boulder_ready_v3 palo_alto_ready_v3" sbatch slurm/run_ablation_00_v11_h100.sbatch
#   ABLATIONS="v11_no_rms_revin v11_no_stretched_gate v11_no_balanced_huber" sbatch slurm/run_ablation_00_v11_h100.sbatch
# ==============================================================================
#SBATCH --job-name=ablation_00_v11_h100
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=28:00:00

mkdir -p logs

DATASETS="${DATASETS:-acn_caltech_ready_v3 boulder_ready_v3}"
ABLATIONS="${ABLATIONS:-v11_no_rms_revin v11_no_stretched_gate v11_no_balanced_huber v11_no_eeo v11_no_ortho v11_no_zero_inflated v11_no_nonneg v11_no_peak_loss}"

echo "=============================================================================="
echo "SLURM Job ID        : $SLURM_JOB_ID"
echo "Allocated Node      : $SLURMD_NODENAME"
echo "Partition           : $SLURM_JOB_PARTITION"
echo "Job Name            : $SLURM_JOB_NAME"
echo "Start Time          : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Working Directory   : $(pwd)"
echo "Target Hardware     : NVIDIA H100 80GB HBM3 (Hopper, compute4)"
echo "Target Task         : Model 00 v11 Leave-One-Out Ablation Study"
echo "Datasets            : ${DATASETS}"
echo "Ablations           : ${ABLATIONS}"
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
        echo "FATAL ERROR: Detected GPU '${GPU_NAME}' is NOT an NVIDIA H100!"
        exit 1
    fi
    echo "Confirmed: Running strictly on NVIDIA H100 80GB HBM3."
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

resolve_params_json() {
    local ds=$1
    local tag
    tag=$(python -c "from pipeline.dataset_router import resolve_dataset_tag; print(resolve_dataset_tag('${ds}'))")
    if [ -f "configs/model00_v11_params_${tag}.json" ]; then
        echo "configs/model00_v11_params_${tag}.json"
    elif [ -f "00_selected_params_${tag}.json" ]; then
        echo "00_selected_params_${tag}.json"
    else
        echo ""
    fi
}

run_ablation() {
    local ds=$1
    local params_json=$2
    local tag=$3
    local t_start=$(date +%s)

    # Full v11 defaults
    local use_revin=1
    local use_sgate=1
    local use_bhuber=1
    local use_eeo=1
    local use_ortho=1
    local use_zi=1
    local use_nn=1
    local peak_w=""
    local under_a=""

    case "${tag}" in
        v11_no_rms_revin)      use_revin=0 ;;
        v11_no_stretched_gate) use_sgate=0 ;;
        v11_no_balanced_huber) use_bhuber=0 ;;
        v11_no_eeo)            use_eeo=0 ;;
        v11_no_ortho)          use_ortho=0 ;;
        v11_no_zero_inflated)  use_zi=0 ;;
        v11_no_nonneg)         use_nn=0 ;;
        v11_no_peak_loss)      peak_w="0"; under_a="0" ;;
        *)
            echo "FATAL ERROR: Unknown ablation tag '${tag}'"
            FAILED=1
            return 1
            ;;
    esac

    echo ""
    echo "=============================================================================="
    echo ">>> [STARTED]  ${tag} on ${ds} (PARAMS_JSON=${params_json}) at $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================================================================="

    if [ -n "${peak_w}" ]; then
        DATASET_TARGET="${ds}" \
        PARAMS_JSON="${params_json}" \
        ABLATION_TAG="${tag}" \
        V9_USE_MULTISCALE="0" \
        V11_USE_RMS_REVIN="${use_revin}" \
        V11_USE_STRETCHED_GATE="${use_sgate}" \
        V11_BALANCED_HUBER="${use_bhuber}" \
        V10_USE_ZERO_INFLATED="${use_zi}" \
        V9_NON_NEGATIVE="${use_nn}" \
        V9_USE_EEO="${use_eeo}" \
        V9_USE_ORTHO="${use_ortho}" \
        V9_PEAK_WEIGHT="${peak_w}" \
        V9_UNDER_ASYM="${under_a}" \
        python -u 00_tfm_custom_pytorch.py
    else
        DATASET_TARGET="${ds}" \
        PARAMS_JSON="${params_json}" \
        ABLATION_TAG="${tag}" \
        V9_USE_MULTISCALE="0" \
        V11_USE_RMS_REVIN="${use_revin}" \
        V11_USE_STRETCHED_GATE="${use_sgate}" \
        V11_BALANCED_HUBER="${use_bhuber}" \
        V10_USE_ZERO_INFLATED="${use_zi}" \
        V9_NON_NEGATIVE="${use_nn}" \
        V9_USE_EEO="${use_eeo}" \
        V9_USE_ORTHO="${use_ortho}" \
        python -u 00_tfm_custom_pytorch.py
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
    PARAMS_FILE=$(resolve_params_json "${ds}")
    if [ -z "${PARAMS_FILE}" ] || [ ! -f "${PARAMS_FILE}" ]; then
        echo "FATAL ERROR: Required v11 PARAMS_JSON not found for dataset '${ds}'!"
        exit 1
    fi
    echo "Resolved v11 PARAMS_JSON for ${ds}: ${PARAMS_FILE}"

    for abl in ${ABLATIONS}; do
        run_ablation "${ds}" "${PARAMS_FILE}" "${abl}"
    done
done

TOTAL_END=$(date +%s)
TOTAL_DIFF=$((TOTAL_END - TOTAL_START))
TOTAL_HOURS=$((TOTAL_DIFF / 3600))
TOTAL_MIN=$(((TOTAL_DIFF % 3600) / 60))

echo "=============================================================================="
if [ ${FAILED} -eq 0 ]; then
    echo ">>> MODEL 00 v11 ABLATION STUDY COMPLETED SUCCESSFULLY"
else
    echo ">>> MODEL 00 v11 ABLATION STUDY COMPLETED WITH FAILURES"
fi
echo "Total Elapsed Time  : ${TOTAL_HOURS}h ${TOTAL_MIN}m (${TOTAL_DIFF}s)"
echo "Finished at         : $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="

exit ${FAILED}
