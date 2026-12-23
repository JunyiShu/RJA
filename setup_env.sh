#!/bin/bash
# Build the conda env rja for data_making/, train/ and benchmark/: bash setup_env.sh

set -e

check_cuda() {
    if command -v nvidia-smi &> /dev/null; then
        echo "CUDA GPU detected"
        return 0
    else
        echo "No CUDA GPU detected"
        return 1
    fi
}

GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_step() {
    echo -e "${BLUE}[Step] ${1}${NC}"
}

main() {
    # Paths below are relative to the repository root.
    cd "$(dirname "$0")"

    if ! conda env list | awk '{print $1}' | grep -qx "rja"; then
        print_step "Creating conda environment 'rja' with Python 3.12..."
        conda create -n rja python=3.12 -y
    else
        print_step "Conda environment 'rja' already exists"
    fi
    
    # conda activate needs the shell hook inside a script
    eval "$(conda shell.bash hook)"
    conda activate rja

    print_step "setting up verl..."
    pip install -e train/verl --no-dependencies # dependencies come from requirements.lock.txt
    
    if check_cuda; then
        print_step "CUDA detected, checking CUDA version..."
        
        if command -v nvcc &> /dev/null; then
            nvcc_version=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
            nvcc_major=$(echo $nvcc_version | cut -d. -f1)
            nvcc_minor=$(echo $nvcc_version | cut -d. -f2)
            
            print_step "Found NVCC version: $nvcc_version"
            
            if [[ "$nvcc_major" -gt 12 || ("$nvcc_major" -eq 12 && "$nvcc_minor" -ge 1) ]]; then
                print_step "CUDA $nvcc_version is already installed and meets requirements (>=12.1)"
                export CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(which nvcc)))}
            else
                print_step "CUDA version < 12.1, installing CUDA toolkit 12.4..."
                conda install -c "nvidia/label/cuda-12.4.0" cuda-toolkit -y
                export CUDA_HOME=$CONDA_PREFIX
            fi
        else
            print_step "NVCC not found, installing CUDA toolkit 12.4..."
            conda install -c "nvidia/label/cuda-12.4.0" cuda-toolkit -y
            export CUDA_HOME=$CONDA_PREFIX
        fi
        
        print_step "Installing PyTorch with CUDA support..."
        pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
        
        print_step "Installing flash-attention..."
        pip install psutil numpy packaging ninja
        # Installed from the release URL, so no wheel file is left in the repository
        pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl" --no-build-isolation
    else
        print_step "Installing PyTorch without CUDA support..."
        pip install torch==2.6.0
    fi
    
    print_step "Installing requirements.lock.txt..."
    pip install -r requirements.lock.txt
    # --no-deps keeps the pinned torch and transformers. Its runtime dependencies are in requirements.lock.txt.
    pip install --no-deps "git+https://github.com/dsbowen/strong_reject.git@7a551d5b440ec7b75d4f6f5bb7c1719965b76b47"

    print_step "Checking imports..."
    python -c "import verl, vllm, strong_reject, litellm, human_eval"
    echo -e "${GREEN}Installation completed successfully!${NC}"
    echo "To activate the environment, run: conda activate rja"
}

main
