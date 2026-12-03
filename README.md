
# CUrator
  CUrator is an efficient LLM execution engine with optimized integration of CUDA libraries (cuBLAS and CUTLASS).

# Prerequisite Packages, Evaluated Models and GPUs

## **Prerequisite Packages**
- LLVM v10.0.0
- CUDA v11.4.4 (V100, RTX3090) and v12.0.0 (A6000, RTX4090, A100)
- CUDNN v8.9.7 (V100, RTX3090) and v8.9.5 (A6000, RTX4090, A100)
- gcc v11.4.0 or above
- CMake v3.18 or above
- Anaconda

__All the prerequisite packages should be installed in a default directory.__


__cuDNN library must be included in the CUDA library.__


## **Evaluated HuggingFace Models**
* BERT
  * gaunernst/bert-tiny-uncased
  * gaunernst/bert-mini-uncased
  * gaunernst/bert-small-uncased
  * gaunernst/bert-medium-uncased
  * bert-base-uncased
  * bert-large-uncased
* GPT2
  * gpt2
  * gpt2-medium
* Llama
  * openlm-research/open_llama_3b
  * meta-llama/Meta-Llama-3-8B-Instruct
  * meta-llama/Meta-Llama-3.2-1B

## **Evaluated GPU Architectures**
  - sm70: Tesla V100-DGXS-32GB
  - sm80: NVIDIA A100-SXM4-80GB
  - sm86: NVIDIA GeForce RTX 3090, NVIDIA RTX A6000
  - sm89: NVIDIA GeForce RTX 4090

# **CUrator Setup**

**Step 1**: Clone the CUrator repository on github:
```bash
git clone https://github.com/yoon5862/CUrator.git curator
```

**Step 2**: Follow the commands in your terminal, to install the Conda virtual environment:
```bash
cd curator
conda env create -f conda.yml --name curator
conda activate curator
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
```

**Step 3**: Configure CUrator before build:
```bash
cd ./tvm
mkdir build
cp ./cmake/config.cmake ./build
```
You can modify ./build/config.cmake file
```bash
set(USE_LLVM <path/to/llvm/bin>/llvm-config)
set(USE_CUDA <path/to/cuda>) # For example, /usr/lib/cuda-12.0
set(USE_CUTLASS ON) # OFF->ON
set(USE_CUBLAS ON) # OFF->ON
set(USE_CUDNN OFF) # OFF->ON
```

**Step 4**: Build CUrator:
```bash
cd ./build
cmake ..
make -j $(nproc)
```
When the build is successful, please set the PYTHONPATH on .bashrc
```bash
export PYTHONPATH=<path/to/curator>/tvm/python:$PYTHONPATH
```



# **Convert HuggingFace Model to ONNX model**

CUrator needs to convert the HuggingFace models to ONNX models:
```bash
cd <path/to/curator>/script
./create_model.sh > create_model.log
```

# **LLM Inference with CUrator**
Perform the end-to-end LLM inference and measure the TTFT time on NVIDIA GeForce RTX 4090:
```bash
cd <path/to/curator>/script

# Single Precision Evaluation
./profile_single.sh 89 ./cutlass_rtx4090 > profile_single.log \\ The './cutlass_rtx4090' directory is in '<path/to/curator>/LLM'
./curator_single.sh 89 ./cutlass_rtx4090 > curator_single.log

# Half Precision Evaluation
./profile_half.sh 89 ./cutlass_rtx4090 > profile_half.log \\ The './cutlass_rtx4090' directory is in '<path/to/curator>/LLM'
./curator_half.sh 89 ./cutlass_rtx4090 > curator_half.log
```

# **Citation**

If you use CUrator for your research, please cite our paper:

```bash
@inproceedings{CGO25_CUrator,
author = {Lee, Yoon Noh and Yu, Yongseung and Park, Yongjun},
title = {CUrator: An Efficient LLM Execution Engine with Optimized Integration of CUDA Libraries},
year = {2025},
isbn = {9798400712753},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3696443.3708944},
doi = {10.1145/3696443.3708944},
pages = {209–224},
numpages = {16},
location = {Las Vegas, NV, USA},
series = {CGO '25}
}
```


