# Triton Server TensorRT Conversion System

A complete pipeline for converting ONNX models to TensorRT format and serving them with NVIDIA Triton Inference Server.

## Feature (why need to use this?)
1. Prepared Docker and everything is automatic
2. No need manual steps
3. Easy for deployment !

What you need to do is to read the instruction and follow it ! 

## 🚀 Quick Start

For steps and screenshot, please take a look here: 
https://docs.google.com/document/d/1lc7Hb76LdmS9wR1vAlQuWGMgIJ4ZJHELgi2I3BqzZRI/edit?usp=sharing 

### Prerequisites

1. **NVIDIA GPU** with CUDA support
2. **Docker** with NVIDIA Container Runtime
3. **Models prepared** in `models_onnx/` directory

### 1. Interactive Conversion (Recommended)
```bash
./convert.sh
```
- Select models using interactive checklist: based on provided folder
- Automatically handles conversion and structuring 
- Provides progress feedback and logging


### 2. Start Triton Server
```bash
# Default port (18000)
./run.sh

# Custom port
./run.sh 19000
```

### 3. Stop Server
```bash
./stop.sh
```


## 📋 Overview

This system provides a streamlined workflow to:
1. **Convert ONNX models** to optimized TensorRT engines (.plan files)
2. **Structure models** for Triton Server compatibility
3. **Serve models** with high-performance inference capabilities

### System Architecture

```
models_onnx/               # Source ONNX models with conversion configs
├── age/
│   ├── age_nchw.onnx     # Model file
│   ├── config.pbtxt      # Triton configuration
│   └── convert.sh        # TensorRT conversion script
├── arcface/
├── emotion/
└── ...

models_tensorrt/           # Generated Triton-ready models
├── age/
│   ├── 1/
│   │   └── model.plan    # TensorRT engine
│   └── config.pbtxt      # Triton configuration
└── ...

logs/                      # Conversion and serving logs
```


## 📚 Detailed Usage

### Model Preparation

Each model folder in `models_onnx/` must contain:

1. **ONNX Model File** (`.onnx`)
2. **Conversion Script** (`convert.sh`)
3. **Triton Configuration** (`config.pbtxt`)

#### Example Model Structure
```
models_onnx/your_model/
├── your_model.onnx        # ONNX model file
├── convert.sh             # TensorRT conversion parameters
└── config.pbtxt           # Triton server configuration
```

#### Sample `convert.sh`
```bash
#!/bin/bash
/usr/src/tensorrt/bin/trtexec --onnx=your_model.onnx \
    --saveEngine=model.plan \
    --useCudaGraph \
    --workspace=4096 \
    --fp16                 # Optional: Enable FP16 precision
```

#### Sample `config.pbtxt`
```bash
name: "your_model"
platform: "tensorrt_plan"
max_batch_size: 1

input [
  {
    name: "input"
    data_type: TYPE_FP32
    dims: [ 3, 224, 224 ]
  }
]

output [
  {
    name: "output"
    data_type: TYPE_FP32
    dims: [ 1000 ]
  }
]
```

### Conversion Process

#### Step 1: ONNX to TensorRT Conversion

The `_1_convert_all_to_tensorrt.sh` script:
- Runs TensorRT conversion in NVIDIA Docker container
- Uses model-specific `convert.sh` configuration
- Generates optimized `.plan` files
- Saves detailed logs for debugging

**Key Features:**
- **GPU Memory Optimization**: Configurable workspace size
- **CUDA Graph Support**: Reduced kernel launch overhead  
- **Precision Control**: FP32/FP16/INT8 support
- **Batch Processing**: Handles multiple ONNX files per model

#### Step 2: Triton Structure Creation

The `_2_create_structure_triton.sh` script:
- Creates Triton-compliant directory structure
- Copies TensorRT engines to version folders
- Preserves model configurations

**Generated Structure:**
```
models_tensorrt/model_name/
├── 1/                     # Version directory
│   └── model.plan         # TensorRT engine
└── config.pbtxt           # Triton configuration
```

### Server Operation

#### Starting the Server

The `run.sh` script provides flexible server startup:

```bash
# Basic usage
./run.sh [HTTP_PORT]

# Examples
./run.sh          # HTTP:18000, GRPC:18001, Metrics:18002
./run.sh 19000    # HTTP:19000, GRPC:19001, Metrics:19002
```


## How to add new models

To add new models:
1. Create model directory in `models_onnx/`
2. Add ONNX model file
3. Create appropriate `convert.sh` and `config.pbtxt`
4. Test conversion and serving
