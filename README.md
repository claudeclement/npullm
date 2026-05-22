# npullm - Local LLM Inference on Intel NPU

A drop-in replacement for Ollama that leverages your **Intel NPU** (Neural Processing Unit)
for accelerated local LLM inference. Optimized for Intel Core Ultra (Series 2) processors
with Intel AI Boost technology.

## Features

- **Intel NPU Acceleration** - Runs LLM inference on your NPU for energy-efficient, fast generation
- **Ollama-Compatible API** - Drop-in replacement: works with any Ollama-compatible client
- **Model Hub Integration** - Download models directly from Hugging Face
- **Automatic Conversion** - Converts GGUF/ONNX models to OpenVINO IR format automatically
- **Multi-Device Fallback** - Falls back to GPU/CPU if NPU is unavailable
- **Interactive Chat** - Built-in CLI chat interface
- **Streaming Support** - Real-time token streaming for chat applications

## System Requirements

- **CPU**: Intel Core Ultra (Series 2) with Intel AI Boost NPU
- **RAM**: 16GB+ (256GB on your system - excellent!)
- **OS**: Windows 11 24H2+ with WSL2, or Ubuntu 24.04+
- **Storage**: 10GB+ for models and cache

### ⚠️ Critical: Intel NPU Driver (Windows Side)

**The NPU will NOT work until you install the Intel AI Boost driver on Windows.**

This is the single most important prerequisite:

1. Boot into **Windows** (not WSL)
2. Visit [Intel Download Center](https://www.intel.com/content/www/us/en/download/center/)
3. Search for **"Intel AI Boost Driver"** for your specific system
4. Download and install the driver
5. **Reboot Windows**
6. In WSL, run `wsl --shutdown` then restart WSL

Verify the NPU is detected:
```bash
python3 -c "import openvino as ov; print(ov.Core().available_devices)"
# Should show ['CPU', 'NPU'] or similar
```

If NPU is not listed, the driver is not installed or not loaded.

## Quick Start

### 1. Install Intel NPU Drivers (Windows)

Run the PowerShell setup script:

```powershell
# Run as Administrator
.\scripts\setup-windows.ps1
```

Or manually:
1. Install the **Intel AI Boost Driver** from [Intel ARK](https://ark.intel.com)
2. Install **OpenVINO Runtime** for Windows
3. Verify NPU detection: `npullm status`

### 2. Install npullm

```bash
# In WSL terminal
cd /home/xluna/repos/npu
pip install -e .
```

Or with pipx:
```bash
pipx install -e .
```

### 3. Start the Server

```bash
npullm serve
```

The server starts on `http://127.0.0.1:8188` by default.

### 4. Pull a Model

```bash
npullm pull llama3.1
npullm pull mistral
npullm pull qwen2.5:7b
npullm pull gemma2:2b
```

### 5. Run Inference

**One-shot generation:**
```bash
npullm run llama3.1 "Explain quantum computing in simple terms"
```

**Interactive chat:**
```bash
npullm chat llama3.1
```

**NPU smoke test (question answering on NPU):**
```bash
npullm npu-smoke
```

If the default QA model is missing, export it first:
```bash
optimum-cli export openvino -m distilbert-base-cased-distilled-squad \
  --task question-answering $HOME/.npullm/models/ov-distilbert-squad
```

**Via API (curl):**
```bash
curl http://127.0.0.1:8188/api/generate \
  -d '{"model": "llama3.1", "prompt": "Hello!", "stream": true}'
```

**Via API (chat):**
```bash
curl http://127.0.0.1:8188/api/chat \
  -d '{"model": "llama3.1", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Commands Reference

| Command | Description |
|---------|-------------|
| `npullm serve` | Start the API server |
| `npullm pull <name>` | Download a model from Hugging Face |
| `npullm list` | List installed models |
| `npullm rm <name>` | Remove a model |
| `npullm show <name>` | Show model information |
| `npullm run <model> <prompt>` | Run inference |
| `npullm chat <model>` | Interactive chat |
| `npullm npu-smoke` | Run end-to-end NPU QA smoke test |
| `npullm status` | Show NPU status and device info |
| `npullm info` | Show detailed system information |
| `npullm config show` | Show configuration |
| `npullm config set <key> <value>` | Set a configuration value |
| `npullm config reset` | Reset configuration |

## Configuration

Configuration is stored in `~/.npullm/config.json`:

```json
{
  "npu": {
    "device": "NPU",
    "num_threads": 0,
    "num_requests": 4,
    "max_batch_size": 1,
    "cache_dir": "",
    "throughput": "LATENCY",
    "precision": "FP32"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8188,
    "workers": 1,
    "max_concurrent": 8
  },
  "models": {
    "models_dir": "~/.npullm/models",
    "download_dir": "~/.npullm/downloads",
    "cache_dir": "~/.npullm/cache",
    "auto_convert": true
  }
}
```

Set values via CLI:
```bash
npullm config set server.port 8080
npullm config set npu.device GPU
```

## Supported Models

| Model Name | Hugging Face Repo | Size |
|------------|-------------------|------|
| `llama3.1` | bartowski/Llama-3.1-8B-GGUF | 8B params |
| `llama3.1:70b` | bartowski/Llama-3.1-70B-GGUF | 70B params |
| `llama3.2` | bartowski/Llama-3.2-3B-GGUF | 3B params |
| `llama3.2:1b` | bartowski/Llama-3.2-1B-GGUF | 1B params |
| `llama3.3` | bartowski/Llama-3.3-70B-Instruct-GGUF | 70B params |
| `mistral` | bartowski/Mistral-7B-Instruct-v0.3-GGUF | 7B params |
| `gemma2` | bartowski/gemma-2-9b-it-GGUF | 9B params |
| `gemma2:2b` | bartowski/gemma-2-2b-it-GGUF | 2B params |
| `phi3` | microsoft/Phi-3-mini-4k-instruct-gguf | 3.8B params |
| `qwen2.5` | Qwen/Qwen2.5-7B-Instruct-GGUF | 7B params |
| `qwen2.5:14b` | Qwen/Qwen2.5-14B-Instruct-GGUF | 14B params |
| `qwen2.5:32b` | Qwen/Qwen2.5-32B-Instruct-GGUF | 32B params |
| `deepseek-r1` | deepseek-ai/DeepSeek-R1-Distill-Qwen-7B-GGUF | 7B params |

You can also use any Hugging Face repo ID directly:
```bash
npullm pull bartowski/Llama-3.1-8B-GGUF
```

## Ollama-Compatible API

npullm implements the full Ollama API. You can use it as a drop-in replacement:

### With `ollama` CLI (set API URL):
```bash
OLLAMA_HOST=http://127.0.0.1:8188 ollama run llama3.1 "Hello"
```

### With `litellm`:
```python
import litellm
response = litellm.completion(
    model="ollama/llama3.1",
    messages=[{"role": "user", "content": "Hello!"}],
    api_base="http://127.0.0.1:8188"
)
```

### With `langchain`:
```python
from langchain_ollama import ChatOllama
chat = ChatOllama(model="llama3.1", base_url="http://127.0.0.1:8188")
response = chat.invoke("Hello!")
```

### With `openai` Python SDK:
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8188/v1", api_key="npullm")
response = client.chat.completions.create(
    model="llama3.1",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/version` | GET | Server version |
| `/api/tags` | GET | List models |
| `/api/pull` | POST | Download a model |
| `/api/delete` | POST | Delete a model |
| `/api/show` | POST | Show model info |
| `/api/generate` | POST | Text generation |
| `/api/chat` | POST | Chat completion |

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    npullm                            │
│                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │   CLI    │  │   API    │  │   Model Manager  │  │
│  │ (npullm) │  │ (FastAPI)│  │                  │  │
│  └────┬─────┘  └────┬─────┘  └────────┬─────────┘  │
│       │              │                  │            │
│       └──────────────┼──────────────────┘            │
│                      │                               │
│              ┌───────▼────────┐                      │
│              │ Inference      │                      │
│              │ Engine         │                      │
│              │ (OpenVINO)     │                      │
│              └───────┬────────┘                      │
│                      │                               │
│              ┌───────▼────────┐                      │
│              │   Intel NPU    │                      │
│              │   (AI Boost)   │                      │
│              └────────────────┘                      │
└─────────────────────────────────────────────────────┘
```

## Troubleshooting

### NPU not detected
```bash
# Check if OpenVINO sees the NPU
python3 -c "import openvino as ov; print(ov.Core().available_devices)"

# Should show ['CPU', 'GPU', 'NPU'] or similar
```

### Model conversion fails
```bash
# Check if optimum-cli and ovc are available
optimum-cli --help
ovc --help

# If not installed:
pip install optimum[openvino]

# Note: GGUF conversion requires a two-step process:
# 1. GGUF -> ONNX: optimum-cli export onnx -m <gguf_path> <output_dir>
# 2. ONNX -> OpenVINO: ovc --input_model <onnx_path> --output_dir <output_dir>
```

# Note on GGUF conversion:
# optimum-cli export onnx requires the -m flag for the model path.
# ovc (OpenVINO Converter) handles ONNX -> OpenVINO IR conversion.
# Both tools must be installed for GGUF models to work.

### Low NPU utilization
- Try larger models (8B+) for better NPU utilization
- Reduce temperature for more deterministic output
- Check NPU driver version: `npullm info`

### Verify NPU inference path quickly
```bash
npullm npu-smoke
```

Expected output includes:
- `compiled_device=NPU`
- `answer=...`

You can override question/context/model path:
```bash
npullm npu-smoke \
  --question "What is Intel AI Boost?" \
  --context "Intel AI Boost is the NPU integrated in Intel Core Ultra processors." \
  --model-dir $HOME/.npullm/models/ov-distilbert-squad
```

### Server won't start
```bash
# Check port availability
npullm status

# Try different port
npullm serve --port 8080
```

## Development

```bash
# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
ruff check --fix .
ruff format .
```

## Performance & Benchmarking

### Expected NPU Performance (Intel Core Ultra 9 Series 2)
| Model Size | NPU (tokens/s) | CPU (tokens/s) | Speedup |
|------------|----------------|----------------|---------|
| 1B-3B      | ~40-60         | ~15-25         | 2-3x    |
| 7B         | ~20-35         | ~8-12          | 2-3x    |
| 8B+        | ~15-25         | ~5-10          | 2-3x    |

### Performance Tips
- **Model size matters**: NPU excels with larger models (7B+). Small models may not benefit as much.
- **Quantization**: Q4_K_M or Q8_0 quantized models offer the best balance of speed and quality.
- **Batch size**: Set `npu.num_requests` in config to 4 for better throughput with concurrent requests.
- **Temperature**: Lower temperatures (0.1-0.5) produce more deterministic output for technical tasks.
- **Context window**: Larger context windows increase memory usage on NPU (256GB RAM is plenty for this).

### Benchmarking
```bash
# Benchmark a model
npullm benchmark llama3.1 --prompt "Write a short story about AI" --iterations 5

# Compare device performance
npullm benchmark llama3.1 --device CPU --iterations 5
npullm benchmark llama3.1 --device NPU --iterations 5
```

## License

MIT License
