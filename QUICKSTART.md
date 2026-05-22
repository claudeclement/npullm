# npullm Windows Setup Guide

## Prerequisites

1. **Intel AI Boost Driver** (Windows)
   - Download from [Intel Download Center](https://www.intel.com/content/www/us/en/download/center/)
   - Search for "Intel AI Boost Driver" for your system
   - Install and reboot

2. **OpenVINO Runtime** (Windows)
   - Download from [OpenVINO Toolkit](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/download.html)
   - Install to `C:\OpenVINO\`

3. **Python 3.10-3.12** (Windows)
   - Download from [python.org](https://www.python.org/downloads/)
   - Ensure "Add Python to PATH" is checked during installation

## Installation

### 1. Clone the repository
```powershell
cd C:\Users\YourName\repos
git clone https://github.com/yourusername/npullm.git
cd npullm
```

### 2. Create virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```powershell
# Install OpenVINO
pip install openvino

# Install optimum-intel for model conversion
pip install optimum[openvino] optimum-intel

# Install transformers and torch
pip install transformers torch

# Install server dependencies
pip install fastapi uvicorn huggingface_hub tokenizers requests psutil
```

### 4. Verify NPU detection
```powershell
python -c "import openvino as ov; print(ov.Core().available_devices)"
# Should show: ['CPU', 'NPU'] or ['CPU', 'GPU', 'NPU']
```

## Running npullm

### Start the server
```powershell
.venv\Scripts\Activate.ps1
python -m npullm.server
```

Or use the CLI:
```powershell
.venv\Scripts\Activate.ps1
python -m npullm.cli serve
```

### Pull a model
```powershell
python -m npullm.cli pull qwen2.5
```

### Run inference
```powershell
python -m npullm.cli run qwen2.5 "Hello, world!"
```

### Interactive chat
```powershell
python -m npullm.cli chat qwen2.5
```

## Troubleshooting

### NPU not detected
1. Verify Intel AI Boost driver is installed on Windows
2. Run `wsl --shutdown` if you were using WSL
3. Check OpenVINO sees the NPU:
   ```powershell
   python -c "import openvino as ov; print(ov.Core().available_devices)"
   ```

### Model conversion fails
- Ensure `optimum-cli` is installed: `pip install optimum[openvino]`
- GGUF conversion requires both `optimum-cli export onnx` and `ovc` tools
- ONNX models can be converted directly with `ovc`

### Server won't start
- Check port 8188 is available: `netstat -ano | findstr :8188`
- Try a different port: `python -m npullm.server --port 8080`

## Performance Tips

- **Model size**: NPU excels with larger models (7B+). Small models may not show significant speedup.
- **Quantization**: Q4_K_M or Q8_0 quantized models offer the best balance of speed and quality.
- **Batch size**: Set `npu.num_requests` to 4 in config for better throughput.
- **Temperature**: Lower temperatures (0.1-0.5) produce more deterministic output.
- **RAM**: Your 256GB RAM is excellent for running large models without memory pressure.

## API Usage

Once the server is running, use these endpoints:

```powershell
# Health check
curl http://127.0.0.1:8188/api/health

# List models
curl http://127.0.0.1:8188/api/tags

# Generate text
curl http://127.0.0.1:8188/api/generate -d '{"model": "qwen2.5", "prompt": "Hello!"}'

# Chat completion
curl http://127.0.0.1:8188/api/chat -d '{"model": "qwen2.5", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Integration

### With Ollama CLI
```powershell
$env:OLLAMA_HOST="http://127.0.0.1:8188"
ollama run qwen2.5 "Hello"
```

### With Python (openai SDK)
```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8188/v1", api_key="npullm")
response = client.chat.completions.create(
    model="qwen2.5",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

### With Python (litellm)
```python
import litellm
response = litellm.completion(
    model="ollama/qwen2.5",
    messages=[{"role": "user", "content": "Hello!"}],
    api_base="http://127.0.0.1:8188"
)
print(response.choices[0].message.content)
```
