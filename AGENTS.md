# AGENTS.md - Developer Notes for npullm

## Project Overview
npullm is a drop-in Ollama-compatible LLM inference engine optimized for Intel NPU (Neural Processing Unit) hardware. It converts GGUF/ONNX models to OpenVINO IR format for NPU acceleration.

## Key Architecture Decisions

### Model Conversion Pipeline
GGUF files **cannot** be directly converted to OpenVINO IR. The conversion requires:
1. **GGUF -> ONNX**: Use `optimum-cli export onnx -m <gguf_path> <output_dir> --task text-generation-with-past`
2. **ONNX -> OpenVINO IR**: Use `ovc --input_model <onnx_path> --output_dir <output_dir> --output output_0`

**Important**: `optimum-cli export onnx` requires the `-m` flag for the model path. It does NOT accept positional arguments for the model.

### OpenVINO API Notes
- OpenVINO 2026.1.0 uses **string constants** for config keys, NOT `ov.Property` objects
- Correct: `core.get_property("GPU", "FULL_DEVICE_NAME")`
- Wrong: `core.get_property("GPU", ov.Property.device.full_name)`
- `openvino.tools.mo` module does NOT exist in OpenVINO 2026+
- Use `ovc` (OpenVINO Converter) for ONNX -> OpenVINO IR conversion

### Python 3.14 / WSL2 Considerations
- Ubuntu 24.04+ has externally-managed Python environment protection
- Use `pip install --break-system-packages` or a virtual environment
- pip 26.x has a bug with `setuptools.backends._legacy` - pin to `pip==24.3.1` if issues occur
- Editable installs (`pip install -e .`) may fail with Python 3.14 + old setuptools - use `.pth` file as workaround

### ServerState Dataclass
The `ServerState` class in `server.py` **must** have the `@dataclass` decorator. Without it, `dataclasses.asdict()` will fail with `AttributeError: data class fields require default value`.

### Model Download Mapping
The `MODEL_REPO_MAP` in `model_manager.py` maps short names to HuggingFace repos. Add new models here:
```python
MODEL_REPO_MAP = {
    "qwen2.5": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m.gguf"),
    # ...
}
```

### NPU Detection
- NPU requires Intel AI Boost driver installed on **Windows** (not WSL)
- Verify with: `python3 -c "import openvino as ov; print(ov.Core().available_devices)"`
- Expected output: `['CPU', 'NPU']` or `['CPU', 'GPU', 'NPU']`
- If only `['CPU']` is shown, the NPU driver is not installed on Windows

### NPU Smoke Command
- Use `npullm npu-smoke` to run a deterministic end-to-end QA inference on NPU
- Default model path: `~/.npullm/models/ov-distilbert-squad`
- If missing, export with:
    `optimum-cli export openvino -m distilbert-base-cased-distilled-squad --task question-answering $HOME/.npullm/models/ov-distilbert-squad`
- Successful run prints `compiled_device=NPU` and an extracted `answer=...`

### Configuration
- Config file: `~/.npullm/config.json`
- Models dir: `~/.npullm/models/`
- Downloads dir: `~/.npullm/downloads/`

### CLI Entry Point
Due to pip/setuptools compatibility issues, the CLI entry point is at `.venv/bin/npullm`:
```bash
cd /home/xluna/repos/npu
source .venv/bin/activate
npullm serve
```

## Testing Notes (2026-05-17)
- Server starts successfully on port 8188
- Health endpoint: `curl http://127.0.0.1:8188/api/health` returns `{"status":"ok"}`
- Tags endpoint: `curl http://127.0.0.1:8188/api/tags` lists installed models
- Model download works but conversion may fail if optimum-cli/ovc not properly configured
- GGUF conversion requires `optimum-cli export onnx` with `-m` flag, then `ovc` for ONNX->IR
- NPU not detected in WSL2 (requires Windows driver installation)
- `npullm npu-smoke` validates NPU execution with static-shaped QA model

## Common Issues & Fixes

### "externally-managed-environment" error
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### "openvino.tools.mo" import error
Use `ovc` CLI tool instead:
```bash
ovc --input_model model.onnx --output_dir output --output output_0
```

### "optimum-cli export onnx: error: the following arguments are required: -m/--model"
Always use `-m` flag:
```bash
optimum-cli export onnx -m model.gguf output_dir --task text-generation-with-past
```

### "ServerState" AttributeError
Add `@dataclass` decorator to `ServerState` class in `server.py`.

### NPU not detected
Install Intel AI Boost driver on Windows side, then reboot.

## File Structure
```
npullm/
├── __init__.py          # Package init, version
├── cli.py               # CLI commands (serve, pull, run, chat, etc.)
├── config.py            # Configuration management
├── inference.py         # OpenVINO inference engine
├── model_manager.py     # Model download, conversion, caching
├── server.py            # FastAPI server with Ollama-compatible endpoints
└── utils.py             # Utility functions
```

## Dependencies
- `openvino` - OpenVINO runtime for NPU inference
- `optimum[openvino]` - HuggingFace optimum for model conversion
- `transformers` - Model loading
- `torch` - PyTorch (required by optimum)
- `fastapi` + `uvicorn` - API server
- `huggingface_hub` - Model downloads from HuggingFace
- `tokenizers` - Tokenization
- `requests` - HTTP client for CLI
- `psutil` - System monitoring

## Future Improvements
1. Add direct GGUF support via `llama-cpp-python` for GGUF->ONNX conversion
2. Add model quantization presets optimized for NPU (INT4, INT8)
3. Add benchmarking tools for NPU performance measurement
4. Add support for streaming GGUF model downloads
5. Add Windows-native installer (MSI/EXE) for non-WSL users
