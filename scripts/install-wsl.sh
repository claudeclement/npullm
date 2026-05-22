#!/bin/bash
# npullm WSL Installation Script
# Run in WSL2 terminal: bash install-wsl.sh
#
# IMPORTANT: Before running this, install the Intel NPU driver from Windows:
#   1. Visit https://www.intel.com/content/www/us/en/download/center/
#   2. Search for "Intel AI Boost Driver" for your system
#   3. Install and reboot
# Without the driver, the NPU will not be detected by OpenVINO.

set -e

echo "=== npullm WSL Setup ==="
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python3 not found. Install with: sudo apt install python3 python3-pip python3-venv"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1)
echo "[OK] Python: $PYTHON_VERSION"

# Check pip
if ! command -v pip3 &> /dev/null; then
    echo "[ERROR] pip3 not found. Install with: sudo apt install python3-pip"
    exit 1
fi

# Create virtual environment
VENV_DIR="/home/xluna/.npullm/venv"
if [ ! -d "$VENV_DIR" ]; then
    echo ""
    echo "Creating virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# Upgrade pip to a compatible version (avoid pip 26.x which has setuptools bugs)
echo "Upgrading pip..."
pip3 install --upgrade pip==24.3.1 setuptools==75.8.0 wheel 2>&1

# Install core dependencies
echo ""
echo "Installing dependencies..."
pip3 install fastapi uvicorn openvino transformers torch optimum tokenizers \
    huggingface_hub onnx psutil requests 2>&1

# Check OpenVINO NPU detection
echo ""
echo "Checking OpenVINO..."
NPU_DETECTED=$(python3 -c "import openvino as ov; print('NPU' in ov.Core().available_devices)" 2>/dev/null || echo "false")

if [ "$NPU_DETECTED" = "true" ]; then
    echo "[OK] NPU detected by OpenVINO"
    python3 -c "import openvino as ov; core = ov.Core(); print('  Devices:', core.available_devices)"
else
    echo "[WARN] NPU NOT detected by OpenVINO"
    echo "  This is expected if you haven't installed the Intel NPU driver yet."
    echo ""
    echo "  To enable NPU support:"
    echo "    1. Boot into Windows"
    echo "    2. Install Intel AI Boost Driver from:"
    echo "       https://www.intel.com/content/www/us/en/download/center/"
    echo "    3. Reboot Windows, then reboot WSL (wsl --shutdown)"
    echo "    4. Run this script again"
    echo ""
    echo "  Without the NPU driver, inference will fall back to CPU."
fi

# Install npullm (non-editable, since pip editable has issues with Python 3.14)
echo ""
echo "Installing npullm..."
cd /home/xluna/repos/npu

# Create .pth file for development mode (avoids pip editable install bugs)
PYTHON_SITE=$(python3 -c "import site; print(site.getsitepackages()[0])")
mkdir -p "$PYTHON_SITE"
echo "/home/xluna/repos/npu" > "$PYTHON_SITE/npullm.pth"

# Create CLI entry point
PYTHON_BIN=$(dirname $(which python3))
cat > "$PYTHON_BIN/npullm" << 'EOF'
#!/usr/bin/env python3
import sys
import os

# Add the npullm package directory to the path
repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

from npullm.cli import main

if __name__ == "__main__":
    sys.exit(main() or 0)
EOF
chmod +x "$PYTHON_BIN/npullm"

echo "[OK] npullm installed"
echo "  CLI entry point: $PYTHON_BIN/npullm"

echo ""
echo "=== Installation Complete ==="
echo ""
echo "Next steps:"
echo "  1. Start server:  npullm serve"
echo "  2. Pull model:    npullm pull llama3.1"
echo "  3. Chat:          npullm chat llama3.1"
echo ""
echo "  To verify NPU detection after installing the Windows driver:"
echo "    npullm status"
echo ""
