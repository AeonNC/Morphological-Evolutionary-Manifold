#!/bin/bash
# MEM Colab Setup Script
# Research Use Only. Not validated for clinical diagnosis.

set -e

echo "============================================"
echo "MEM: Morphological Evolutionary Manifold"
echo "Research Use Only"
echo "============================================"

# Check Python version
PYTHON_VERSION=$(python --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

# Install dependencies
echo "Installing dependencies..."
pip install -e ".[dev]"

# Verify installation
echo "Verifying installation..."
python -c "import mem; print(f'MEM version: {mem.__version__}')"
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"

# Run smoke tests
echo "Running smoke tests..."
python -m pytest tests/smoke/ -v --tb=short

echo "============================================"
echo "Setup complete!"
echo "Research Use Only. Not validated for clinical diagnosis."
echo "============================================"
