#!/bin/bash
# MEM Smoke Test Script
# Research Use Only. Not validated for clinical diagnosis.

set -e

echo "Running MEM smoke tests..."
python -m pytest tests/smoke/ -v --tb=short

echo "Smoke tests complete!"
