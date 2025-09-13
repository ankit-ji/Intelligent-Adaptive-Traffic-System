#!/bin/bash

# Activate virtual environment if needed
# source /path/to/your/venv/bin/activate

# Install required packages
pip install ultralytics pyyaml

# Start training
python train_emergency_vehicle.py

# Deactivate virtual environment if used
# deactivate
