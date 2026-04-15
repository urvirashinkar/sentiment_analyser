#!/bin/bash

echo "Starting NeuroSent..."

# Install requirements
echo "Ensuring dependencies are met..."
python3 -m pip install -q -r requirements.txt

# Run backend
echo "Starting FastAPI backend server using the model from ./xlm-roberta-hinglish..."
echo "Please visit http://localhost:8000 in your browser."
uvicorn app:app --reload
