#!/bin/bash
echo "========================================"
echo "Iris Classification AI - Starting..."
echo "========================================"
echo ""
echo "Installing requirements..."
pip3 install -r requirements.txt
echo ""
echo "Starting Streamlit app..."
streamlit run app.py