# Neural Network That Converts Handwritten Diagrams to Executable Code

This project implements a prototype pipeline that converts a hand-drawn flowchart-style diagram into structured Python code.

## Components

- Synthetic dataset generator for simple shapes (`generate_dataset.py`)
- Small CNN classifier for shape recognition (`model.py`, `train.py`)
- OpenCV-based contour and arrow detection with skeletonization (`utils.py`, `infer.py`)
- EasyOCR-based text extraction from nodes
- Graph construction and structured code generation (assignments, `if`/`while`)

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
