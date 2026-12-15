# Panorama Stitching Pipeline

Pure NumPy implementation of a multi-image panorama stitching pipeline and experiment suite (**E1–E9**).

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run all experiments & stitching:**
   Simply run the command below from the repository root directory — all experiments (**E1–E9**) and output images will be generated automatically in `./exp_outputs` using the default paths:
   ```bash
   python main.py
   ```

## Optional Arguments

If you want to run a specific experiment individually:
```bash
python main.py --exp E1      # Options: all, E1, E2, E3, E4, E5_E8, E7, E9
```
