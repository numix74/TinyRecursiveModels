#!/bin/bash

# TRM HFT Quick Start Script
# This script demonstrates the complete pipeline for training TRM on HFT data

set -e  # Exit on error

echo "=================================="
echo "TRM for HFT - Quick Start"
echo "=================================="
echo ""

# Step 1: Generate sample data
echo "Step 1/4: Generating synthetic orderbook data..."
python dataset/generate_sample_hft_data.py \
  --output data/hft-raw/synthetic_orderbook.csv \
  --symbols AAPL GOOGL MSFT TSLA AMZN \
  --n-steps 10000 \
  --n-levels 5 \
  --seed 42

echo ""
echo "✓ Sample data generated"
echo ""

# Step 2: Build TRM dataset
echo "Step 2/4: Building TRM dataset from orderbook data..."
python -m dataset.build_hft_dataset \
  --input-file data/hft-raw/synthetic_orderbook.csv \
  --output-dir data/hft-dataset \
  --lookback-steps 100 \
  --prediction-horizon 10 \
  --orderbook-levels 5 \
  --price-bins 100 \
  --volume-bins 50 \
  --num-aug 5 \
  --price-change-threshold 0.0001 \
  --max-examples-per-symbol 5000 \
  --seed 42

echo ""
echo "✓ Dataset built successfully"
echo ""

# Step 3: Train model (short demo training)
echo "Step 3/4: Training TRM model (demo - short run)..."
echo "Note: For production, increase epochs and use multi-GPU training"
echo ""

python pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-dataset]" \
  global_batch_size=128 \
  lr=5e-5 \
  epochs=1000 \
  eval_interval=500 \
  +run_name=hft_quickstart_demo \
  ema=True \
  evaluators="[]"

echo ""
echo "✓ Training complete"
echo ""

# Step 4: Summary
echo "Step 4/4: Setup complete!"
echo ""
echo "=================================="
echo "Next Steps:"
echo "=================================="
echo ""
echo "1. Check training logs in: logs/"
echo "2. View checkpoints in: checkpoints/hft_quickstart_demo/"
echo "3. For full training, run:"
echo ""
echo "   python pretrain.py \\"
echo "     arch=trm_hft \\"
echo "     data_paths=\"[data/hft-dataset]\" \\"
echo "     global_batch_size=256 \\"
echo "     epochs=100000 \\"
echo "     +run_name=hft_full_training \\"
echo "     ema=True"
echo ""
echo "4. For multi-GPU training:"
echo ""
echo "   torchrun --nproc-per-node 4 pretrain.py \\"
echo "     arch=trm_hft \\"
echo "     data_paths=\"[data/hft-dataset]\" \\"
echo "     global_batch_size=1024 \\"
echo "     +run_name=hft_multi_gpu"
echo ""
echo "5. Read the full guide: HFT_TRAINING_GUIDE.md"
echo ""
echo "=================================="
echo "Quick Start Complete!"
echo "=================================="
