# TRM for High-Frequency Trading

Adaptation of Tiny Recursive Models (TRM) for high-frequency trading applications.

## Overview

This module adapts the recursive reasoning approach of TRM to predict price movements and generate trading signals from orderbook data. The model learns to iteratively refine its predictions through multiple reasoning cycles, achieving efficient pattern recognition with minimal parameters.

## Quick Start

```bash
# 1. Run the complete pipeline (generates data, builds dataset, trains model)
./hft_quickstart.sh

# 2. Or step-by-step:

# Generate sample data
python dataset/generate_sample_hft_data.py \
  --output data/hft-raw/synthetic_orderbook.csv \
  --symbols AAPL GOOGL MSFT

# Build dataset
python -m dataset.build_hft_dataset \
  --input-file data/hft-raw/synthetic_orderbook.csv \
  --output-dir data/hft-dataset

# Train model
python pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-dataset]" \
  +run_name=my_hft_model
```

## Features

### Core Capabilities

- **Orderbook Processing**: Tokenizes multi-level bid/ask data into discrete sequences
- **Recursive Reasoning**: Iteratively refines predictions through H-cycles and L-cycles
- **Multi-Symbol Learning**: Learns patterns across different instruments
- **Data Augmentation**: Applies market-aware transformations (noise, time-shift, flip)
- **Trading Metrics**: Evaluates using P&L, Sharpe ratio, win rate, drawdown

### Model Architecture

```
Input: Orderbook Sequence (100 timesteps × 5 levels × 4 features)
  ↓
Tokenization: Discrete tokens for prices/volumes
  ↓
TRM Processing:
  - H_cycles: 4 (high-level market patterns)
  - L_cycles: 8 (detailed orderbook dynamics)
  - L_layers: 3 (transformer layers)
  ↓
Output: Trading Action (Buy/Hold/Sell)
```

### Performance Metrics

The evaluator tracks:
- Classification accuracy (overall and per-class)
- Profit & Loss (total, mean, per trade)
- Risk-adjusted returns (Sharpe ratio)
- Win rate and profit factor
- Maximum drawdown
- Action distribution

## File Structure

```
TinyRecursiveModels/
├── dataset/
│   ├── hft_common.py              # Tokenization, augmentation utilities
│   ├── build_hft_dataset.py       # Dataset builder
│   └── generate_sample_hft_data.py # Synthetic data generator
├── evaluators/
│   └── hft.py                     # Trading metrics evaluator
├── config/
│   ├── arch/
│   │   └── trm_hft.yaml           # Model architecture config
│   └── cfg_hft.yaml               # Training config
├── HFT_TRAINING_GUIDE.md          # Comprehensive guide
├── HFT_README.md                  # This file
└── hft_quickstart.sh              # Quick start script
```

## Data Format

### Input CSV Format

```csv
timestamp,symbol,bid_price_1,bid_volume_1,...,ask_price_1,ask_volume_1,...
1600000000000,AAPL,149.95,1500,149.94,1520,...,150.05,1450,...
```

Required columns:
- `timestamp`: Unix timestamp (milliseconds)
- `symbol`: Trading symbol/ticker
- `bid_price_N`: Nth level bid price (N=1 to num_levels)
- `bid_volume_N`: Nth level bid volume
- `ask_price_N`: Nth level ask price
- `ask_volume_N`: Nth level ask volume

### Configuration Parameters

**Dataset Building:**
- `lookback_steps`: Historical window size (default: 100)
- `prediction_horizon`: Timesteps ahead to predict (default: 10)
- `orderbook_levels`: Number of price levels (default: 5)
- `price_bins`: Price discretization bins (default: 100)
- `volume_bins`: Volume discretization bins (default: 50)
- `price_change_threshold`: Buy/Sell threshold (default: 0.01%)

**Training:**
- `global_batch_size`: 256 (single GPU) or 1024 (4 GPUs)
- `lr`: 5e-5 (learning rate)
- `epochs`: 100,000 (full training)
- `ema`: True (exponential moving average)

## Usage Examples

### Example 1: Train on Custom Data

```bash
# Prepare your data in CSV format
# Columns: timestamp,symbol,bid_price_1,...,ask_price_1,...

# Build dataset
python -m dataset.build_hft_dataset \
  --input-file path/to/your/orderbook.csv \
  --output-dir data/my-hft-data \
  --lookback-steps 200 \
  --prediction-horizon 20 \
  --price-change-threshold 0.0002

# Train
python pretrain.py \
  arch=trm_hft \
  data_paths="[data/my-hft-data]" \
  global_batch_size=256 \
  epochs=100000 \
  +run_name=my_custom_model
```

### Example 2: Multi-GPU Training

```bash
torchrun --nproc-per-node 4 pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-dataset]" \
  global_batch_size=1024 \
  lr=5e-5 \
  +run_name=hft_4gpu
```

### Example 3: Evaluation

```python
from evaluators.hft import HFTEvaluator
import torch

# Initialize evaluator
evaluator = HFTEvaluator(
    transaction_cost=0.0001,  # 1 bps
    slippage=0.00005          # 0.5 bps
)

# Add predictions
evaluator.add_batch(
    predictions=model_predictions,
    labels=true_labels,
    current_prices=current_prices,
    future_prices=future_prices
)

# Get metrics
metrics = evaluator.compute_metrics()
print(evaluator.get_summary())
```

## Performance Tips

1. **Data Quality**
   - Ensure synchronized orderbook snapshots
   - Remove outliers and invalid data
   - Handle missing levels appropriately

2. **Model Tuning**
   - Increase `L_cycles` for complex patterns (8-12)
   - Increase `lookback_steps` for longer-term patterns
   - Adjust `price_change_threshold` for your market volatility

3. **Training**
   - Always use EMA for production models
   - Train for at least 50,000 epochs for convergence
   - Use multiple GPUs for faster training

4. **Evaluation**
   - Backtest on out-of-sample data
   - Test across different market regimes
   - Account for realistic transaction costs

## Limitations & Considerations

⚠️ **Important Notes:**

1. **Research Use**: This is a research implementation. Thorough backtesting required before live trading.

2. **Market Dynamics**: Financial markets are non-stationary. Models may degrade over time.

3. **Transaction Costs**: Real-world costs (fees, slippage, market impact) significantly affect profitability.

4. **Overfitting**: High-frequency data can lead to overfitting. Use proper validation.

5. **Latency**: Inference latency matters for HFT. Optimize for your deployment environment.

## Advanced Topics

See [HFT_TRAINING_GUIDE.md](HFT_TRAINING_GUIDE.md) for:
- Custom augmentation strategies
- Portfolio optimization
- Adding technical indicators
- Fine-tuning on market regimes
- Backtesting framework
- Troubleshooting guide

## Citation

If you use this in your research:

```bibtex
@misc{trm-hft-2025,
  title={Tiny Recursive Models for High-Frequency Trading},
  year={2025},
  note={Adapted from: Less is More: Recursive Reasoning with Tiny Networks}
}
```

Original TRM:
```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
  title={Less is More: Recursive Reasoning with Tiny Networks},
  author={Alexia Jolicoeur-Martineau},
  year={2025},
  eprint={2510.04871},
  archivePrefix={arXiv},
}
```

## License

MIT License - See [LICENSE](LICENSE)

**Disclaimer**: For research and educational purposes only. Trading involves risk of loss. No warranties provided.

## Support

- Full documentation: [HFT_TRAINING_GUIDE.md](HFT_TRAINING_GUIDE.md)
- Main TRM README: [README.md](README.md)
- Original paper: https://arxiv.org/abs/2510.04871
