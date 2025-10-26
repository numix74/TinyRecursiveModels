# TRM for High-Frequency Trading - Complete Guide

This guide explains how to adapt the Tiny Recursive Model (TRM) for high-frequency trading applications.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Data Preparation](#data-preparation)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Using Real Market Data](#using-real-market-data)
7. [Advanced Topics](#advanced-topics)

---

## Overview

The TRM architecture has been adapted for HFT through:

- **Time-series tokenization**: Converting continuous orderbook data into discrete tokens
- **Sequence modeling**: Processing market snapshots as temporal sequences
- **Recursive reasoning**: Iteratively refining trading decisions
- **Multi-symbol support**: Learning patterns across different instruments

### Key Differences from Original TRM

| Aspect | Original TRM | HFT TRM |
|--------|--------------|---------|
| Input | 2D grids (puzzles) | 1D sequences (time-series) |
| Vocabulary | 10-12 tokens (colors) | 150+ tokens (price/volume bins) |
| Task | Pattern completion | Price movement prediction |
| Labels | Grid values | Trading actions (Buy/Hold/Sell) |
| Evaluation | Exact match accuracy | P&L, Sharpe ratio, win rate |

---

## Architecture

### Model Configuration (`config/arch/trm_hft.yaml`)

```yaml
H_cycles: 4          # Outer reasoning cycles
L_cycles: 8          # Inner reasoning cycles
L_layers: 3          # Transformer layers
hidden_size: 512     # Embedding dimension
num_heads: 8         # Attention heads
halt_max_steps: 20   # Max recursive reasoning steps
```

### Key Components

1. **Tokenizer** (`dataset/hft_common.py`)
   - Discretizes prices into bins (default: 100 bins)
   - Discretizes volumes into bins (default: 50 bins)
   - Special tokens: PAD (0), EOS (1), SEP (2)

2. **Sequence Encoder**
   - Each timestep: [bid_prices, bid_volumes, ask_prices, ask_volumes, SEP]
   - Lookback window: 100 timesteps (configurable)
   - RoPE positional embeddings for temporal ordering

3. **Recursive Reasoning**
   - H-cycles: High-level market pattern recognition
   - L-cycles: Detailed orderbook dynamics analysis
   - ACT (Adaptive Computation Time): Learns when to stop reasoning

4. **Output Head**
   - 3-way classification: Buy (0), Hold (1), Sell (2)
   - Based on predicted price movement beyond threshold

---

## Data Preparation

### Step 1: Generate Sample Data (Testing)

For initial testing, generate synthetic orderbook data:

```bash
python dataset/generate_sample_hft_data.py \
  --output data/hft-raw/synthetic_orderbook.csv \
  --symbols AAPL GOOGL MSFT TSLA AMZN \
  --n-steps 10000 \
  --n-levels 5 \
  --seed 42
```

This creates a CSV with the following structure:

```csv
timestamp,symbol,bid_price_1,bid_volume_1,...,ask_price_1,ask_volume_1,...
1600000000000,AAPL,99.95,1500.0,100.05,1450.0,...
1600000001000,AAPL,99.94,1520.0,100.06,1430.0,...
...
```

### Step 2: Build TRM Dataset

Convert raw orderbook data to TRM format:

```bash
python -m dataset.build_hft_dataset \
  --input-file data/hft-raw/synthetic_orderbook.csv \
  --output-dir data/hft-dataset \
  --lookback-steps 100 \
  --prediction-horizon 10 \
  --orderbook-levels 5 \
  --price-bins 100 \
  --volume-bins 50 \
  --num-aug 10 \
  --price-change-threshold 0.0001 \
  --max-examples-per-symbol 10000
```

#### Parameters Explained

- `lookback-steps`: Historical timesteps to use (default: 100)
- `prediction-horizon`: Steps ahead to predict (default: 10)
- `orderbook-levels`: Number of bid/ask levels (default: 5)
- `price-bins`: Discretization bins for prices (default: 100)
- `volume-bins`: Discretization bins for volumes (default: 50)
- `num-aug`: Augmentations per example (default: 10)
- `price-change-threshold`: Threshold for Buy/Sell classification (default: 0.01%)
- `max-examples-per-symbol`: Limit examples per symbol to prevent imbalance

#### Output Structure

```
data/hft-dataset/
├── train/
│   ├── dataset.json               # Metadata
│   ├── all__inputs.npy            # Tokenized sequences
│   ├── all__labels.npy            # Trading action labels
│   ├── all__puzzle_identifiers.npy  # Symbol IDs
│   ├── all__puzzle_indices.npy    # Index boundaries
│   └── all__group_indices.npy     # Group boundaries
├── val/
│   └── ...
├── test/
│   └── ...
├── identifiers.json               # Symbol ID mapping
└── tokenizer_config.json          # Tokenizer parameters
```

---

## Training

### Basic Training (Single GPU)

```bash
python pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-dataset]" \
  global_batch_size=256 \
  lr=5e-5 \
  epochs=100000 \
  eval_interval=2000 \
  +run_name=hft_trm_v1 \
  ema=True
```

### Multi-GPU Training

```bash
torchrun --nproc-per-node 4 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=localhost:0 \
  --nnodes=1 \
  pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-dataset]" \
  global_batch_size=1024 \
  lr=5e-5 \
  +run_name=hft_trm_v1_4gpu \
  ema=True
```

### Training Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `global_batch_size` | 256 | Total batch size across all GPUs |
| `lr` | 5e-5 | Peak learning rate |
| `warmup_steps` | 1000 | Warmup iterations |
| `weight_decay` | 0.1 | L2 regularization |
| `puzzle_emb_lr` | 1e-3 | Symbol embedding learning rate |
| `ema` | True | Enable exponential moving average |
| `ema_rate` | 0.999 | EMA decay rate |

### Monitoring Training

If using Weights & Biases:

```bash
wandb login YOUR_API_KEY

python pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-dataset]" \
  wandb_project=trm-hft \
  +run_name=experiment_1
```

---

## Evaluation

### Automatic Evaluation During Training

The model is evaluated every `eval_interval` steps on the validation set.

### Metrics Reported

**Classification Metrics:**
- Overall accuracy
- Per-class accuracy (Buy/Hold/Sell)
- Confusion matrix

**Trading Metrics:**
- Total P&L (Profit & Loss)
- Mean P&L per trade
- Sharpe ratio (annualized)
- Win rate (% profitable trades)
- Profit factor (gross profit / gross loss)
- Maximum drawdown
- Average win / average loss
- Win/loss ratio

**Transaction Costs:**
- Default: 0.01% per trade + 0.005% slippage
- Configurable in `evaluators/hft.py`

### Custom Evaluation

```python
from evaluators.hft import HFTEvaluator, evaluate_hft_model
from torch.utils.data import DataLoader

# Load model and data
model = load_model('checkpoints/hft/model_best.pt')
test_loader = DataLoader(test_dataset, batch_size=64)

# Evaluate
metrics = evaluate_hft_model(model, test_loader, device='cuda')

# Print results
evaluator = HFTEvaluator()
evaluator.add_batch(predictions, labels, current_prices, future_prices)
print(evaluator.get_summary())
```

---

## Using Real Market Data

### Data Format Requirements

Your CSV/Parquet file must have these columns:

```
timestamp, symbol, bid_price_1, bid_volume_1, bid_price_2, bid_volume_2, ...,
ask_price_1, ask_volume_1, ask_price_2, ask_volume_2, ...
```

### Example: Processing Real Orderbook Data

```python
import pandas as pd

# Load your raw data
df = pd.read_csv('my_orderbook_data.csv')

# Ensure correct column names
# Rename columns if necessary
df = df.rename(columns={
    'time': 'timestamp',
    'ticker': 'symbol',
    'best_bid': 'bid_price_1',
    'best_bid_size': 'bid_volume_1',
    # ... etc
})

# Save in correct format
df.to_csv('data/hft-raw/my_market_data.csv', index=False)

# Build dataset
!python -m dataset.build_hft_dataset \
  --input-file data/hft-raw/my_market_data.csv \
  --output-dir data/hft-my-data \
  --lookback-steps 100 \
  --prediction-horizon 10
```

### Handling Different Data Frequencies

**High frequency (ms-level):**
```bash
--lookback-steps 1000  # Last 1000 milliseconds
--prediction-horizon 100  # Predict 100ms ahead
```

**Lower frequency (second-level):**
```bash
--lookback-steps 100  # Last 100 seconds
--prediction-horizon 10  # Predict 10 seconds ahead
```

**Adjust prediction threshold:**
```bash
--price-change-threshold 0.00005  # 0.005% for high-frequency
--price-change-threshold 0.001    # 0.1% for lower-frequency
```

---

## Advanced Topics

### 1. Customizing Augmentations

Edit `dataset/hft_common.py`, function `augment_market_data()`:

```python
def augment_market_data(...):
    # Add your custom augmentations
    # Examples:
    # - Different noise distributions
    # - Market regime-specific augmentations
    # - Adversarial perturbations
    pass
```

### 2. Multi-Asset Portfolio Optimization

Currently, the model predicts actions per symbol independently. To train a portfolio optimizer:

1. Modify labels to include position sizing
2. Add correlation features between symbols
3. Implement portfolio-level evaluator

### 3. Incorporating Additional Features

Add technical indicators or other features:

```python
# In dataset/hft_common.py
def create_market_snapshot_sequence(...):
    # Add technical indicators
    rsi = calculate_rsi(prices)
    vwap = calculate_vwap(prices, volumes)

    # Tokenize and append to sequence
    sequence.append(tokenizer.tokenize_indicator(rsi))
    sequence.append(tokenizer.tokenize_indicator(vwap))
```

### 4. Fine-tuning on Specific Market Regimes

Pre-train on diverse data, then fine-tune:

```bash
# Fine-tune on high-volatility regime
python pretrain.py \
  arch=trm_hft \
  data_paths="[data/hft-high-volatility]" \
  checkpoint=checkpoints/hft/pretrained_model.pt \
  lr=1e-5 \
  epochs=10000
```

### 5. Backtesting

To backtest your trained model:

```python
from evaluators.hft import HFTEvaluator

# Load test data with actual prices
evaluator = HFTEvaluator(
    transaction_cost=0.0001,  # 1 bps
    slippage=0.00005           # 0.5 bps
)

# Run backtest
for batch in test_loader:
    predictions = model.predict(batch['inputs'])
    current_prices = extract_current_prices(batch)
    future_prices = extract_future_prices(batch)

    evaluator.add_batch(predictions, batch['labels'],
                       current_prices, future_prices)

# Get performance metrics
print(evaluator.get_summary())
```

---

## Troubleshooting

### Issue: Out of Memory

**Solutions:**
- Reduce `global_batch_size`
- Reduce `lookback_steps`
- Reduce `hidden_size` or `L_layers`
- Enable gradient checkpointing (requires code modification)

### Issue: Poor Trading Performance

**Diagnostics:**
1. Check classification accuracy - should be > random (33.3%)
2. Check action distribution - avoid severe imbalance
3. Verify data quality - no NaNs, proper ordering
4. Check tokenizer ranges - should cover price variations

**Solutions:**
- Increase `num_aug` for more diverse training
- Adjust `price_change_threshold` for your market
- Train longer (more `epochs`)
- Use EMA for stability (`ema=True`)

### Issue: Model Predicting Only "Hold"

This happens when price changes are too small relative to threshold.

**Solutions:**
- Decrease `price_change_threshold`
- Increase `prediction_horizon`
- Use class weights in loss function

---

## Performance Tips

1. **Data Quality**: Clean, synchronized orderbook data is crucial
2. **Lookback Window**: 100-1000 timesteps depending on frequency
3. **Prediction Horizon**: Match to your trading timeframe
4. **Augmentation**: Essential for generalization (10+ augmentations)
5. **EMA**: Always use for production models
6. **Multi-GPU**: Scales well with larger batch sizes

---

## Citation

If you use this HFT adaptation in your research:

```bibtex
@misc{trm-hft-2025,
  title={Tiny Recursive Models for High-Frequency Trading},
  author={Adapted from Jolicoeur-Martineau, Alexia},
  year={2025},
  note={Based on: Less is More: Recursive Reasoning with Tiny Networks}
}
```

Original TRM paper:
```bibtex
@misc{jolicoeurmartineau2025morerecursivereasoningtiny,
  title={Less is More: Recursive Reasoning with Tiny Networks},
  author={Alexia Jolicoeur-Martineau},
  year={2025},
  eprint={2510.04871},
  archivePrefix={arXiv},
}
```

---

## Support

For issues specific to the HFT adaptation, check:
1. Data format matches expected schema
2. Tokenizer ranges cover your price data
3. Prediction threshold matches your market's volatility

For general TRM issues, see the main [README.md](README.md).

---

## License

MIT License - See [LICENSE](LICENSE) file.

**Disclaimer**: This code is for research and educational purposes only.
Trading financial instruments involves risk. Always backtest thoroughly
and consult with financial professionals before deploying any trading system.
