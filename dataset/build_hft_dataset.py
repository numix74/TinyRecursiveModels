"""
High-Frequency Trading (HFT) dataset builder.

This script processes orderbook and trade data into the format
required by the Tiny Recursive Model.

Input format:
- CSV or Parquet files with columns: timestamp, bid_price_1, bid_volume_1, ..., ask_price_1, ask_volume_1, ...
- One row per market snapshot

Output format:
- Compatible with PuzzleDataset class
- Sequences of tokenized market states
- Labels for price movement prediction
"""

import os
import json
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
from pathlib import Path

from argdantic import ArgParser
from pydantic import BaseModel

from dataset.common import PuzzleDatasetMetadata
from dataset.hft_common import (
    HFTConfig,
    HFTTokenizer,
    create_market_snapshot_sequence,
    compute_label,
    augment_market_data,
    calculate_mid_price,
)


cli = ArgParser()


class HFTDatasetConfig(BaseModel):
    """Configuration for HFT dataset building."""

    # Input/Output paths
    input_file: str  # Path to input CSV/Parquet file
    output_dir: str  # Output directory for processed dataset

    # Data split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # HFT parameters
    lookback_steps: int = 100  # Historical timesteps to use
    prediction_horizon: int = 10  # Steps ahead to predict
    orderbook_levels: int = 5  # Number of price levels

    # Tokenization
    price_bins: int = 100
    volume_bins: int = 50

    # Labels
    num_classes: int = 3  # Buy, Hold, Sell
    price_change_threshold: float = 0.0001  # 0.01% threshold

    # Augmentation
    num_aug: int = 10  # Augmentations per example
    enable_augmentation: bool = True

    # Sampling
    stride: int = 1  # Stride for creating examples (1 = every timestep)
    max_examples_per_symbol: int = 10000  # Limit examples per symbol

    # Random seed
    seed: int = 42

    # Puzzle identifiers
    puzzle_identifiers_start: int = 1


class HFTDatasetBuilder:
    """Builds HFT dataset from raw market data."""

    def __init__(self, config: HFTDatasetConfig):
        self.config = config
        np.random.seed(config.seed)

        # Create HFT config
        self.hft_config = HFTConfig(
            lookback_steps=config.lookback_steps,
            prediction_horizon=config.prediction_horizon,
            orderbook_levels=config.orderbook_levels,
            price_bins=config.price_bins,
            volume_bins=config.volume_bins,
            num_classes=config.num_classes,
            price_change_threshold=config.price_change_threshold,
            enable_augmentation=config.enable_augmentation,
        )

        # Create tokenizer
        self.tokenizer = HFTTokenizer(self.hft_config)

        # Puzzle identifier mapping
        self.identifier_map = {}
        self.next_identifier = config.puzzle_identifiers_start

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load market data from CSV or Parquet file."""
        filepath = Path(filepath)

        if filepath.suffix == '.csv':
            df = pd.read_csv(filepath)
        elif filepath.suffix in ['.parquet', '.pq']:
            df = pd.read_parquet(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")

        print(f"Loaded {len(df)} rows from {filepath}")
        return df

    def parse_orderbook_data(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        Parse orderbook data from DataFrame.

        Expected columns:
        - timestamp
        - symbol (optional, if multiple instruments)
        - bid_price_1, bid_price_2, ..., bid_price_N
        - bid_volume_1, bid_volume_2, ..., bid_volume_N
        - ask_price_1, ask_price_2, ..., ask_price_N
        - ask_volume_1, ask_volume_2, ..., ask_volume_N
        """
        n_levels = self.config.orderbook_levels

        # Extract columns
        bid_price_cols = [f'bid_price_{i+1}' for i in range(n_levels)]
        bid_volume_cols = [f'bid_volume_{i+1}' for i in range(n_levels)]
        ask_price_cols = [f'ask_price_{i+1}' for i in range(n_levels)]
        ask_volume_cols = [f'ask_volume_{i+1}' for i in range(n_levels)]

        # Check if symbol column exists
        if 'symbol' in df.columns:
            symbols = df['symbol'].values
        else:
            symbols = np.array(['UNKNOWN'] * len(df))

        return {
            'timestamps': df['timestamp'].values if 'timestamp' in df.columns else np.arange(len(df)),
            'symbols': symbols,
            'bid_prices': df[bid_price_cols].values,
            'bid_volumes': df[bid_volume_cols].values,
            'ask_prices': df[ask_price_cols].values,
            'ask_volumes': df[ask_volume_cols].values,
        }

    def fit_tokenizer(self, data: Dict[str, np.ndarray]):
        """Fit tokenizer on all prices and volumes."""
        all_prices = np.concatenate([
            data['bid_prices'].flatten(),
            data['ask_prices'].flatten()
        ])
        all_volumes = np.concatenate([
            data['bid_volumes'].flatten(),
            data['ask_volumes'].flatten()
        ])

        # Remove zeros and NaNs
        all_prices = all_prices[all_prices > 0]
        all_volumes = all_volumes[all_volumes > 0]

        self.tokenizer.fit(all_prices, all_volumes)

    def get_puzzle_identifier(self, symbol: str, market_regime: str = 'normal') -> int:
        """Get or create puzzle identifier for a symbol/market regime combination."""
        key = f"{symbol}_{market_regime}"

        if key not in self.identifier_map:
            self.identifier_map[key] = self.next_identifier
            self.next_identifier += 1

        return self.identifier_map[key]

    def create_examples(
        self,
        data: Dict[str, np.ndarray],
        split: str = 'train'
    ) -> List[Tuple[np.ndarray, int, int]]:
        """
        Create training examples from market data.

        Returns:
            List of (input_sequence, label, puzzle_identifier) tuples.
        """
        examples = []

        lookback = self.config.lookback_steps
        horizon = self.config.prediction_horizon
        stride = self.config.stride

        n_timesteps = len(data['timestamps'])

        # Group by symbol
        unique_symbols = np.unique(data['symbols'])

        for symbol in unique_symbols:
            symbol_mask = data['symbols'] == symbol
            symbol_indices = np.where(symbol_mask)[0]

            if len(symbol_indices) < lookback + horizon:
                continue

            # Get puzzle identifier
            puzzle_id = self.get_puzzle_identifier(symbol)

            # Create examples with stride
            num_examples = 0
            for i in range(0, len(symbol_indices) - lookback - horizon, stride):
                if num_examples >= self.config.max_examples_per_symbol:
                    break

                idx_start = symbol_indices[i]
                idx_mid = symbol_indices[i + lookback - 1]
                idx_future = symbol_indices[min(i + lookback + horizon - 1, len(symbol_indices) - 1)]

                # Extract data window
                bid_prices = data['bid_prices'][idx_start:idx_start + lookback]
                bid_volumes = data['bid_volumes'][idx_start:idx_start + lookback]
                ask_prices = data['ask_prices'][idx_start:idx_start + lookback]
                ask_volumes = data['ask_volumes'][idx_start:idx_start + lookback]

                # Skip if data is invalid
                if np.any(bid_prices <= 0) or np.any(ask_prices <= 0):
                    continue
                if np.any(np.isnan(bid_prices)) or np.any(np.isnan(ask_prices)):
                    continue

                # Calculate current and future mid prices
                current_mid = calculate_mid_price(
                    data['bid_prices'][idx_mid],
                    data['ask_prices'][idx_mid]
                )
                future_mid = calculate_mid_price(
                    data['bid_prices'][idx_future],
                    data['ask_prices'][idx_future]
                )

                # Compute label
                label = compute_label(current_mid, future_mid, self.hft_config)

                # Create base example
                input_seq = create_market_snapshot_sequence(
                    timestamps=data['timestamps'][idx_start:idx_start + lookback],
                    bid_prices=bid_prices,
                    bid_volumes=bid_volumes,
                    ask_prices=ask_prices,
                    ask_volumes=ask_volumes,
                    tokenizer=self.tokenizer,
                    config=self.hft_config
                )

                examples.append((input_seq, label, puzzle_id))
                num_examples += 1

                # Create augmented versions (only for training)
                if split == 'train' and self.config.enable_augmentation:
                    for _ in range(self.config.num_aug):
                        # Apply augmentation
                        rng = np.random.Generator(np.random.PCG64())
                        aug_bid_prices, aug_bid_volumes, aug_ask_prices, aug_ask_volumes = augment_market_data(
                            bid_prices, bid_volumes, ask_prices, ask_volumes,
                            self.hft_config, rng
                        )

                        # Create augmented sequence
                        aug_input_seq = create_market_snapshot_sequence(
                            timestamps=data['timestamps'][idx_start:idx_start + lookback],
                            bid_prices=aug_bid_prices,
                            bid_volumes=aug_bid_volumes,
                            ask_prices=aug_ask_prices,
                            ask_volumes=aug_ask_volumes,
                            tokenizer=self.tokenizer,
                            config=self.hft_config
                        )

                        examples.append((aug_input_seq, label, puzzle_id))

            print(f"Created {num_examples} base examples for symbol {symbol} (+ {num_examples * self.config.num_aug if split == 'train' else 0} augmented)")

        return examples

    def save_split(
        self,
        examples: List[Tuple[np.ndarray, int, int]],
        split_name: str
    ):
        """Save a data split to disk."""
        os.makedirs(os.path.join(self.config.output_dir, split_name), exist_ok=True)

        if len(examples) == 0:
            print(f"Warning: No examples for {split_name} split")
            return

        # Group examples by puzzle identifier (for grouping)
        puzzle_groups = {}
        for input_seq, label, puzzle_id in examples:
            if puzzle_id not in puzzle_groups:
                puzzle_groups[puzzle_id] = []
            puzzle_groups[puzzle_id].append((input_seq, label))

        # Prepare arrays
        inputs_list = []
        labels_list = []
        puzzle_identifiers = []
        puzzle_indices = [0]
        group_indices = [0]

        puzzle_idx = 0
        for puzzle_id, puzzle_examples in puzzle_groups.items():
            for input_seq, label in puzzle_examples:
                inputs_list.append(input_seq)

                # Label is the action to take (repeated for all positions in sequence)
                # For simplicity, we'll predict the action at each timestep
                # The model will learn to output the same action throughout
                label_seq = np.full_like(input_seq, label)
                labels_list.append(label_seq)

            puzzle_indices.append(len(inputs_list))
            puzzle_identifiers.append(puzzle_id)
            puzzle_idx += 1

            # Each puzzle is its own group
            group_indices.append(puzzle_idx)

        # Convert to arrays
        inputs = np.stack(inputs_list, axis=0)
        labels = np.stack(labels_list, axis=0)
        puzzle_identifiers = np.array(puzzle_identifiers, dtype=np.int32)
        puzzle_indices = np.array(puzzle_indices, dtype=np.int32)
        group_indices = np.array(group_indices, dtype=np.int32)

        # Save arrays
        subset_name = "all"
        np.save(os.path.join(self.config.output_dir, split_name, f"{subset_name}__inputs.npy"), inputs)
        np.save(os.path.join(self.config.output_dir, split_name, f"{subset_name}__labels.npy"), labels)
        np.save(os.path.join(self.config.output_dir, split_name, f"{subset_name}__puzzle_identifiers.npy"), puzzle_identifiers)
        np.save(os.path.join(self.config.output_dir, split_name, f"{subset_name}__puzzle_indices.npy"), puzzle_indices)
        np.save(os.path.join(self.config.output_dir, split_name, f"{subset_name}__group_indices.npy"), group_indices)

        # Calculate metadata
        seq_len = inputs.shape[1]
        total_examples = len(inputs)
        total_puzzles = len(puzzle_identifiers)
        total_groups = len(group_indices) - 1
        mean_examples_per_puzzle = total_examples / total_puzzles if total_puzzles > 0 else 0

        metadata = PuzzleDatasetMetadata(
            seq_len=seq_len,
            vocab_size=self.tokenizer.vocab_size,
            pad_id=0,
            ignore_label_id=0,
            blank_identifier_id=0,
            num_puzzle_identifiers=self.next_identifier,
            total_groups=total_groups,
            mean_puzzle_examples=mean_examples_per_puzzle,
            total_puzzles=total_puzzles,
            sets=[subset_name]
        )

        # Save metadata
        with open(os.path.join(self.config.output_dir, split_name, "dataset.json"), "w") as f:
            json.dump(metadata.model_dump(), f, indent=2)

        print(f"Saved {split_name} split: {total_examples} examples, {total_puzzles} puzzles, {total_groups} groups")

    def build(self):
        """Build the complete dataset."""
        print("=" * 80)
        print("Building HFT Dataset")
        print("=" * 80)

        # Load data
        print("\n1. Loading data...")
        df = self.load_data(self.config.input_file)

        # Parse orderbook data
        print("\n2. Parsing orderbook data...")
        data = self.parse_orderbook_data(df)

        # Fit tokenizer
        print("\n3. Fitting tokenizer...")
        self.fit_tokenizer(data)

        # Split data by time
        print("\n4. Splitting data...")
        n_total = len(data['timestamps'])
        n_train = int(n_total * self.config.train_ratio)
        n_val = int(n_total * self.config.val_ratio)

        splits = {
            'train': {k: v[:n_train] for k, v in data.items()},
            'val': {k: v[n_train:n_train + n_val] for k, v in data.items()},
            'test': {k: v[n_train + n_val:] for k, v in data.items()},
        }

        print(f"  Train: {len(splits['train']['timestamps'])} timesteps")
        print(f"  Val:   {len(splits['val']['timestamps'])} timesteps")
        print(f"  Test:  {len(splits['test']['timestamps'])} timesteps")

        # Create examples for each split
        print("\n5. Creating examples...")
        for split_name, split_data in splits.items():
            print(f"\n  Processing {split_name} split...")
            examples = self.create_examples(split_data, split=split_name)
            print(f"  Created {len(examples)} total examples")

            # Save split
            self.save_split(examples, split_name)

        # Save identifier mapping
        print("\n6. Saving identifier mapping...")
        id_to_name = {v: k for k, v in self.identifier_map.items()}
        identifier_list = [id_to_name.get(i, "<blank>") for i in range(self.next_identifier)]

        with open(os.path.join(self.config.output_dir, "identifiers.json"), "w") as f:
            json.dump(identifier_list, f, indent=2)

        # Save tokenizer config
        print("\n7. Saving tokenizer configuration...")
        tokenizer_config = {
            'vocab_size': self.tokenizer.vocab_size,
            'price_min': float(self.tokenizer.price_min),
            'price_max': float(self.tokenizer.price_max),
            'volume_min': float(self.tokenizer.volume_min),
            'volume_max': float(self.tokenizer.volume_max),
            'price_bins': self.config.price_bins,
            'volume_bins': self.config.volume_bins,
        }

        with open(os.path.join(self.config.output_dir, "tokenizer_config.json"), "w") as f:
            json.dump(tokenizer_config, f, indent=2)

        print("\n" + "=" * 80)
        print("Dataset building complete!")
        print(f"Output directory: {self.config.output_dir}")
        print(f"Total puzzle identifiers: {self.next_identifier}")
        print("=" * 80)


@cli.command(singleton=True)
def main(config: HFTDatasetConfig):
    """Build HFT dataset from raw market data."""
    builder = HFTDatasetBuilder(config)
    builder.build()


if __name__ == "__main__":
    cli()
