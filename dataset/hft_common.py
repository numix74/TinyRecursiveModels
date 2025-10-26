"""
High-Frequency Trading (HFT) dataset utilities.

This module provides tools for processing market data into a format
compatible with the Tiny Recursive Model architecture.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from dataclasses import dataclass


@dataclass
class HFTConfig:
    """Configuration for HFT data processing."""

    # Sequence parameters
    lookback_steps: int = 100  # Number of historical timesteps
    prediction_horizon: int = 10  # Steps ahead to predict

    # Orderbook parameters
    orderbook_levels: int = 5  # Number of bid/ask levels to include

    # Tokenization parameters
    price_bins: int = 100  # Number of bins for price discretization
    volume_bins: int = 50  # Number of bins for volume discretization

    # Label parameters
    num_classes: int = 3  # Buy (0), Hold (1), Sell (2)
    price_change_threshold: float = 0.0001  # Threshold for direction classification (0.01%)

    # Augmentation parameters
    enable_augmentation: bool = True
    noise_std: float = 0.0001  # Gaussian noise for price/volume
    time_shift_max: int = 10  # Max timesteps to shift


class HFTTokenizer:
    """Tokenizes continuous market data into discrete tokens."""

    def __init__(self, config: HFTConfig):
        self.config = config

        # Special tokens: 0=PAD, 1=EOS, 2=SEP (separator between features)
        self.SPECIAL_TOKENS = 3

        # Token ranges for each feature type
        self.price_token_start = self.SPECIAL_TOKENS
        self.price_token_end = self.price_token_start + config.price_bins

        self.volume_token_start = self.price_token_end
        self.volume_token_end = self.volume_token_start + config.volume_bins

        # Total vocabulary size
        self.vocab_size = self.volume_token_end

        # Statistics for normalization (to be fitted on data)
        self.price_min = None
        self.price_max = None
        self.volume_min = None
        self.volume_max = None

    def fit(self, prices: np.ndarray, volumes: np.ndarray):
        """Fit the tokenizer on training data to learn normalization bounds."""
        # Use percentiles to be robust to outliers
        self.price_min = np.percentile(prices, 0.1)
        self.price_max = np.percentile(prices, 99.9)
        self.volume_min = np.percentile(volumes, 0.1)
        self.volume_max = np.percentile(volumes, 99.9)

        print(f"Fitted tokenizer: price range [{self.price_min:.6f}, {self.price_max:.6f}], "
              f"volume range [{self.volume_min:.2f}, {self.volume_max:.2f}]")

    def tokenize_price(self, price: float) -> int:
        """Convert a price to a discrete token."""
        if self.price_min is None:
            raise ValueError("Tokenizer not fitted. Call fit() first.")

        # Clip and normalize to [0, 1]
        normalized = np.clip((price - self.price_min) / (self.price_max - self.price_min + 1e-10), 0, 1)

        # Discretize
        bin_id = int(normalized * (self.config.price_bins - 1))
        return self.price_token_start + bin_id

    def tokenize_volume(self, volume: float) -> int:
        """Convert a volume to a discrete token."""
        if self.volume_min is None:
            raise ValueError("Tokenizer not fitted. Call fit() first.")

        # Clip and normalize to [0, 1]
        normalized = np.clip((volume - self.volume_min) / (self.volume_max - self.volume_min + 1e-10), 0, 1)

        # Discretize
        bin_id = int(normalized * (self.config.volume_bins - 1))
        return self.volume_token_start + bin_id

    def detokenize_price(self, token: int) -> float:
        """Convert a price token back to a continuous value."""
        if token < self.price_token_start or token >= self.price_token_end:
            return 0.0

        bin_id = token - self.price_token_start
        normalized = bin_id / (self.config.price_bins - 1)
        return self.price_min + normalized * (self.price_max - self.price_min)

    def detokenize_volume(self, token: int) -> float:
        """Convert a volume token back to a continuous value."""
        if token < self.volume_token_start or token >= self.volume_token_end:
            return 0.0

        bin_id = token - self.volume_token_start
        normalized = bin_id / (self.config.volume_bins - 1)
        return self.volume_min + normalized * (self.volume_max - self.volume_min)


def create_market_snapshot_sequence(
    timestamps: np.ndarray,
    bid_prices: np.ndarray,  # Shape: (n_timestamps, n_levels)
    bid_volumes: np.ndarray,  # Shape: (n_timestamps, n_levels)
    ask_prices: np.ndarray,  # Shape: (n_timestamps, n_levels)
    ask_volumes: np.ndarray,  # Shape: (n_timestamps, n_levels)
    tokenizer: HFTTokenizer,
    config: HFTConfig
) -> np.ndarray:
    """
    Create a tokenized sequence from orderbook snapshots.

    Returns:
        Sequence of tokens representing the market state.
        Shape: (lookback_steps * features_per_step,)
    """
    n_levels = config.orderbook_levels

    # Each timestep contains: [bid_prices, bid_volumes, ask_prices, ask_volumes, SEP]
    # Total tokens per timestep: n_levels * 4 + 1
    tokens_per_step = n_levels * 4 + 1

    sequence = []

    for t in range(config.lookback_steps):
        # Tokenize bid prices
        for level in range(n_levels):
            sequence.append(tokenizer.tokenize_price(bid_prices[t, level]))

        # Tokenize bid volumes
        for level in range(n_levels):
            sequence.append(tokenizer.tokenize_volume(bid_volumes[t, level]))

        # Tokenize ask prices
        for level in range(n_levels):
            sequence.append(tokenizer.tokenize_price(ask_prices[t, level]))

        # Tokenize ask volumes
        for level in range(n_levels):
            sequence.append(tokenizer.tokenize_volume(ask_volumes[t, level]))

        # Add separator token
        sequence.append(2)  # SEP token

    # Add EOS token
    sequence.append(1)  # EOS token

    # Pad to fixed length
    max_len = config.lookback_steps * tokens_per_step + 1
    while len(sequence) < max_len:
        sequence.append(0)  # PAD token

    return np.array(sequence, dtype=np.int32)


def compute_label(
    current_mid_price: float,
    future_mid_price: float,
    config: HFTConfig
) -> int:
    """
    Compute trading action label based on future price movement.

    Returns:
        0: Buy (price will go up)
        1: Hold (price will stay flat)
        2: Sell (price will go down)
    """
    price_change = (future_mid_price - current_mid_price) / current_mid_price

    if price_change > config.price_change_threshold:
        return 0  # Buy
    elif price_change < -config.price_change_threshold:
        return 2  # Sell
    else:
        return 1  # Hold


def augment_market_data(
    bid_prices: np.ndarray,
    bid_volumes: np.ndarray,
    ask_prices: np.ndarray,
    ask_volumes: np.ndarray,
    config: HFTConfig,
    rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply data augmentation to market snapshots.

    Augmentations:
    - Gaussian noise injection
    - Time shifting
    - Price/volume scaling
    """
    if not config.enable_augmentation:
        return bid_prices, bid_volumes, ask_prices, ask_volumes

    # Copy to avoid modifying original
    bid_prices = bid_prices.copy()
    bid_volumes = bid_volumes.copy()
    ask_prices = ask_prices.copy()
    ask_volumes = ask_volumes.copy()

    # 1. Add Gaussian noise to prices (preserving bid-ask relationship)
    if rng.random() < 0.5:
        mid_prices = (bid_prices + ask_prices) / 2
        noise = rng.normal(0, config.noise_std, size=bid_prices.shape)
        bid_prices += noise * mid_prices
        ask_prices += noise * mid_prices
        # Ensure bid < ask
        spread = ask_prices - bid_prices
        spread = np.maximum(spread, 0.0001)  # Minimum spread
        ask_prices = bid_prices + spread

    # 2. Add noise to volumes
    if rng.random() < 0.5:
        volume_noise_factor = 1 + rng.normal(0, 0.05, size=bid_volumes.shape)
        bid_volumes *= volume_noise_factor
        ask_volumes *= volume_noise_factor
        bid_volumes = np.maximum(bid_volumes, 0)
        ask_volumes = np.maximum(ask_volumes, 0)

    # 3. Time shift (shift all data by a random offset)
    if rng.random() < 0.3:
        shift = rng.integers(-config.time_shift_max, config.time_shift_max + 1)
        if shift != 0:
            bid_prices = np.roll(bid_prices, shift, axis=0)
            bid_volumes = np.roll(bid_volumes, shift, axis=0)
            ask_prices = np.roll(ask_prices, shift, axis=0)
            ask_volumes = np.roll(ask_volumes, shift, axis=0)

    # 4. Flip buy/sell (swap bids and asks) - represents opposite market perspective
    if rng.random() < 0.2:
        bid_prices, ask_prices = ask_prices.copy(), bid_prices.copy()
        bid_volumes, ask_volumes = ask_volumes.copy(), bid_volumes.copy()

    return bid_prices, bid_volumes, ask_prices, ask_volumes


def calculate_mid_price(bid_prices: np.ndarray, ask_prices: np.ndarray) -> float:
    """Calculate mid price from best bid and ask."""
    return (bid_prices[0] + ask_prices[0]) / 2.0


def calculate_spread(bid_prices: np.ndarray, ask_prices: np.ndarray) -> float:
    """Calculate bid-ask spread."""
    return ask_prices[0] - bid_prices[0]


def calculate_order_imbalance(bid_volumes: np.ndarray, ask_volumes: np.ndarray) -> float:
    """
    Calculate order book imbalance.
    Positive values indicate more buying pressure.
    """
    total_bid_volume = np.sum(bid_volumes)
    total_ask_volume = np.sum(ask_volumes)

    if total_bid_volume + total_ask_volume == 0:
        return 0.0

    return (total_bid_volume - total_ask_volume) / (total_bid_volume + total_ask_volume)
