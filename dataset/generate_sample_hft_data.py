"""
Generate sample HFT orderbook data for testing.

This script creates synthetic orderbook data that mimics real market microstructure.
Use this to test the HFT dataset pipeline before using real market data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse


class SyntheticOrderbookGenerator:
    """Generates realistic synthetic orderbook data."""

    def __init__(
        self,
        base_price: float = 100.0,
        n_levels: int = 5,
        volatility: float = 0.001,  # 0.1% volatility
        spread_bps: float = 5.0,  # 5 basis points spread
        seed: int = 42
    ):
        """
        Initialize the orderbook generator.

        Args:
            base_price: Starting price level
            n_levels: Number of orderbook levels per side
            volatility: Price volatility (std dev of returns)
            spread_bps: Bid-ask spread in basis points (1 bps = 0.01%)
            seed: Random seed for reproducibility
        """
        self.base_price = base_price
        self.n_levels = n_levels
        self.volatility = volatility
        self.spread_bps = spread_bps
        self.rng = np.random.default_rng(seed)

    def generate_price_path(self, n_steps: int) -> np.ndarray:
        """Generate a random walk price path with mean reversion."""
        # Geometric Brownian Motion with mean reversion
        prices = [self.base_price]

        for _ in range(n_steps - 1):
            # Mean reversion component (pull towards base_price)
            mean_reversion = 0.01 * (self.base_price - prices[-1]) / self.base_price

            # Random walk component
            random_change = self.rng.normal(mean_reversion, self.volatility)

            # Update price
            new_price = prices[-1] * (1 + random_change)
            prices.append(new_price)

        return np.array(prices)

    def generate_orderbook_snapshot(self, mid_price: float) -> dict:
        """
        Generate a single orderbook snapshot.

        Returns:
            Dictionary with bid/ask prices and volumes for each level
        """
        # Calculate spread
        spread = mid_price * (self.spread_bps / 10000)

        # Best bid and ask
        best_bid = mid_price - spread / 2
        best_ask = mid_price + spread / 2

        # Generate price levels
        # Bids: decreasing prices below best bid
        # Asks: increasing prices above best ask
        tick_size = spread / 2  # Distance between levels

        bid_prices = []
        ask_prices = []

        for i in range(self.n_levels):
            bid_prices.append(best_bid - i * tick_size * (1 + self.rng.uniform(-0.1, 0.1)))
            ask_prices.append(best_ask + i * tick_size * (1 + self.rng.uniform(-0.1, 0.1)))

        # Generate volumes (higher at better prices, decaying exponentially)
        base_volume = 1000 + self.rng.exponential(500)

        bid_volumes = []
        ask_volumes = []

        for i in range(self.n_levels):
            # Volume decays with distance from best price
            decay_factor = np.exp(-i * 0.5)

            bid_vol = base_volume * decay_factor * (1 + self.rng.uniform(-0.3, 0.3))
            ask_vol = base_volume * decay_factor * (1 + self.rng.uniform(-0.3, 0.3))

            bid_volumes.append(max(100, bid_vol))  # Minimum 100
            ask_volumes.append(max(100, ask_vol))

        snapshot = {}
        for i in range(self.n_levels):
            snapshot[f'bid_price_{i+1}'] = bid_prices[i]
            snapshot[f'bid_volume_{i+1}'] = bid_volumes[i]
            snapshot[f'ask_price_{i+1}'] = ask_prices[i]
            snapshot[f'ask_volume_{i+1}'] = ask_volumes[i]

        return snapshot

    def generate_timeseries(
        self,
        n_steps: int,
        symbol: str = 'SYNTHETIC',
        start_timestamp: int = 1600000000000  # Example timestamp (ms)
    ) -> pd.DataFrame:
        """
        Generate a time series of orderbook snapshots.

        Args:
            n_steps: Number of timesteps to generate
            symbol: Trading symbol/ticker
            start_timestamp: Starting timestamp in milliseconds

        Returns:
            DataFrame with orderbook snapshots
        """
        # Generate mid price path
        mid_prices = self.generate_price_path(n_steps)

        # Generate timestamps (1 second intervals)
        timestamps = start_timestamp + np.arange(n_steps) * 1000

        # Generate orderbook snapshots
        snapshots = []
        for i in range(n_steps):
            snapshot = self.generate_orderbook_snapshot(mid_prices[i])
            snapshot['timestamp'] = timestamps[i]
            snapshot['symbol'] = symbol
            snapshots.append(snapshot)

        df = pd.DataFrame(snapshots)

        # Reorder columns
        cols = ['timestamp', 'symbol']
        for i in range(self.n_levels):
            cols.extend([
                f'bid_price_{i+1}',
                f'bid_volume_{i+1}',
                f'ask_price_{i+1}',
                f'ask_volume_{i+1}'
            ])

        return df[cols]


def generate_multi_symbol_data(
    symbols: list,
    n_steps_per_symbol: int,
    n_levels: int,
    output_path: str,
    seed: int = 42
):
    """
    Generate orderbook data for multiple symbols.

    Args:
        symbols: List of trading symbols
        n_steps_per_symbol: Number of timesteps per symbol
        n_levels: Number of orderbook levels
        output_path: Path to save CSV file
        seed: Random seed
    """
    all_data = []

    for i, symbol in enumerate(symbols):
        print(f"Generating data for {symbol}...")

        # Different base prices and volatilities for variety
        base_price = 50 + i * 50
        volatility = 0.0005 + i * 0.0002

        generator = SyntheticOrderbookGenerator(
            base_price=base_price,
            n_levels=n_levels,
            volatility=volatility,
            seed=seed + i
        )

        df = generator.generate_timeseries(
            n_steps=n_steps_per_symbol,
            symbol=symbol,
            start_timestamp=1600000000000 + i * 1000000
        )

        all_data.append(df)

    # Combine all symbols
    combined_df = pd.concat(all_data, ignore_index=True)

    # Sort by timestamp
    combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    combined_df.to_csv(output_path, index=False)

    print(f"\nGenerated {len(combined_df)} snapshots for {len(symbols)} symbols")
    print(f"Saved to: {output_path}")

    return combined_df


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic HFT orderbook data')

    parser.add_argument(
        '--output',
        type=str,
        default='data/hft-raw/synthetic_orderbook.csv',
        help='Output CSV file path'
    )
    parser.add_argument(
        '--symbols',
        type=str,
        nargs='+',
        default=['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN'],
        help='List of symbols to generate'
    )
    parser.add_argument(
        '--n-steps',
        type=int,
        default=10000,
        help='Number of timesteps per symbol'
    )
    parser.add_argument(
        '--n-levels',
        type=int,
        default=5,
        help='Number of orderbook levels'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )

    args = parser.parse_args()

    generate_multi_symbol_data(
        symbols=args.symbols,
        n_steps_per_symbol=args.n_steps,
        n_levels=args.n_levels,
        output_path=args.output,
        seed=args.seed
    )


if __name__ == '__main__':
    main()
