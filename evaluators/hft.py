"""
High-Frequency Trading (HFT) evaluator.

Provides trading-specific metrics for model evaluation:
- Classification accuracy (Buy/Hold/Sell)
- Profit & Loss (P&L)
- Sharpe ratio
- Win rate
- Maximum drawdown
"""

from typing import Dict, List, Tuple
import numpy as np
import torch


class HFTEvaluator:
    """Evaluator for HFT trading models."""

    def __init__(
        self,
        transaction_cost: float = 0.0001,  # 0.01% per trade
        slippage: float = 0.00005,  # 0.005% slippage
    ):
        """
        Initialize HFT evaluator.

        Args:
            transaction_cost: Transaction cost as a fraction of trade value
            slippage: Slippage as a fraction of trade value
        """
        self.transaction_cost = transaction_cost
        self.slippage = slippage

        # Accumulators
        self.reset()

    def reset(self):
        """Reset all accumulators."""
        self.all_predictions = []
        self.all_labels = []
        self.all_prices = []  # Future prices for P&L calculation
        self.all_current_prices = []  # Current prices

    def add_batch(
        self,
        predictions: torch.Tensor,  # Shape: (batch_size,) - predicted actions
        labels: torch.Tensor,  # Shape: (batch_size,) - true actions
        current_prices: torch.Tensor = None,  # Optional: current prices for P&L
        future_prices: torch.Tensor = None,  # Optional: future prices for P&L
    ):
        """
        Add a batch of predictions and labels.

        Args:
            predictions: Predicted actions (0=Buy, 1=Hold, 2=Sell)
            labels: True actions
            current_prices: Current prices (optional, for P&L calculation)
            future_prices: Future prices (optional, for P&L calculation)
        """
        # Convert to numpy
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()

        self.all_predictions.append(predictions)
        self.all_labels.append(labels)

        if current_prices is not None:
            if isinstance(current_prices, torch.Tensor):
                current_prices = current_prices.cpu().numpy()
            self.all_current_prices.append(current_prices)

        if future_prices is not None:
            if isinstance(future_prices, torch.Tensor):
                future_prices = future_prices.cpu().numpy()
            self.all_prices.append(future_prices)

    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute all evaluation metrics.

        Returns:
            Dictionary of metrics
        """
        if len(self.all_predictions) == 0:
            return {}

        # Concatenate all batches
        predictions = np.concatenate(self.all_predictions)
        labels = np.concatenate(self.all_labels)

        metrics = {}

        # 1. Classification accuracy
        metrics['accuracy'] = self._compute_accuracy(predictions, labels)

        # 2. Per-class accuracy
        for action_class in [0, 1, 2]:
            class_name = ['buy', 'hold', 'sell'][action_class]
            mask = labels == action_class
            if mask.sum() > 0:
                metrics[f'accuracy_{class_name}'] = (predictions[mask] == action_class).mean()

        # 3. Confusion matrix elements
        for true_class in [0, 1, 2]:
            for pred_class in [0, 1, 2]:
                true_name = ['buy', 'hold', 'sell'][true_class]
                pred_name = ['buy', 'hold', 'sell'][pred_class]
                mask = labels == true_class
                if mask.sum() > 0:
                    ratio = (predictions[mask] == pred_class).mean()
                    metrics[f'confusion_{true_name}_as_{pred_name}'] = ratio

        # 4. Trading metrics (if prices available)
        if len(self.all_prices) > 0 and len(self.all_current_prices) > 0:
            current_prices = np.concatenate(self.all_current_prices)
            future_prices = np.concatenate(self.all_prices)

            trading_metrics = self._compute_trading_metrics(
                predictions, current_prices, future_prices
            )
            metrics.update(trading_metrics)

        return metrics

    def _compute_accuracy(self, predictions: np.ndarray, labels: np.ndarray) -> float:
        """Compute classification accuracy."""
        return (predictions == labels).mean()

    def _compute_trading_metrics(
        self,
        actions: np.ndarray,
        current_prices: np.ndarray,
        future_prices: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute trading performance metrics.

        Args:
            actions: Predicted actions (0=Buy, 1=Hold, 2=Sell)
            current_prices: Current prices
            future_prices: Future prices

        Returns:
            Dictionary of trading metrics
        """
        metrics = {}

        # Calculate returns based on actions
        price_changes = (future_prices - current_prices) / current_prices

        # Map actions to position: Buy=+1, Hold=0, Sell=-1
        positions = np.where(actions == 0, 1,  # Buy
                            np.where(actions == 2, -1,  # Sell
                                   0))  # Hold

        # Calculate returns from positions
        # Return = position * price_change
        raw_returns = positions * price_changes

        # Apply transaction costs (only when taking a position)
        transaction_mask = positions != 0
        costs = np.zeros_like(raw_returns)
        costs[transaction_mask] = self.transaction_cost + self.slippage

        net_returns = raw_returns - costs

        # 1. Total P&L
        metrics['total_pnl'] = net_returns.sum()
        metrics['mean_pnl'] = net_returns.mean()

        # 2. Sharpe ratio (annualized, assuming daily returns)
        # For HFT, you might want to adjust the annualization factor
        if net_returns.std() > 0:
            sharpe = net_returns.mean() / net_returns.std()
            metrics['sharpe_ratio'] = sharpe * np.sqrt(252)  # Annualized
        else:
            metrics['sharpe_ratio'] = 0.0

        # 3. Win rate (percentage of profitable trades)
        traded_mask = positions != 0
        if traded_mask.sum() > 0:
            winning_trades = (net_returns[traded_mask] > 0).sum()
            total_trades = traded_mask.sum()
            metrics['win_rate'] = winning_trades / total_trades
            metrics['num_trades'] = total_trades
        else:
            metrics['win_rate'] = 0.0
            metrics['num_trades'] = 0

        # 4. Maximum drawdown
        cumulative_returns = np.cumsum(net_returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdown = running_max - cumulative_returns
        metrics['max_drawdown'] = drawdown.max()

        # 5. Profit factor (gross profit / gross loss)
        gross_profit = net_returns[net_returns > 0].sum()
        gross_loss = -net_returns[net_returns < 0].sum()

        if gross_loss > 0:
            metrics['profit_factor'] = gross_profit / gross_loss
        else:
            metrics['profit_factor'] = np.inf if gross_profit > 0 else 0.0

        # 6. Average win / average loss
        if traded_mask.sum() > 0:
            wins = net_returns[(net_returns > 0) & traded_mask]
            losses = net_returns[(net_returns < 0) & traded_mask]

            if len(wins) > 0:
                metrics['avg_win'] = wins.mean()
            else:
                metrics['avg_win'] = 0.0

            if len(losses) > 0:
                metrics['avg_loss'] = losses.mean()
            else:
                metrics['avg_loss'] = 0.0

            if len(losses) > 0 and len(wins) > 0:
                metrics['win_loss_ratio'] = abs(metrics['avg_win'] / metrics['avg_loss'])
            else:
                metrics['win_loss_ratio'] = 0.0

        # 7. Action distribution
        total_actions = len(actions)
        metrics['pct_buy'] = (actions == 0).sum() / total_actions
        metrics['pct_hold'] = (actions == 1).sum() / total_actions
        metrics['pct_sell'] = (actions == 2).sum() / total_actions

        return metrics

    def get_summary(self) -> str:
        """
        Get a formatted summary of metrics.

        Returns:
            Formatted string with all metrics
        """
        metrics = self.compute_metrics()

        if not metrics:
            return "No evaluation data available"

        lines = ["=" * 80, "HFT Evaluation Metrics", "=" * 80, ""]

        # Classification metrics
        lines.append("CLASSIFICATION METRICS:")
        lines.append(f"  Overall Accuracy:  {metrics.get('accuracy', 0):.4f}")
        lines.append(f"  Buy Accuracy:      {metrics.get('accuracy_buy', 0):.4f}")
        lines.append(f"  Hold Accuracy:     {metrics.get('accuracy_hold', 0):.4f}")
        lines.append(f"  Sell Accuracy:     {metrics.get('accuracy_sell', 0):.4f}")
        lines.append("")

        # Trading metrics
        if 'total_pnl' in metrics:
            lines.append("TRADING METRICS:")
            lines.append(f"  Total P&L:         {metrics.get('total_pnl', 0):.6f}")
            lines.append(f"  Mean P&L:          {metrics.get('mean_pnl', 0):.6f}")
            lines.append(f"  Sharpe Ratio:      {metrics.get('sharpe_ratio', 0):.4f}")
            lines.append(f"  Win Rate:          {metrics.get('win_rate', 0):.4f}")
            lines.append(f"  Profit Factor:     {metrics.get('profit_factor', 0):.4f}")
            lines.append(f"  Max Drawdown:      {metrics.get('max_drawdown', 0):.6f}")
            lines.append(f"  Num Trades:        {int(metrics.get('num_trades', 0))}")
            lines.append("")

            lines.append("ACTION DISTRIBUTION:")
            lines.append(f"  % Buy:             {metrics.get('pct_buy', 0):.2%}")
            lines.append(f"  % Hold:            {metrics.get('pct_hold', 0):.2%}")
            lines.append(f"  % Sell:            {metrics.get('pct_sell', 0):.2%}")
            lines.append("")

        lines.append("=" * 80)

        return "\n".join(lines)


def evaluate_hft_model(model, dataloader, device='cuda'):
    """
    Convenience function to evaluate a model on HFT data.

    Args:
        model: TRM model
        dataloader: DataLoader with HFT data
        device: Device to run evaluation on

    Returns:
        Dictionary of metrics
    """
    evaluator = HFTEvaluator()
    model.eval()

    with torch.no_grad():
        for batch in dataloader:
            # Extract data
            inputs = batch['inputs'].to(device)
            labels = batch['labels'].to(device)

            # Forward pass
            outputs = model(inputs)

            # Get predictions (assuming outputs are logits for each position)
            # Take the mean prediction across sequence positions
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs

            # Average across sequence dimension and get argmax
            predictions = logits.mean(dim=1).argmax(dim=-1)

            # Get majority label for this sequence
            # (assuming labels are repeated across sequence)
            true_labels = labels[:, 0]  # Take first position

            # Add to evaluator
            evaluator.add_batch(predictions, true_labels)

    return evaluator.compute_metrics()
