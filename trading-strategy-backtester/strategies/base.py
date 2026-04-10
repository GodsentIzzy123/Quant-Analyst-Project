"""
Abstract base class for all trading strategies.

Every strategy must implement `generate_signals()` which returns a DataFrame
with a 'signal' column containing position targets: +1 (long), -1 (short), 0 (flat).
"""

from abc import ABC, abstractmethod
from enum import IntEnum
from dataclasses import dataclass
import pandas as pd


class Signal(IntEnum):
    SHORT = -1
    FLAT = 0
    LONG = 1


@dataclass
class StrategyConfig:
    """Common configuration shared by all strategies."""
    name: str
    description: str


class Strategy(ABC):
    """
    Base class for trading strategies.

    Subclasses implement generate_signals() to produce position targets
    from price data. The backtesting engine consumes these signals.
    """

    def __init__(self, name: str, description: str = ""):
        self.config = StrategyConfig(name=name, description=description)

    @property
    def name(self) -> str:
        return self.config.name

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate trading signals from price data.

        Args:
            data: DataFrame with at minimum a 'close' column (and 'open', 'high', 'low', 'volume').

        Returns:
            DataFrame with all original columns plus:
              - 'signal': position target (+1, -1, 0)
              - Any strategy-specific indicator columns
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}('{self.name}')"
