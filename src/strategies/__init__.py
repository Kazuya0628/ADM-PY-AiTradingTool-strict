"""Trading strategy modules.

The supervisor-judgment feed is standard-library only (realtime engine);
legacy AI/pattern strategies are imported lazily.
"""

from src.strategies.supervisor_judgment import Judgment, JudgmentFeed

__all__ = [
    "Judgment",
    "JudgmentFeed",
    "AIChartAnalyzer",
    "PatternDetector",
    "PatternSignal",
    "PatternType",
    "SignalDirection",
    "StrategyEngine",
    "TradeSignal",
    "MovingAverageCrossStrategy",
]

_LAZY = {
    "AIChartAnalyzer": "src.strategies.ai_analyzer",
    "PatternDetector": "src.strategies.pattern_detector",
    "PatternSignal": "src.strategies.pattern_detector",
    "PatternType": "src.strategies.pattern_detector",
    "SignalDirection": "src.strategies.pattern_detector",
    "StrategyEngine": "src.strategies.strategy_engine",
    "TradeSignal": "src.strategies.strategy_engine",
    "MovingAverageCrossStrategy": "src.strategies.ma_cross",
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(name)
