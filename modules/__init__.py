"""
FinAgent Modules Package
------------------------
Exposes the four core pipeline modules:
  - collector   : Data acquisition from external APIs and sources
  - processor   : Data cleaning, normalisation, and feature engineering
  - visualizer  : Chart generation (trend, heatmap, distribution, rolling stats)
  - ai_agent    : LLM-powered natural language analysis
"""

from importlib import import_module

# Exported name -> module that defines it. Loaded on first access so that using
# one module does not import every data client and optimiser in the package.
_EXPORTS = {
    "DataCollector": "collector",
    "DataProcessor": "processor",
    "DataVisualizer": "visualizer",
    "AnalysisAgent": "ai_agent",
    "AIAgent": "ai_agent",
    "QuantStrategy": "quant_strategy",
    "Backtester": "backtester",
    "PortfolioOptimizer": "portfolio",
    "RiskManager": "risk_manager",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
