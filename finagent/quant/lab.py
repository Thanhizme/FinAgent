"""Backtest any strategy the same way, check it for look-ahead and compare the results."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from finagent import paths
from finagent.analysis import analytics
from finagent.quant.market import History
from finagent.quant.strategies import Strategy, available

FOLDER = paths.QUANT / "strategies"
EQUAL_WEIGHT, INDEX = "equal_weight", "S&P 500"
CHECK_AT = (0.55, 0.75, 0.95)  # Points in the history where the look-ahead check cuts the data.
LARGEST_GROSS = 3.0  # More than this is a mistake in the weights rather than a plan.


@dataclass(frozen=True)
class Settings:
    """What has to be equal for two results to be comparable."""

    market: str
    tickers: tuple[str, ...]
    start: str  # First day that counts. The history before it is for learning.
    cost_bps: float = 15.0  # Per trade: 10 of fees and 5 of slippage, as in stage 6.
    borrow_bps: float = 100.0  # A year, on short positions.
    delay: int = 0  # 0 trades at the close that gave the signal, 1 at the close of the next session.


class LookAhead(ValueError):
    """Past decisions change when later prices are removed."""


def decide(strategy: type[Strategy], history: History) -> pd.DataFrame:
    """Weights of a fresh strategy, in the shape the simulation needs."""
    raw = strategy().weights(history)
    if not isinstance(raw, pd.DataFrame) or not raw.index.equals(history.dates):
        raise ValueError("weights() must return a DataFrame with one row per day of history.dates")
    unknown = set(raw.columns) - set(history.tickers)
    if unknown:
        raise ValueError(f"weights() has columns that are not tickers: {sorted(map(str, unknown))}")
    table = raw.reindex(columns=history.tickers).astype(float)
    if np.isinf(table.to_numpy()).any():
        raise ValueError("weights() contains infinite values")
    silent = table.isna().all(axis=1)
    # Nothing can be bought before it is listed.
    table = table.fillna(0.0).where(history.close.ffill().notna(), 0.0)
    table[silent] = np.nan
    table = table.ffill().fillna(0.0)
    gross = table.abs().sum(axis=1)
    if gross.max() > LARGEST_GROSS:
        raise ValueError(f"positions reach {gross.max():.1f} times the capital on {gross.idxmax():%d %b %Y}")
    return table


def check_look_ahead(full: pd.DataFrame, cut: pd.DataFrame) -> None:
    """Compare decisions made with all the data and with only the first part of it."""
    difference = (full.iloc[:len(cut)] - cut).abs().max(axis=1)
    if (difference > 1e-6).any():
        raise LookAhead(f"the decision of {difference.idxmax():%d %b %Y} changes when prices after "
                        f"{cut.index[-1]:%d %b %Y} are removed, so it uses the future (or random numbers "
                        "without a fixed seed)")


def simulate(close: pd.DataFrame, weights: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Daily results from the first day that counts.

    Positions are only traded when the wanted weights change. In between they drift with prices. Cash earns
    nothing.
    """
    changes = close.ffill().pct_change(fill_method=None).fillna(0.0)
    first = max(int(close.index.searchsorted(pd.Timestamp(settings.start))), 1 + settings.delay)
    if len(close) - first < 2:
        raise ValueError("not enough sessions after the start date")
    wanted, moves = weights.to_numpy(), changes.to_numpy()
    held, last = np.zeros(wanted.shape[1]), np.zeros(wanted.shape[1])
    rows = [(0.0, 0.0, 0.0, 0.0, 0.0)]
    for i in range(first, len(close)):
        target = wanted[i - 1 - settings.delay]
        turnover = 0.0
        if np.abs(target - last).max() > 1e-12:
            turnover, held, last = np.abs(target - held).sum(), target.copy(), target
        cost = turnover * settings.cost_bps / 1e4 - held.clip(max=0).sum() * settings.borrow_bps / 1e4 / 252
        gross, net = np.abs(held).sum(), held.sum()
        result = held @ moves[i]
        if result - cost <= -1:
            raise ValueError(f"all capital is lost on {close.index[i]:%d %b %Y}")
        rows.append((result - cost, turnover, cost, gross, net))
        held = held * (1 + moves[i]) / (1 + result)
    daily = pd.DataFrame(rows, close.index[first - 1:], columns=["return", "turnover", "cost", "gross", "net"])
    daily.insert(0, "equity", (1 + daily["return"]).cumprod())
    return daily


def summarise(daily: pd.DataFrame) -> dict[str, float]:
    """Figures for one strategy, before any risk-free rate."""
    figures = analytics.performance_metrics(daily["equity"])
    years = (len(daily) - 1) / analytics.TRADING_DAYS
    keys = ("total_return", "cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar")
    return {**{k: figures[k] for k in keys}, "turnover": daily["turnover"].sum() / years,
            "cost": daily["cost"].sum() / years, "gross": daily["gross"].iloc[1:].mean(),
            "net": daily["net"].iloc[1:].mean()}


def baselines(history: History, settings: Settings) -> dict[str, pd.DataFrame]:
    """What doing nothing clever would have earned: every stock in equal parts, and the index."""
    listed = history.close.ffill().notna().astype(float)
    out = {EQUAL_WEIGHT: simulate(history.close, listed.div(listed.sum(axis=1), axis=0), settings)}
    if history.index is not None:
        index = history.index.to_frame(INDEX)
        out[INDEX] = simulate(index, index.notna().astype(float), settings)
    return out


def folder_name(settings: Settings, name: str | None = None) -> str:
    return name or "-".join([settings.market, *settings.tickers])[:60]


def save(folder: Path, name: str, daily: pd.DataFrame, settings: Settings, **details) -> None:
    target = folder / name
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    weights = details.pop("weights", None)
    if weights is not None:
        weights.loc[daily.index[0]:].to_csv(target / "weights.csv", index_label="date")
    daily.to_csv(target / "daily.csv", index_label="date")
    details = {"settings": asdict(settings), "end": f"{daily.index[-1]:%Y-%m-%d}", **details}
    (target / "summary.json").write_text(json.dumps(details, indent=1), encoding="utf-8")


def _job(name: str, history: History) -> tuple[pd.DataFrame, float]:
    logging.disable(logging.WARNING)
    began = time.perf_counter()
    return decide(available()[name], history), time.perf_counter() - began


def run(names: list[str], history: History, settings: Settings, folder: Path, report=print) -> dict[str, str]:
    """Backtest and save the named strategies. Returns why any of them failed.

    A strategy that uses the future is not saved. Every calculation runs in a process of its own.
    """
    known, failed = available(), {}
    days = len(history.dates)
    cuts = [int(days * share) for share in CHECK_AT]
    parts: dict[str, dict[int, pd.DataFrame]] = {n: {} for n in names}
    seconds: dict[str, float] = {}
    with ProcessPoolExecutor(min(len(names) * (len(cuts) + 1), max((os.cpu_count() or 2) // 2, 1), 8)) as pool:
        jobs = {pool.submit(_job, n, history.first(size)): (n, size) for size in (days, *cuts) for n in names}
        for job in as_completed(jobs):
            name, size = jobs[job]
            try:
                parts[name][size], took = job.result()
                seconds[name] = max(seconds.get(name, 0.0), took)
            except Exception as error:
                failed.setdefault(name, f"{type(error).__name__}: {error}" if size == days else
                                  f"fails on the first {size} sessions alone: {type(error).__name__}: {error}")
    for name in names:
        try:
            if name not in failed:
                weights = parts[name][days]
                for size in cuts:
                    check_look_ahead(weights, parts[name][size])
                daily = simulate(history.close, weights, settings)
                save(folder, name, daily, settings, weights=weights, method=known[name].method,
                     description=known[name].description, seconds=round(seconds[name], 1))
        except ValueError as error:
            failed[name] = str(error)
        if name in failed:
            shutil.rmtree(folder / name, ignore_errors=True)  # An older result would look current.
        report(f"  {name}: {failed.get(name, 'done')}")
    for name, daily in baselines(history, settings).items():
        save(folder, name, daily, settings, method="baseline", description="")
    return failed


def results(folder: Path) -> tuple[dict[str, pd.DataFrame], dict[str, dict], list[str]]:
    """Daily results and details by strategy, and the names left out because their settings differ.

    The settings of the latest run count, which are those of the equal-weight baseline.
    """
    details = {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/summary.json"))}
    if EQUAL_WEIGHT not in details:
        return {}, {}, []
    current = details[EQUAL_WEIGHT]["settings"]
    other = [n for n, d in details.items() if d["settings"] != current]
    daily = {n: pd.read_csv(folder / n / "daily.csv", index_col="date", parse_dates=True)
             for n in details if n not in other}
    order = sorted(daily, key=lambda n: (details[n]["method"] == "baseline", details[n]["method"], n))
    return {n: daily[n] for n in order}, {n: details[n] for n in order}, other


def shared_days(daily: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Cut the results to the days they all cover."""
    days = None
    for frame in daily.values():
        days = frame.index if days is None else days.intersection(frame.index)
    return {n: frame.loc[days] for n, frame in daily.items()}


def comparison(daily: dict[str, pd.DataFrame], details: dict[str, dict]) -> pd.DataFrame:
    """One row of figures per strategy over the days they all cover."""
    rows = {n: {"method": method_label(details[n]["method"]), **summarise(f)} for n, f in shared_days(daily).items()}
    return pd.DataFrame.from_dict(rows, orient="index")


def method_label(method: str) -> str:
    return method.replace("_", " ").capitalize()
