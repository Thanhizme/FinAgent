"""Command line of the strategy lab: ``python -m finagent.quant list`` or ``run``."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta

import pandas as pd

from finagent.quant import lab, market
from finagent.quant.strategies import available

LEARNING_DAYS = 756  # Calendar days, a little over 504 sessions, before the first day that counts.


def _day(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not a date such as 2026-07-01") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m finagent.quant", description="Backtest and compare strategies.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the strategies")
    run = commands.add_parser("run", help="backtest strategies on the same stocks, days and costs")
    run.add_argument("strategies", nargs="*", metavar="STRATEGY", help="names from the list (default: all)")
    run.add_argument("--market", choices=list(market.UNIVERSES), default="US")
    run.add_argument("--tickers", nargs="+", metavar="TICKER", help="default: about 20 large companies")
    run.add_argument("--start", type=_day, metavar="YYYY-MM-DD", help="first day that counts (default: 8 years ago)")
    run.add_argument("--end", type=_day, metavar="YYYY-MM-DD", help="last day used (default: yesterday)")
    run.add_argument("--cost", type=float, default=15.0, metavar="BPS", help="fees and slippage per trade (default: 15)")
    run.add_argument("--delay", type=int, choices=(0, 1), default=0,
                     help="0 trades at the close that gave the signal, 1 at the next close (default: 0)")
    return parser


def show(table: pd.DataFrame) -> str:
    percent = ["cagr", "volatility", "max_drawdown", "cost", "gross"]
    shown = table[["method", "cagr", "volatility", "sharpe", "max_drawdown", "turnover", "cost", "gross"]].copy()
    for column in shown.columns[1:]:
        shown[column] = table[column].map("{:.1%}".format if column in percent else "{:.2f}".format)
    return shown.rename(columns={"max_drawdown": "drawdown", "turnover": "turnover/yr", "cost": "cost/yr",
                                 "gross": "invested"}).to_string()


def main(arguments: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(arguments)
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
    known = available()
    if args.command == "list":
        for name, strategy in known.items():
            print(f"{lab.method_label(strategy.method):18} {name:16} {strategy.description}")
        return 0

    if unknown := [n for n in args.strategies if n not in known]:
        parser.error(f"unknown strategy: {', '.join(unknown)}. Choose from {', '.join(known)}")
    names = list(dict.fromkeys(args.strategies)) or list(known)
    if unsuited := [n for n in names if args.market not in known[n].markets]:
        print(f"Left out, not meant for {args.market} stocks: {', '.join(unsuited)}")
        names = [n for n in names if n not in unsuited]
    end = args.end or date.today() - timedelta(days=1)
    start = args.start or end - timedelta(days=round(365.25 * 10) - LEARNING_DAYS)
    if end >= date.today():
        parser.error("the end must be in the past")
    if start >= end:
        parser.error("the start must be before the end")
    if not names:
        parser.error("no strategy left to run")

    tickers = list(dict.fromkeys(t.upper() for t in args.tickers or market.UNIVERSES[args.market]))
    print(f"Loading {len(tickers)} stocks")
    try:
        history, left_out = market.load(tickers, args.market, start - timedelta(days=LEARNING_DAYS), end)
    except ValueError as error:
        print(error)
        return 1
    for ticker, reason in left_out.items():
        print(f"  {ticker} left out: {reason}")
    settings = lab.Settings(args.market, tuple(sorted(history.tickers)), start.isoformat() if args.start else
                            f"{start:%Y-%m}-01", args.cost, delay=args.delay)
    folder = lab.FOLDER / lab.folder_name(settings, None if args.tickers else args.market)
    print(f"Testing {len(names)} strategies on {len(history.tickers)} stocks")
    failed = lab.run(names, history, settings, folder)
    daily, details, other = lab.results(folder)
    table = lab.comparison(daily, details)
    days = lab.shared_days(daily)[lab.EQUAL_WEIGHT].index
    print(f"\n{days[1]:%d %b %Y} to {days[-1]:%d %b %Y}, after costs\n\n{show(table)}")
    if other:
        print(f"\nRun again to compare, their settings differ: {', '.join(other)}")
    if args.market == "VN" and any((f["net"] < f["gross"] - 1e-9).any() for f in daily.values()):
        print("\nSome strategies sell short, which is not possible for Vietnamese stocks in practice.")
    print(f"\nFiles: {folder}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
