"""Ticker universe grouped by market and sector."""

from __future__ import annotations

import re

from finagent import companies
from finagent.companies import name_of  # noqa: F401  Used by the pages.

SECTORS: dict[str, dict[str, list[str]]] = {
    "US": {
        "Information Technology": ["AAPL", "MSFT", "MANH", "TER", "IDCC", "KLIC"],
        "Financials": ["JPM", "V", "SF", "JEF", "DFIN", "VBTX"],
        "Health Care": ["AMGN", "ELV", "HALO", "EHC", "HIMS", "NSTG"],
        "Consumer Discretionary": ["AMZN", "TSLA", "DECK", "CROX", "BOOT", "SONO", "LGIH"],
        "Consumer Staples": ["MDLZ", "KMB", "CASY", "CELH", "CALM", "JJSF"],
        "Industrials": ["LMT", "GE", "DE", "UPS", "BYRN", "MLKN"],
        "Energy": ["XOM", "CVX", "OVV", "APA", "REPX", "PARR"],
        "Utilities": ["D", "NEE", "VST", "NRG", "AWR", "AVA", "UTL"],
        "Real Estate": ["PLD", "EQIX", "REXR", "OHI"],
        "Materials": ["LIN", "SHW", "RS", "STLD", "MLI", "IOSP"],
        "Communication Services": ["GOOGL", "META", "PINS", "TTWO", "CNK", "YELP"],
    },
    "VN": {
        "Banking": [
            "VCB", "BID", "CTG", "TCB", "MBB", "VPB", "ACB", "STB", "HDB", "VIB", "SSB", "SHB", "TPB",
            "LPB", "MSB", "BVB", "ABB",
        ],
        "Real Estate": ["VHM", "VIC", "VRE", "BCM", "KDH", "NLG", "DRH", "HQC"],
        "Food & Beverage": ["VNM", "MSN", "SAB", "PAN", "VHC", "ANV", "IDI"],
        "Financial Services": ["SSI", "VND", "VCI", "HCM", "BSI", "FTS"],
        "Basic Resources": ["HPG", "GVR", "HSG", "NKG", "TVN", "VGS"],
        "Oil & Gas": ["GAS", "PLX", "PVS", "PVD", "PVC", "PVB"],
        "Retail": ["MWG", "PNJ", "FRT", "DGW", "PET", "ASG"],
        "Chemicals": ["DGC", "DPM", "DCM", "CSV", "BFC", "LAS"],
        "Construction & Materials": ["VCG", "REE", "CTD", "HHV", "LCG", "C4G"],
        "Utilities": ["POW", "PGV", "GEG", "HDG", "TDM", "BWE"],
        "Technology": ["FPT", "VGI", "CMG", "FOX", "ELC", "ITD"],
        "Transport & Logistics": ["VJC", "GMD", "HAH", "PVT", "VIP", "VTO"],
        "Health Care": ["DHG", "DMC", "TRA", "IMP", "DBD", "OPC"],
        "Insurance": ["BVH", "PVI", "MIG", "BMI", "BIC", "PGI"],
        "Personal & Household Goods": ["MSH", "TNG", "GIL", "TCM", "ADS"],
        "Travel & Leisure": ["VNG", "HVN", "OCH", "NVT", "DSN", "SKG"],
        "Media": ["YEG", "ABC", "VNB", "TTN"],
        "Automobiles & Parts": ["HAX", "DRC", "CSM", "TMT", "SVC", "HTL"],
        "Accommodation & Catering": ["DAH", "RIC", "CTC", "DXL"],
    },
}

MARKET_NAMES = {"US": "United States", "VN": "Vietnam"}
FINANCIAL_INDUSTRIES = ("Banks", "Insurance", "Capital Markets", "Asset Management", "Mortgage")

_LOOKUP = {
    ticker: (market, sector)
    for market, sectors in SECTORS.items()
    for sector, tickers in sectors.items()
    for ticker in tickers
}
# Funds have no statements, so they are left out.
_LOOKUP |= {t: ("US", sector) for t, sector in companies.well_known().items() if t not in _LOOKUP and sector != "Funds"}
_TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9\-]{0,11}$")


def market_of(ticker: str) -> str:
    return _LOOKUP.get(ticker, ("US", ""))[0]


def is_listed(ticker: str) -> bool:
    """Whether the ticker is one that the dashboard offers."""
    return ticker in _LOOKUP


def sector_of(ticker: str) -> str:
    return _LOOKUP.get(ticker, ("", None))[1] or companies.sector_of(ticker) or "Unclassified"


def is_financial(ticker: str, industry: str | None = None) -> bool:
    """Banks, brokers and insurers, whose statements do not fit industrial ratios.

    ``industry`` from the data source wins over the sector list: it covers symbols
    outside the list and leaves out card networks such as Visa.
    """
    if industry:
        return industry.startswith(FINANCIAL_INDUSTRIES)
    return sector_of(ticker) in {"Banking", "Financials", "Financial Services", "Insurance"}


def tickers_in(market: str, sector: str | None = None) -> list[str]:
    return sorted(t for t, (m, s) in _LOOKUP.items() if m == market and sector in (None, s))


def sector_peers(ticker: str) -> list[str]:
    """Companies of the same sector and market, those of the built-in list first."""
    market, sector = market_of(ticker), sector_of(ticker)
    others = companies.in_sector(sector) if market == "US" else []
    return [t for t in [*SECTORS[market].get(sector, []), *others] if t != ticker]


def benchmark_name(market: str) -> str:
    return "VN-Index" if market == "VN" else "S&P 500"


def currency_symbol(market: str) -> str:
    return "₫" if market == "VN" else "$"


def parse_tickers(raw: str) -> tuple[list[str], list[str]]:
    """Split free text into valid and rejected symbols, without duplicates."""
    valid: list[str] = []
    rejected: list[str] = []
    for item in re.split(r"[\s,;]+", raw.upper()):
        if not item:
            continue
        # Yahoo writes share classes with a dash: BRK.B is BRK-B.
        item = re.sub(r"\.([A-Z])$", r"-\1", item)
        bucket = valid if _TICKER_PATTERN.match(item) else rejected
        if item not in bucket:
            bucket.append(item)
    return valid, rejected
