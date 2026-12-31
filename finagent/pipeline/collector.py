"""
collector.py
------------
Sources:
  - Stock prices         : yfinance
  - Financial statements : yfinance
  - News & sentiment     : NewsAPI
  - Macro indicators     : yfinance (Schema E)
  - Industry data        : yfinance averaged from peers (Schema F)
  - Intraday data        : yfinance (Section 5)
"""

import json
import os
import re
import threading
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import StringIO

import numpy as np
import pandas as pd
import yfinance as yf
import requests
from dotenv import load_dotenv

from finagent import companies, paths

load_dotenv()

logger = logging.getLogger(__name__)

RAW_DATA_DIR = paths.RAW
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Requests spend their time waiting, so a few at once save most of it. More would
# risk being rate limited.
MAX_REQUESTS = 6
PROFILE_CACHE = RAW_DATA_DIR / "company_profiles.json"
PROFILE_MAX_AGE = 7 * 24 * 3600
# vnstock limits requests per minute and may end the process above that limit.
_VNSTOCK_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _vnstock() -> tuple:
    """Return vnstock's (Quote, Finance), or None for what is not installed.

    Loaded on first use: importing the package takes many seconds and only
    Vietnamese stocks need it.
    """
    try:
        from vnstock.api.quote import Quote
    except Exception:  # pragma: no cover - optional dependency
        Quote = None
    try:
        from vnstock import Finance
    except Exception:  # pragma: no cover - optional dependency
        Finance = None
    return Quote, Finance


class DataCollector:
    """
    Collects financial data from multiple sources and saves raw files to disk.

    Parameters
    ----------
    tickers : list[str]
    start_date : str  (YYYY-MM-DD)
    end_date   : str  (YYYY-MM-DD)
    market     : str  "GLOBAL" | "VN"
    """

    _BENCHMARK_TICKER = {
        "GLOBAL": "^SP500TR",
        "VN":     "^VNINDEX",
    }

    _VN_BENCHMARK_PROXY_COMPONENTS = [
        "VCB", "BID", "VHM", "VIC", "VNM", "MSN", "HPG", "FPT", "GAS", "MWG"
    ]

    _PEER_MAP = {
        # US peer pairs from the provided sector/cap table.
        # Each ticker maps to exactly one same-sector, same-cap peer.

        # Information Technology
        # Large cap
        "AAPL":  ["MSFT"],
        "MSFT":  ["AAPL"],
        # Mid cap
        "MANH":  ["TER"],
        "TER":   ["MANH"],
        # Small cap
        "IDCC":  ["KLIC"],
        "KLIC":  ["IDCC"],

        # Financials
        # Large cap
        "JPM":   ["V"],
        "V":     ["JPM"],
        # Mid cap
        "SF":    ["JEF"],
        "JEF":   ["SF"],
        # Small cap 
        "DFIN":  ["VBTX"],
        "VBTX":  ["DFIN"],

        # Health Care
        # Large cap
        "AMGN":  ["ELV"],
        "ELV":   ["AMGN"],
        # Mid cap
        "HALO":  ["EHC"],
        "EHC":   ["HALO"],
        # Small cap
        "HIMS":  ["NSTG"],
        "NSTG":  ["HIMS"],

        # Consumer Discretionary
        # Large cap
        "AMZN":  ["TSLA"],
        "TSLA":  ["AMZN"],
        # Mid cap
        "DECK":  ["CROX"],
        "CROX":  ["DECK"],
        # Small cap
        "BOOT":  ["SONO"],
        "SONO":  ["BOOT"],

        # Consumer Staples
        # Large cap
        "MDLZ":  ["KMB"],
        "KMB":   ["MDLZ"],
        # Mid cap
        "CASY":  ["CELH"],
        "CELH":  ["CASY"],
        # Small cap
        "CALM":  ["JJSF"],
        "JJSF":  ["CALM"],

        # Industrials
        # Large cap 
        "LMT":   ["GE"],
        "GE":    ["LMT"],
        # Mid cap
        "DE":    ["UPS"],
        "UPS":   ["DE"],
        # Small cap
        "BYRN":  ["MLKN"],
        "MLKN":  ["BYRN"],

        # Energy
        # Large cap
        "XOM":   ["CVX"],
        "CVX":   ["XOM"],
        # Mid cap
        "OVV":   ["APA"],
        "APA":   ["OVV"],
        # Small cap
        "REPX":  ["PARR"],
        "PARR":  ["REPX"],

        # Utilities
        # Large cap
        "D":     ["NEE"],
        "NEE":   ["D"],
        # Mid cap
        "VST":   ["NRG"],
        "NRG":   ["VST"],
        # Small cap
        "AWR":   ["AVA"],
        "AVA":   ["AWR"],

        # Real Estate
        # Large cap
        "PLD":   ["EQIX"],
        "EQIX":  ["PLD"],
        # Mid cap
        "REXR":  ["OHI"],
        "OHI":   ["REXR"],
        # Small cap
        "LGIH":  ["UTL"],
        "UTL":   ["LGIH"],

        # Materials
        # Large cap
        "LIN":   ["SHW"],
        "SHW":   ["LIN"],
        # Mid cap
        "RS":    ["STLD"],
        "STLD":  ["RS"],
        # Small cap
        "MLI":   ["IOSP"],
        "IOSP":  ["MLI"],

        # Communication Services
        # Large cap
        "GOOGL": ["META"],
        "META":  ["GOOGL"],
        # Mid cap
        "PINS":  ["TTWO"],
        "TTWO":  ["PINS"],
        # Small cap
        "CNK":   ["YELP"],
        "YELP":  ["CNK"],
    # VN peer pairs from the provided sector/cap table.
    # Each ticker maps to one same-sector, same-cap peer.

    # 1) Ngan hang
    "VCB": ["BID"],
    "BID": ["VCB"],
    "LPB": ["MSB"],
    "MSB": ["LPB"],
    "BVB": ["ABB"],
    "ABB": ["BVB"],
    "CTG": ["TCB"],
    "TCB": ["CTG"],
    "MBB": ["VPB"],
    "VPB": ["MBB"],
    "ACB": ["STB"],
    "STB": ["ACB"],
    "HDB": ["ACB"],
    "VIB": ["SSB"],
    "SSB": ["VIB"],
    "SHB": ["TPB"],
    "TPB": ["SHB"],

    # 2) Bat dong san
    "VRE": ["BCM"],
    "BCM": ["VRE"],
    "VHM": ["VIC"],
    "VIC": ["VHM"],
    "KDH": ["NLG"],
    "NLG": ["KDH"],
    "DRH": ["HQC"],
    "HQC": ["DRH"],

    # 3) Thuc pham & Do uong
    "SAB": ["VNM"],
    "VNM": ["MSN"],
    "MSN": ["VNM"],
    "PAN": ["VHC"],
    "VHC": ["PAN"],
    "ANV": ["IDI"],
    "IDI": ["ANV"],

    # 4) Dich vu tai chinh
    "SSI": ["VND"],
    "VND": ["SSI"],
    "VCI": ["HCM"],
    "HCM": ["VCI"],
    "BSI": ["FTS"],
    "FTS": ["BSI"],

    # 5) Tai nguyen co ban (Thep)
    "HPG": ["GVR"],
    "GVR": ["HPG"],
    "HSG": ["NKG"],
    "NKG": ["HSG"],
    "TVN": ["VGS"],
    "VGS": ["TVN"],

    # 6) Dau khi
    "GAS": ["PLX"],
    "PLX": ["GAS"],
    "PVS": ["PVD"],
    "PVD": ["PVS"],
    "PVC": ["PVB"],
    "PVB": ["PVC"],

    # 7) Ban le
    "MWG": ["PNJ"],
    "PNJ": ["MWG"],
    "FRT": ["DGW"],
    "DGW": ["FRT"],
    "PET": ["ASG"],
    "ASG": ["PET"],

    # 8) Hoa chat
    "DGC": ["DPM"],
    "DPM": ["DGC"],
    "DCM": ["CSV"],
    "CSV": ["DCM"],
    "BFC": ["LAS"],
    "LAS": ["BFC"],

    # 9) Xay dung & Vat lieu
    "VCG": ["REE"],
    "REE": ["VCG"],
    "CTD": ["HHV"],
    "HHV": ["CTD"],
    "LCG": ["C4G"],
    "C4G": ["LCG"],

    # 10) Tien ich (Dien, Nuoc)
    "POW": ["PGV"],
    "PGV": ["POW"],
    "GEG": ["HDG"],
    "HDG": ["GEG"],
    "TDM": ["BWE"],
    "BWE": ["TDM"],

    # 11) Cong nghe thong tin
    "FPT": ["VGI"],
    "VGI": ["FPT"],
    "CMG": ["FOX"],
    "FOX": ["CMG"],
    "ELC": ["ITD"],
    "ITD": ["ELC"],

    # 12) Van tai & Kho bai
    "VJC": ["GMD"],
    "GMD": ["VJC"],
    "HAH": ["PVT"],
    "PVT": ["HAH"],
    "VIP": ["VTO"],
    "VTO": ["VIP"],

    # 13) Y te & Duoc pham
    "DHG": ["DMC"],
    "DMC": ["DHG"],
    "TRA": ["IMP"],
    "IMP": ["TRA"],
    "DBD": ["OPC"],
    "OPC": ["DBD"],

    # 14) Bao hiem
    "BVH": ["PVI"],
    "PVI": ["BVH"],
    "MIG": ["BMI"],
    "BMI": ["MIG"],
    "BIC": ["PGI"],
    "PGI": ["BIC"],

    # 15) Hang ca nhan & Gia dung
    "MSH": ["PNJ"],
    "TNG": ["GIL"],
    "GIL": ["TNG"],
    "TCM": ["ADS"],
    "ADS": ["TCM"],

    # 16) Du lich & Giai tri
    "VNG": ["HVN"],
    "HVN": ["VNG"],
    "OCH": ["NVT"],
    "NVT": ["OCH"],
    "DSN": ["SKG"],
    "SKG": ["DSN"],

    # 17) Truyen thong
    "YEG": ["ABC"],
    "ABC": ["YEG"],
    "VNB": ["TTN"],
    "TTN": ["VNB"],

    # 18) O to & Phu tung
    "HAX": ["DRC"],
    "DRC": ["HAX"],
    "CSM": ["TMT"],
    "TMT": ["CSM"],
    "SVC": ["HTL"],
    "HTL": ["SVC"],

    # 19) Dich vu luu tru & An uong
    "DAH": ["RIC"],
    "RIC": ["DAH"],
    "CTC": ["DXL"],
    "DXL": ["CTC"],
    }

    _VN_TICKERS = {
        "VCB", "BID", "LPB", "MSB", "BVB", "ABB",
        "CTG", "TCB", "MBB", "VPB", "ACB", "STB", "HDB", "VIB", "SSB", "SHB", "TPB",
        "VRE", "BCM", "SAB",
        "VHM", "VIC", "KDH", "NLG", "DRH", "HQC",
        "VNM", "MSN", "PAN", "VHC", "ANV", "IDI",
        "SSI", "VND", "VCI", "HCM", "BSI", "FTS",
        "HPG", "GVR", "HSG", "NKG", "TVN", "VGS",
        "GAS", "PLX", "PVS", "PVD", "PVC", "PVB",
        "MWG", "PNJ", "FRT", "DGW", "PET", "ASG",
        "DGC", "DPM", "DCM", "CSV", "BFC", "LAS",
        "VCG", "REE", "CTD", "HHV", "LCG", "C4G",
        "POW", "PGV", "GEG", "HDG", "TDM", "BWE",
        "FPT", "VGI", "CMG", "FOX", "ELC", "ITD",
        "VJC", "GMD", "HAH", "PVT", "VIP", "VTO",
        "DHG", "DMC", "TRA", "IMP", "DBD", "OPC",
        "BVH", "PVI", "MIG", "BMI", "BIC", "PGI",
        "MSH", "TNG", "GIL", "TCM", "ADS",
        "VNG", "HVN", "OCH", "NVT", "DSN", "SKG",
        "YEG", "ABC", "VNB", "TTN",
        "HAX", "DRC", "CSM", "TMT", "SVC", "HTL",
        "DAH", "RIC", "CTC", "DXL",
    }

    _MACRO_TICKERS = {
        "gold_price":    "GC=F",
        "oil_price":     "CL=F",
        "usd_vnd":       "USDVND=X",
        "bond_yield":    "^TNX",
        "interest_rate": "^IRX",
    }

    # Module 1 raw schema contracts (strict order + no extra columns)
    _SCHEMA_PRICE = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    _SCHEMA_BENCHMARK = ["date", "ticker", "close", "volume"]
    _SCHEMA_PEER = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    _SCHEMA_NEWS = ["date", "ticker", "headline", "summary", "source", "sentiment", "event_type"]
    _SCHEMA_FUNDAMENTAL = [
        "date", "ticker", "revenue", "gross_profit", "operating_profit", "net_income", "eps",
        "total_assets", "total_liabilities", "equity", "total_debt", "cash", "operating_cash_flow",
        "capital_expenditure", "interest_expense", "tax_rate", "receivables", "inventory", "payble",
        "current_assets", "current_liabilities", "COGS", "roe", "roa", "pe", "pb",
        "shares_outstanding", "bvps", "dividend", "market_cap", "quote_price", "risk_free_rate", "market_risk_premium",
        "industry", "price_currency", "statement_currency",
    ]
    _SCHEMA_MACRO = [
        "date", "imf_global_growth", "fed_funds_rate", "oil_price", "us_gdp_growth", "us_interest_rate",
        "us_fx_rate", "us_fdi_inflow", "us_cpi", "vn_gdp_growth", "vn_interest_rate", "vn_fx_rate",
        "vn_fdi_inflow", "vn_cpi", "vn_unemployment",
    ]
    _SCHEMA_INDUSTRY = [
        "date", "industry_pe", "industry_pb", "industry_pe_1y", "industry_pe_5y", "industry_pb_1y", "industry_pb_5y",
    ]

    _SENTIMENT_POSITIVE = [
        "surge", "beat", "profit", "gain", "growth", "record", "rally",
        "up", "rise", "strong", "boost", "exceed", "outperform", "high",
        "upgrade", "bullish", "optimistic", "recovery", "rebound", "soar",
        "skyrocket", "buyback"
    ]
    _SENTIMENT_NEGATIVE = [
        "crash", "loss", "miss", "fall", "drop", "down", "cut", "risk",
        "warn", "decline", "weak", "below", "disappoint", "layoff", "fine",
        "downgrade", "bearish", "pessimistic", "plummet", "tumble", "slump",
        "bankrupt", "uncertainty"
    ]
    _EVENT_KEYWORDS = {
        "earnings":          ["earnings", "eps", "revenue", "profit", "quarterly", "results", "guidance", "beating", "missing"],
        "dividend":          ["dividend", "bonus", "ex-dividend", "payout", "yield", "distribution"],
        "m&a":               ["acquire", "merger", "buyout", "takeover", "deal", "acquisition"],
        "management_change": ["ceo", "resign", "appoint", "executive", "board", "chief"],
        "expansion":         ["expand", "launch", "open", "new market", "partnership", "contract"],
        "macro":             ["fed", "inflation", "cpi", "gdp", "interest rate", "central bank"],
        "legal":             ["lawsuit", "regulatory", "sanction", "compliance", "fine", "penalty", "sec", "investigation", "fraud"],
    }
    _MEDIA_RELEASE = re.compile(
        r"\b(?:web-?(?:dl|rip)|bluray|brrip|x26[45])\b", re.IGNORECASE
    )

    _NEWS_ENTITY_ALIASES = {
        "AAPL": ["Apple", "Apple Inc"],
        "MSFT": ["Microsoft", "Microsoft Corp"],
        "JPM": ["JPMorgan", "JPMorgan Chase", "JPMorgan Chase & Co"],
        "V": ["Visa", "Visa Inc"],
        "SF": ["Stifel", "Stifel Financial"],
        "JEF": ["Jefferies", "Jefferies Financial"],
        "DFIN": ["Donnelley Financial", "Donnelley Financial Solutions"],
        "VBTX": ["Veritex", "Veritex Holdings"],
    }
    _AMBIGUOUS_NEWS_TICKERS = {"V", "D", "GE", "F", "T"}
    _NEWS_FINANCE_CONTEXT_KEYWORDS = [
        "stock", "shares", "earnings", "revenue", "profit", "guidance",
        "company", "corp", "inc", "bank", "financial", "finance",
        "payment", "payments", "card", "cards", "merchant", "transaction",
        "analyst", "wall street", "quarter", "results", "investor", "market",
    ]
    _NEWS_EXCLUSION_KEYWORDS = {
        "V": [
            "h-1b", "immigration", "passport", "tourist visa", "visa assistance",
            "airport", "travel package", "luxury tour", "hotel", "trip",
        ],
    }

    def __init__(self, tickers, start_date, end_date, market="GLOBAL"):
        self.tickers      = tickers
        self.start_date   = start_date
        self.end_date     = end_date
        self.market       = market.upper()
        self.news_api_key = os.getenv("NEWS_API_KEY")
        self.fred_api_key = os.getenv("FRED_API_KEY")
        self._macro_lock  = threading.Lock()
        self._macro_df    = None
        logger.info("DataCollector initialised | tickers=%s | market=%s | %s to %s",
                    self.tickers, self.market, self.start_date, self.end_date)

    @property
    def _yf_end(self) -> str:
        """Yahoo excludes its end date, so ask for one day more than requested."""
        return (pd.Timestamp(self.end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    def _download(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        """Download daily bars for several Yahoo symbols in one batch, keyed by symbol.

        Symbols without data are asked for once more on their own, then left out.
        """
        symbols = list(dict.fromkeys(symbols))
        frames: dict[str, pd.DataFrame] = {}

        def download(group: list[str]) -> None:
            try:
                raw = yf.download(group, start=self.start_date, end=self._yf_end, auto_adjust=True,
                                  actions=True, progress=False, group_by="ticker")
            except Exception as e:
                logger.error("Download failed for %s: %s", ", ".join(group), e)
                return
            if raw is None or raw.empty:
                return
            for symbol in set(raw.columns.get_level_values(0)) & set(group):
                # A batch shares one calendar: drop the days this symbol did not trade.
                bars = raw[symbol].dropna(how="all")
                if not bars.empty:
                    bars = self._flatten(bars)
                    splits = bars.get("stock splits", pd.Series(0.0, bars.index))
                    bars = bars.drop(columns=["dividends", "stock splits", "capital gains"], errors="ignore")
                    frames[symbol] = self._apply_missed_splits(bars, splits) if symbol.endswith(".VN") else bars

        download(symbols)
        if len(symbols) > 1:
            for symbol in [s for s in symbols if s not in frames]:
                download([symbol])
        return frames

    @staticmethod
    def _apply_missed_splits(bars: pd.DataFrame, splits: pd.Series) -> pd.DataFrame:
        """Adjust earlier prices for bonus shares that Yahoo lists but dates days after the price fell.

        Vietcombank fell from 93,300 to 62,408 on 3 March 2025, the day its 1.495 bonus issue took effect, and
        Yahoo lists the issue on 12 March without adjusting the days before the fall. A fall only counts
        as missed when it matches the listed ratio, give or take a normal day.
        """
        bars, dates = bars.copy(), pd.to_datetime(bars["date"])
        prices = ["open", "high", "low", "close"]
        for row in splits.index[splits > 1.1]:
            near = (dates - dates[row]).abs() <= pd.Timedelta(days=30)
            change = bars["close"].pct_change()[near]
            missed = change[(change < -0.1) & ((change + 1) * splits[row] - 1).abs().lt(0.07)]
            if missed.empty:
                continue
            before = bars.index < missed.idxmin()
            bars[[*prices, "volume"]] = bars[[*prices, "volume"]].astype(float)
            bars.loc[before, prices] /= splits[row]
            bars.loc[before, "volume"] *= splits[row]
        return bars

    def _yf_symbol(self, ticker: str) -> str:
        """Normalize local ticker to provider symbol for yfinance."""
        t = (ticker or "").strip().upper()
        if not t:
            return t
        if t in self._VN_TICKERS and not t.endswith(".VN"):
            return f"{t}.VN"
        return t

    def _benchmark_candidates(self) -> list[str]:
        """Return benchmark symbol candidates by market.

        VNINDEX is not consistently available on yfinance, so keep fallbacks.
        """
        if self.market == "VN":
            return ["^VNINDEX", "VNINDEX", "VNINDEX.VN", "^VNI"]
        # Stock prices include reinvested dividends, so compare them with the
        # total return index. The price index is only a fallback.
        return ["^SP500TR", "^GSPC"]

    def _build_vnindex_proxy(self) -> pd.DataFrame:
        """Build a synthetic VNINDEX series from liquid VN large-cap constituents."""
        close_series = []
        used_components = []

        symbols = {ticker: self._yf_symbol(ticker) for ticker in self._VN_BENCHMARK_PROXY_COMPONENTS}
        frames = self._download(list(symbols.values()))
        for ticker, symbol in symbols.items():
            if symbol not in frames:
                continue
            s = (
                frames[symbol][["date", "close"]]
                .dropna(subset=["close"])
                .drop_duplicates(subset=["date"])
                .set_index("date")["close"]
                .sort_index()
                .rename(ticker)
            )
            if s.empty:
                continue
            close_series.append(s)
            used_components.append(ticker)

        if not close_series:
            return pd.DataFrame()

        closes = pd.concat(close_series, axis=1).sort_index().ffill()
        returns = closes.pct_change().replace([np.inf, -np.inf], np.nan)
        proxy_returns = returns.mean(axis=1, skipna=True)
        proxy_returns = proxy_returns.fillna(0.0)

        proxy_level = (1.0 + proxy_returns).cumprod() * 1000.0
        benchmark_df = proxy_level.rename("close").to_frame().reset_index()
        benchmark_df = benchmark_df.rename(columns={benchmark_df.columns[0]: "date"})
        benchmark_df.insert(1, "ticker", "VNINDEX_PROXY")
        benchmark_df["volume"] = np.nan
        benchmark_df = self._validate_df(benchmark_df, "benchmark_vnindex_proxy")

        if benchmark_df.empty:
            return benchmark_df

        self._save_csv(benchmark_df, "benchmark_VNINDEX_PROXY.csv")
        logger.warning(
            "Using VNINDEX proxy benchmark built from %d components: %s",
            len(used_components),
            ", ".join(used_components),
        )
        return benchmark_df

    def _fetch_vnindex_official(self) -> pd.DataFrame:
        """Fetch VNINDEX EOD from vnstock (VCI source) as the primary VN benchmark."""
        VnQuote, _ = _vnstock()
        if VnQuote is None:
            logger.warning("vnstock not available; skip official VNINDEX fetch.")
            return pd.DataFrame()

        try:
            with _VNSTOCK_LOCK:
                quote = VnQuote(symbol="VNINDEX", source="VCI")
                raw = quote.history(start=self.start_date, end=self.end_date, interval="1D")
            if raw is None or raw.empty:
                return pd.DataFrame()

            df = raw.copy()
            rename_map = {
                "time": "date",
                "tradingDate": "date",
            }
            df = df.rename(columns=rename_map)
            if "date" not in df.columns:
                return pd.DataFrame()

            if "volume" not in df.columns:
                df["volume"] = np.nan

            keep_cols = ["date", "open", "high", "low", "close", "volume"]
            df = df[[c for c in keep_cols if c in df.columns]].copy()
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            start_ts = pd.to_datetime(self.start_date, errors="coerce")
            end_ts = pd.to_datetime(self.end_date, errors="coerce")
            if pd.notna(start_ts):
                df = df[df["date"] >= start_ts]
            if pd.notna(end_ts):
                df = df[df["date"] <= end_ts]
            df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
            df.insert(1, "ticker", "VNINDEX")
            df = self._enforce_schema(df, self._SCHEMA_BENCHMARK)
            df = self._validate_df(df, "benchmark_vnindex_official")
            if df.empty:
                return df

            self._save_csv(df, "benchmark_VNINDEX_OFFICIAL.csv")
            logger.info("Fetched %d rows for official VNINDEX benchmark (vnstock:VCI).", len(df))
            return df
        except Exception as e:
            logger.error("Official VNINDEX fetch failed (vnstock:VCI): %s", e)
            return pd.DataFrame()

    def _get_news_search_terms(self, ticker: str) -> list[str]:
        ticker = ticker.upper()
        terms = [ticker]
        # A symbol alone also finds films and visa rules, so ask for the company by name.
        name = companies.name_of(ticker)
        aliases = self._NEWS_ENTITY_ALIASES.get(ticker) or ([name] if name else [])
        for alias in aliases:
            if alias not in terms:
                terms.append(alias)
        return terms

    def _empty_news_frame(self) -> pd.DataFrame:
        return pd.DataFrame(columns=self._SCHEMA_NEWS)

    def _build_ticker_news_query(self, ticker: str, user_query: str | None = None) -> str:
        terms = self._get_news_search_terms(ticker)
        if len(ticker) <= 2 and len(terms) > 1:
            return " OR ".join(f'"{term}"' if " " in term else term for term in terms[1:])

        query_terms = [f'"{term}"' if " " in term else term for term in terms]
        if user_query and ticker.upper() not in user_query.upper():
            query_terms.append(f'"{user_query}"' if " " in user_query else user_query)
        return " OR ".join(query_terms)

    def _text_contains_term(self, text: str, term: str) -> bool:
        text = text.lower()
        term = term.lower()
        if term.isalpha() and len(term) <= 5 and " " not in term:
            return re.search(rf"\b{re.escape(term)}\b", text) is not None
        return term in text

    def _is_relevant_news_article(self, article: dict, ticker: str) -> bool:
        text = " ".join(
            [
                article.get("title") or "",
                article.get("description") or "",
                article.get("content") or "",
                ((article.get("source") or {}).get("name") or ""),
            ]
        ).lower()
        # Release names such as "Title 1080p AMZN WEB-DL" only look like ticker mentions.
        if self._MEDIA_RELEASE.search(text):
            return False

        terms = self._get_news_search_terms(ticker)
        strong_terms = [term for term in terms if term.upper() != ticker.upper()]
        alias_match = any(self._text_contains_term(text, term) for term in strong_terms)
        ticker_match = self._text_contains_term(text, ticker)

        exclusion_terms = self._NEWS_EXCLUSION_KEYWORDS.get(ticker.upper(), [])
        if any(exclusion in text for exclusion in exclusion_terms):
            return False

        if ticker.upper() in self._AMBIGUOUS_NEWS_TICKERS:
            finance_context = any(
                self._text_contains_term(text, keyword)
                for keyword in self._NEWS_FINANCE_CONTEXT_KEYWORDS
            )
            return alias_match or (ticker_match and finance_context)

        if strong_terms:
            return alias_match or ticker_match
        return ticker_match

    def _flatten(self, raw):
        """Flatten yfinance MultiIndex columns and reset index to plain date column."""
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [c[0].lower() for c in raw.columns]
        else:
            raw.columns = [c.lower() for c in raw.columns]
        return raw.reset_index().rename(columns={"Date": "date", "Price": "date", "Datetime": "date"})

    def _save_csv(self, df, filename):
        """Persist DataFrame to data/raw/ as CSV."""
        if df is None or df.empty:
            logger.warning("Skipping save - empty: %s", filename)
            return None
        fp = RAW_DATA_DIR / filename
        try:
            df.to_csv(fp, index=False)
            logger.info("Saved raw data -> %s", fp)
            return fp
        except Exception as e:
            logger.error("Error saving %s: %s", filename, e)
            return None

    @staticmethod
    def _resolve_dividend_value(ticker_obj=None, info: dict | None = None) -> float:
        """Resolve annual dividend per share from available APIs.

        Fallback order:
        1) yfinance info.dividendRate
        2) yfinance info.trailingAnnualDividendRate
        3) Sum of dividend payments over trailing 365 days
        4) 0.0 when stock has no dividend or source is missing
        """
        info = info or {}

        def _num(v):
            try:
                if v is None:
                    return None
                fv = float(v)
                return fv if np.isfinite(fv) and fv >= 0 else None
            except Exception:
                return None

        for key in ("dividendRate", "trailingAnnualDividendRate"):
            v = _num(info.get(key))
            if v is not None:
                return v

        if ticker_obj is not None:
            try:
                div = ticker_obj.dividends
                if div is not None and not div.empty:
                    cutoff = pd.Timestamp.today(tz="UTC") - pd.Timedelta(days=365)
                    if getattr(div.index, "tz", None) is None:
                        cutoff = cutoff.tz_localize(None)
                    recent = div[div.index >= cutoff]
                    recent_sum = _num(recent.sum() if recent is not None else None)
                    if recent_sum is not None:
                        return recent_sum
            except Exception as e:
                logger.debug("Dividend history fallback unavailable: %s", e)

        return 0.0

    def _enforce_schema(self, df: pd.DataFrame, schema: list[str], rename_map: dict[str, str] | None = None) -> pd.DataFrame:
        """Keep only listed schema columns in order, adding missing columns as NaN."""
        out = df.copy() if df is not None else pd.DataFrame()
        if rename_map:
            out = out.rename(columns=rename_map)
        for col in schema:
            if col not in out.columns:
                out[col] = np.nan
        return out[schema]

    def _normalize_fundamental_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "capex": "capital_expenditure",
            "accounts_receivable": "receivables",
            "accounts_payable": "payble",
            "cogs": "COGS",
        }
        out = df.copy().rename(columns=rename_map)

        # Some tickers (e.g., growth stocks) may have no cash dividend reported by source.
        # Keep schema stable and downstream UI numeric by defaulting missing dividend to 0.0.
        out["dividend"] = pd.to_numeric(
            out.get("dividend", pd.Series(np.nan, index=out.index)),
            errors="coerce",
        ).fillna(0.0)

        if "tax_rate" not in out.columns:
            tax_exp = pd.to_numeric(out.get("income_tax_expense", pd.Series(np.nan, index=out.index)), errors="coerce")
            pre_tax = pd.to_numeric(out.get("pre_tax_income", pd.Series(np.nan, index=out.index)), errors="coerce")
            out["tax_rate"] = np.where(
                pre_tax.notna() & (pre_tax != 0),
                tax_exp / pre_tax,
                np.nan,
            )

        return self._enforce_schema(out, self._SCHEMA_FUNDAMENTAL)

    def _normalize_macro_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "us_gdp_growth" not in out.columns and "gdp" in out.columns:
            gdp = pd.to_numeric(out["gdp"], errors="coerce")
            # Prefer YoY growth for GDP fallback to avoid near-all-zero daily pct changes.
            out["us_gdp_growth"] = gdp.pct_change(periods=4)
        rename_map = {
            "us_10y_yield": "us_interest_rate",
            "dxy": "us_fx_rate",
            "fdi_inflow": "us_fdi_inflow",
            "fx_rate": "vn_fx_rate",
        }
        out = out.loc[:, ~out.columns.duplicated()]
        return self._enforce_schema(out, self._SCHEMA_MACRO, rename_map=rename_map)

    def _normalize_industry_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "industry_pe_1y" not in out.columns and "industry_pe" in out.columns:
            out["industry_pe_1y"] = pd.to_numeric(out["industry_pe"], errors="coerce").rolling(4, min_periods=1).mean()
        if "industry_pe_5y" not in out.columns and "industry_pe" in out.columns:
            out["industry_pe_5y"] = pd.to_numeric(out["industry_pe"], errors="coerce").rolling(20, min_periods=1).mean()
        if "industry_pb_1y" not in out.columns and "industry_pb" in out.columns:
            out["industry_pb_1y"] = pd.to_numeric(out["industry_pb"], errors="coerce").rolling(4, min_periods=1).mean()
        if "industry_pb_5y" not in out.columns and "industry_pb" in out.columns:
            out["industry_pb_5y"] = pd.to_numeric(out["industry_pb"], errors="coerce").rolling(20, min_periods=1).mean()
        return self._enforce_schema(out, self._SCHEMA_INDUSTRY)

    def _validate_df(self, df, name="DataFrame", date_col="date"):
        """
        Validate a time-series DataFrame (module1.md Section 5):
          1. Log missing value counts per column.
          2. Drop rows where ALL non-date columns are NaN.
          3. Ensure ascending date sort.
        """
        if df is None or df.empty:
            logger.warning("[validate] %s is empty.", name)
            return df
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            logger.warning("[validate] %s missing values:\n%s", name, missing.to_string())
        else:
            logger.info("[validate] %s - no missing values.", name)
        value_cols = [c for c in df.columns if c != date_col]
        before = len(df)
        df = df.dropna(subset=value_cols, how="all")
        if len(df) < before:
            logger.warning("[validate] %s dropped %d fully-empty rows.", name, before - len(df))
        if date_col in df.columns:
            df = df.sort_values(date_col).reset_index(drop=True)
        return df

    def fetch_stock_prices(self):
        """
        Schema (price_df): date, ticker, open, high, low, close, adj_close, volume
        """
        logger.info("Fetching price data for %s ...", ", ".join(self.tickers))
        symbols = {ticker: self._yf_symbol(ticker) for ticker in self.tickers}
        frames = self._download(list(symbols.values()))
        data_map = {}
        for ticker, symbol in symbols.items():
            if symbol not in frames:
                logger.warning("No price data for %s.", ticker)
                continue
            data_map[ticker] = self._price_frame(frames[symbol], ticker, self._SCHEMA_PRICE, f"{ticker}_price")
            self._save_csv(data_map[ticker], f"{ticker}_prices.csv")
            logger.info("Fetched %d rows for %s.", len(data_map[ticker]), ticker)
        return data_map

    def _price_frame(self, bars: pd.DataFrame, ticker: str, schema: list[str], name: str) -> pd.DataFrame:
        df = bars.copy()
        df.insert(1, "ticker", ticker)
        df["adj_close"] = df["close"]
        df = self._enforce_schema(df, schema).sort_values("date").reset_index(drop=True)
        return self._validate_df(df, name)

    def fetch_benchmark(self):
        """
        Schema (benchmark_df): date, ticker, open, high, low, close, volume
        GLOBAL -> ^SP500TR, then ^GSPC | VN -> vnstock official VNINDEX, then yfinance candidates, then proxy
        """
        if self.market == "VN":
            official_df = self._fetch_vnindex_official()
            if official_df is not None and not official_df.empty:
                return official_df

        for symbol in self._benchmark_candidates():
            logger.info("Fetching benchmark %s for market=%s ...", symbol, self.market)
            try:
                df = self._download([symbol]).get(symbol)
                if df is None:
                    continue
                df.insert(1, "ticker", symbol)
                df = self._enforce_schema(df, self._SCHEMA_BENCHMARK)
                df = df.sort_values("date").reset_index(drop=True)
                df = self._validate_df(df, "benchmark_df")
                self._save_csv(df, f"benchmark_{symbol.replace('^', '')}.csv")
                logger.info("Fetched %d rows for benchmark %s.", len(df), symbol)
                return df
            except Exception as e:
                logger.error("Failed benchmark %s: %s", symbol, e)

        if self.market == "VN":
            proxy_df = self._build_vnindex_proxy()
            if proxy_df is not None and not proxy_df.empty:
                logger.info("Fetched %d rows for VNINDEX proxy benchmark.", len(proxy_df))
                return proxy_df

        logger.warning("No benchmark data available for market=%s from configured candidates.", self.market)
        return pd.DataFrame()

    def fetch_peers(self, peers=None):
        """
        Schema per ticker (peer_df): date, ticker, open, high, low, close, adj_close, volume
        """
        if peers is None:
            primary = self.tickers[0] if self.tickers else ""
            peers = self._resolve_dynamic_peers(primary)
        if not peers:
            logger.warning("No peers resolved.")
            return {}
        logger.info("Fetching peer data for: %s ...", peers)
        symbols = {ticker: self._yf_symbol(ticker) for ticker in peers}
        frames = self._download(list(symbols.values()))
        peer_map = {}
        for ticker, symbol in symbols.items():
            if symbol not in frames:
                continue
            peer_map[ticker] = self._price_frame(frames[symbol], ticker, self._SCHEMA_PEER, f"{ticker}_peer")
            self._save_csv(peer_map[ticker], f"peer_{ticker}.csv")
            logger.info("Fetched %d rows for peer %s.", len(peer_map[ticker]), ticker)
        return peer_map

    @staticmethod
    def _company_profiles(tickers: list[str]) -> dict[str, dict]:
        """Sector and market cap by ticker. Kept for a week, because each one is a request."""
        try:
            stored = json.loads(PROFILE_CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stored = {}
        if not isinstance(stored, dict):
            stored = {}
        now = time.time()

        def fetch(ticker: str) -> dict | None:
            try:
                info = yf.Ticker(ticker).info or {}
            except Exception as e:
                logger.debug("No profile for %s: %s", ticker, e)
                return None
            if not info.get("sector"):
                return None
            return {"sector": info["sector"], "marketCap": info.get("marketCap"), "fetched": now}

        missing = [t for t in tickers if now - stored.get(t, {}).get("fetched", 0) > PROFILE_MAX_AGE]
        if missing:
            with ThreadPoolExecutor(MAX_REQUESTS) as pool:
                fetched = {t: p for t, p in zip(missing, pool.map(fetch, missing)) if p}
            if fetched:
                stored.update(fetched)
                try:
                    PROFILE_CACHE.write_text(json.dumps(stored, indent=1), encoding="utf-8")
                except OSError as e:
                    logger.warning("Could not store company profiles: %s", e)
        # An outdated profile is still a better guess than none.
        return {t: stored[t] for t in tickers if t in stored}

    def _market_cap_bucket(self, market_cap):
        if market_cap is None or pd.isna(market_cap):
            return None
        if market_cap >= 10_000_000_000:
            return "large"
        if market_cap >= 2_000_000_000:
            return "mid"
        return "small"

    def _resolve_dynamic_peers(self, primary: str) -> list[str]:
        """Resolve peers dynamically by sector and market-cap bucket with static fallback."""
        primary = (primary or "").upper()
        if not primary:
            return []

        fallback = self._PEER_MAP.get(primary, [t for t in self.tickers if t != primary])

        if primary in self._VN_TICKERS:
            logger.debug("VN ticker %s: using static _PEER_MAP (dynamic lookup skipped).", primary)
            return fallback

        try:
            profile = self._company_profiles([primary]).get(primary)
            if not profile:
                return fallback
            p_cap = profile["marketCap"]
            p_bucket = self._market_cap_bucket(p_cap)

            candidates = set(self._PEER_MAP.keys())
            for vals in self._PEER_MAP.values():
                candidates.update(vals)
            candidates.update(t.upper() for t in self.tickers)
            # Primary is not a VN ticker here, so VN symbols can never be its peers.
            candidates -= self._VN_TICKERS
            candidates.discard(primary)

            scored = []
            for candidate, other in self._company_profiles(sorted(candidates)).items():
                c_cap = other["marketCap"]
                same = other["sector"] == profile["sector"] and self._market_cap_bucket(c_cap) == p_bucket
                if same and c_cap is not None and p_cap is not None:
                    scored.append((abs(float(c_cap) - float(p_cap)), candidate))

            dynamic = [ticker for _, ticker in sorted(scored, key=lambda x: x[0])][:1]
            if not dynamic:
                for ticker in fallback:
                    if ticker not in dynamic:
                        dynamic.append(ticker)
                    if len(dynamic) >= 1:
                        break
            return dynamic
        except Exception as e:
            logger.warning("Dynamic peer resolution failed for %s: %s", primary, e)
            return fallback

    @staticmethod
    def _quarter_label_to_date(label: str) -> str | None:
        text = str(label or "").strip().upper()
        m = re.match(r"^(\d{4})-Q([1-4])$", text)
        if not m:
            return None
        year = int(m.group(1))
        quarter = int(m.group(2))
        month = quarter * 3
        period = pd.Period(f"{year}-{month:02d}", freq="M")
        return period.end_time.strftime("%Y-%m-%d")

    @staticmethod
    def _statement_date_columns(df: pd.DataFrame) -> list[str]:
        if df is None or df.empty:
            return []
        cols: list[str] = []
        for c in df.columns:
            if re.match(r"^\d{4}-Q[1-4]$", str(c).strip().upper()):
                cols.append(str(c))
        return cols

    @staticmethod
    def _pick_statement_row(df: pd.DataFrame, keywords: list[str]) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=float)
        source_col = "item_en" if "item_en" in df.columns else ("item" if "item" in df.columns else None)
        if source_col is None:
            return pd.Series(dtype=float)

        raw = df[source_col].fillna("").astype(str).str.lower()
        for kw in keywords:
            mask = raw.str.contains(kw.lower(), regex=False)
            if mask.any():
                return df.loc[mask].iloc[0]
        return pd.Series(dtype=float)

    def _row_to_timeseries(self, row: pd.Series, date_cols: list[str]) -> dict[str, float | None]:
        if row is None or row.empty:
            return {}
        out: dict[str, float | None] = {}
        for c in date_cols:
            date_key = self._quarter_label_to_date(c)
            if not date_key:
                continue
            val = pd.to_numeric(pd.Series([row.get(c)]), errors="coerce").iloc[0]
            out[date_key] = float(val) if pd.notna(val) else None
        return out

    def _build_fundamental_from_vnstock(self, ticker: str, info: dict | None = None, dividend_value: float | None = None) -> pd.DataFrame:
        _, VnFinance = _vnstock()
        if VnFinance is None:
            return pd.DataFrame()

        try:
            with _VNSTOCK_LOCK:
                fin = VnFinance(source="VCI", symbol=ticker, period="quarter", get_all=False, show_log=False)
                income = fin.income_statement()
                balance = fin.balance_sheet()
                cash_flow = fin.cash_flow()
        except Exception as e:
            logger.warning("vnstock fundamental fetch failed for %s: %s", ticker, e)
            return pd.DataFrame()

        date_cols = sorted(
            set(self._statement_date_columns(income))
            | set(self._statement_date_columns(balance))
            | set(self._statement_date_columns(cash_flow))
        )
        if not date_cols:
            logger.warning("vnstock returned no quarterly columns for %s", ticker)
            return pd.DataFrame()

        mapped = {
            "revenue": self._row_to_timeseries(self._pick_statement_row(income, ["net sales", "sales"]), date_cols),
            "gross_profit": self._row_to_timeseries(self._pick_statement_row(income, ["gross profit"]), date_cols),
            "operating_profit": self._row_to_timeseries(self._pick_statement_row(income, ["operating profit"]), date_cols),
            "net_income": self._row_to_timeseries(self._pick_statement_row(income, ["net profit/(loss) after tax", "net profit"]), date_cols),
            "interest_expense": self._row_to_timeseries(self._pick_statement_row(income, ["interest expenses", "interest expense"]), date_cols),
            "pre_tax_income": self._row_to_timeseries(self._pick_statement_row(income, ["before tax"]), date_cols),
            "income_tax_expense": self._row_to_timeseries(self._pick_statement_row(income, ["income tax expenses", "corporate income tax"]), date_cols),
            "cogs": self._row_to_timeseries(self._pick_statement_row(income, ["cost of sales"]), date_cols),
            "total_assets": self._row_to_timeseries(self._pick_statement_row(balance, ["total assets"]), date_cols),
            "equity": self._row_to_timeseries(self._pick_statement_row(balance, ["owner's equity", "owners equity"]), date_cols),
            "total_debt": self._row_to_timeseries(self._pick_statement_row(balance, ["total debt", "borrowings"]), date_cols),
            "cash": self._row_to_timeseries(self._pick_statement_row(balance, ["cash and cash equivalents", "cash equivalents", "cash"]), date_cols),
            "current_assets": self._row_to_timeseries(self._pick_statement_row(balance, ["current assets"]), date_cols),
            "current_liabilities": self._row_to_timeseries(self._pick_statement_row(balance, ["current liabilities"]), date_cols),
            "accounts_receivable": self._row_to_timeseries(self._pick_statement_row(balance, ["accounts receivable", "trade accounts receivable", "receivables"]), date_cols),
            "inventory": self._row_to_timeseries(self._pick_statement_row(balance, ["inventories", "inventory"]), date_cols),
            "accounts_payable": self._row_to_timeseries(self._pick_statement_row(balance, ["trade accounts payable", "payables"]), date_cols),
            "retained_earnings": self._row_to_timeseries(self._pick_statement_row(balance, ["undistributed earnings", "retained earnings"]), date_cols),
            "operating_cash_flow": self._row_to_timeseries(self._pick_statement_row(cash_flow, ["operating activities"]), date_cols),
            "capex": self._row_to_timeseries(self._pick_statement_row(cash_flow, ["purchases of fixed assets", "fixed assets and other long term assets"]), date_cols),
        }

        all_dates = sorted({d for values in mapped.values() for d in values.keys()})
        rows = []
        for date in all_dates:
            revenue = mapped["revenue"].get(date)
            net_income = mapped["net_income"].get(date)
            total_assets = mapped["total_assets"].get(date)
            equity = mapped["equity"].get(date)
            total_debt = mapped["total_debt"].get(date)

            if revenue is None and net_income is None and total_assets is None and equity is None:
                continue

            roe = (net_income / equity) if (net_income is not None and equity not in (None, 0)) else None
            roa = (net_income / total_assets) if (net_income is not None and total_assets not in (None, 0)) else None
            margin = (net_income / revenue) if (net_income is not None and revenue not in (None, 0)) else None
            debt_to_equity = (total_debt / equity) if (total_debt is not None and equity not in (None, 0)) else None

            rows.append({
                "date": date,
                "ticker": ticker,
                "revenue": revenue,
                "gross_profit": mapped["gross_profit"].get(date),
                "operating_profit": mapped["operating_profit"].get(date),
                "net_income": net_income,
                "total_assets": total_assets,
                "equity": equity,
                "total_debt": total_debt,
                "cash": mapped["cash"].get(date),
                "operating_cash_flow": mapped["operating_cash_flow"].get(date),
                "capex": mapped["capex"].get(date),
                "accounts_receivable": mapped["accounts_receivable"].get(date),
                "inventory": mapped["inventory"].get(date),
                "accounts_payable": mapped["accounts_payable"].get(date),
                "cogs": mapped["cogs"].get(date),
                "income_tax_expense": mapped["income_tax_expense"].get(date),
                "pre_tax_income": mapped["pre_tax_income"].get(date),
                "current_assets": mapped["current_assets"].get(date),
                "current_liabilities": mapped["current_liabilities"].get(date),
                "retained_earnings": mapped["retained_earnings"].get(date),
                "interest_expense": mapped["interest_expense"].get(date),
                "ebitda": None,
                "roe": roe,
                "roa": roa,
                "margin": margin,
                "debt_to_equity": debt_to_equity,
                "shares_outstanding": None,
                "bvps": None,
                "eps": None,
            })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

        info = info or {}
        def _info_float(key: str) -> float | None:
            val = info.get(key)
            return float(val) if val is not None else None

        df["pe"] = _info_float("trailingPE")
        df["pb"] = _info_float("priceToBook")
        df["dividend"] = dividend_value if dividend_value is not None else _info_float("dividendRate")
        df["market_cap"] = _info_float("marketCap")

        cols = [
            "date", "ticker",
            "revenue", "gross_profit", "operating_profit", "net_income", "eps",
            "total_assets", "total_liabilities", "equity", "total_debt", "cash", "operating_cash_flow",
            "capex", "accounts_receivable", "inventory", "accounts_payable", "cogs",
            "short_term_investments", "income_tax_expense", "pre_tax_income",
            "current_assets", "current_liabilities", "retained_earnings", "interest_expense", "ebitda", "market_cap",
            "roe", "roa", "pe", "pb", "margin", "debt_to_equity",
            "shares_outstanding", "bvps", "dividend", "risk_free_rate", "market_risk_premium",
        ]
        result = df[[c for c in cols if c in df.columns]]
        if "risk_free_rate" not in result.columns:
            result["risk_free_rate"] = np.nan
        if "market_risk_premium" not in result.columns:
            result["market_risk_premium"] = np.nan
        return result[[c for c in cols if c in result.columns]]

    @staticmethod
    def _merge_fundamental_frames(primary: pd.DataFrame, secondary: pd.DataFrame) -> pd.DataFrame:
        if primary is None or primary.empty:
            return secondary.copy() if secondary is not None else pd.DataFrame()
        if secondary is None or secondary.empty:
            return primary.copy()

        p = primary.copy()
        s = secondary.copy()
        p["date"] = pd.to_datetime(p["date"], errors="coerce")
        s["date"] = pd.to_datetime(s["date"], errors="coerce")

        key_cols = ["date", "ticker"]
        all_cols = sorted(set(p.columns) | set(s.columns))
        merged = p[key_cols].drop_duplicates().merge(s[key_cols].drop_duplicates(), on=key_cols, how="outer")
        for col in all_cols:
            if col in key_cols:
                continue
            p_col = p[[*key_cols, col]] if col in p.columns else pd.DataFrame(columns=[*key_cols, col])
            s_col = s[[*key_cols, col]] if col in s.columns else pd.DataFrame(columns=[*key_cols, col])
            tmp = merged.merge(p_col, on=key_cols, how="left", suffixes=("", "_p"))
            tmp = tmp.merge(s_col, on=key_cols, how="left", suffixes=("_p", "_s"))
            val_p = f"{col}_p" if f"{col}_p" in tmp.columns else col
            val_s = f"{col}_s" if f"{col}_s" in tmp.columns else col
            merged[col] = tmp[val_p].combine_first(tmp[val_s])

        merged = merged.sort_values("date").reset_index(drop=True)
        merged["date"] = pd.to_datetime(merged["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return merged

    def fetch_financial_statements(self):
        def fetch(ticker: str) -> pd.DataFrame | None:
            try:
                return self._fetch_statements(ticker)
            except Exception as e:
                logger.error("Failed financial statements for %s: %s", ticker, e)
                return None

        with ThreadPoolExecutor(MAX_REQUESTS) as pool:
            frames = dict(zip(self.tickers, pool.map(fetch, self.tickers)))
        return {ticker: df for ticker, df in frames.items() if df is not None}

    def _fetch_statements(self, ticker: str) -> pd.DataFrame | None:
        symbol = self._yf_symbol(ticker)
        logger.info("Fetching financial statements for %s (symbol=%s) ...", ticker, symbol)
        t = yf.Ticker(symbol)
        income = t.quarterly_financials
        balance = t.quarterly_balance_sheet
        cash_flow = t.quarterly_cashflow
        income_annual = t.income_stmt
        info = t.info
        dividend_value = self._resolve_dividend_value(ticker_obj=t, info=info)
        df_yf = self._build_fundamental(
            income,
            balance,
            cash_flow,
            info,
            ticker,
            dividend_value=dividend_value,
            income_annual=income_annual,
        )

        df_vn = pd.DataFrame()
        if ticker in self._VN_TICKERS:
            logger.info("Applying VN fundamental fallback order for %s: yfinance -> vnstock -> merge", ticker)
            df_vn = self._build_fundamental_from_vnstock(ticker=ticker, info=info, dividend_value=dividend_value)

        df = self._merge_fundamental_frames(df_yf, df_vn)
        if df.empty:
            # Funds and ETFs publish no statements; their prices are still useful.
            logger.warning("No financial statements for %s.", ticker)
            return None
        
        # Merge macro data for risk_free_rate
        try:
            macro_df = self.fetch_macro_indicators()
        except Exception as e:
            logger.warning("Failed to fetch macro indicators: %s", e)
            macro_df = None

        if macro_df is not None and not macro_df.empty:
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            macro_subset = macro_df[["date", "fed_funds_rate"]].copy()
            macro_subset = macro_subset.rename(columns={"fed_funds_rate": "risk_free_rate"})
            df = df.merge(macro_subset, on="date", how="left", suffixes=("", "_macro"))
            df["risk_free_rate"] = df["risk_free_rate"].fillna(df.get("risk_free_rate_macro"))
            df = df.drop(columns=[c for c in df.columns if c.endswith("_macro")], errors="ignore")
        
        # Fill missing risk_free_rate and market_risk_premium with defaults
        if "risk_free_rate" not in df.columns or df["risk_free_rate"].isna().all():
            df["risk_free_rate"] = 0.045
        else:
            df["risk_free_rate"] = df["risk_free_rate"].fillna(0.045)
        
        if "market_risk_premium" not in df.columns or df["market_risk_premium"].isna().all():
            df["market_risk_premium"] = 0.055
        else:
            df["market_risk_premium"] = df["market_risk_premium"].fillna(0.055)
        
        for column, key in (
            ("quote_price", "regularMarketPrice"),  # The price behind the market cap.
            ("industry", "industry"),
            ("price_currency", "currency"),
            ("statement_currency", "financialCurrency"),
        ):
            df[column] = info.get(key)

        df = self._normalize_fundamental_schema(df)
        df = self._validate_df(df, f"{ticker}_fundamental")
        self._save_csv(df, f"{ticker}_fundamental.csv")
        return df

    def _build_fundamental(
        self,
        income,
        balance,
        cash_flow,
        info,
        ticker,
        dividend_value: float | None = None,
        income_annual: pd.DataFrame | None = None,
    ):
        def _row(df, *keys):
            if df is None or df.empty:
                return pd.Series(dtype=float)
            for k in keys:
                if k in df.index:
                    return df.loc[k]
            return pd.Series(dtype=float)

        dates = set()
        
        if income is not None and not income.empty:
            dates.update(income.columns)
        if balance is not None and not balance.empty:
            dates.update(balance.columns)
        if cash_flow is not None and not cash_flow.empty:
            dates.update(cash_flow.columns)
        dates = sorted(list(dates), reverse=True)

        annual_interest_points: list[tuple[pd.Timestamp, float]] = []
        annual_interest_row = _row(
            income_annual,
            "Interest Expense",
            "Interest Expense Non Operating",
            "Interest Expense Non Operating And Other",
        )
        if annual_interest_row is not None and not annual_interest_row.empty:
            for col in annual_interest_row.index:
                ts = pd.to_datetime(col, errors="coerce")
                val = pd.to_numeric(pd.Series([annual_interest_row[col]]), errors="coerce").iloc[0]
                if pd.notna(ts) and pd.notna(val):
                    annual_interest_points.append((pd.Timestamp(ts), float(val)))
            annual_interest_points.sort(key=lambda item: item[0])

        def _quarterly_share_of_annual_interest(quarter_date: pd.Timestamp) -> float | None:
            if not annual_interest_points or pd.isna(quarter_date):
                return None
            eligible = [v for d, v in annual_interest_points if d <= quarter_date]
            annual = eligible[-1] if eligible else annual_interest_points[0][1]
            return float(annual) / 4

        rows = []
        for date in dates:
            def _v(s, _d=date):
                if _d in s.index:
                    v = s[_d]
                    return float(v) if pd.notna(v) else None
                return None
            
            rev = _v(_row(income, "Total Revenue", "Operating Revenue"))
            net_inc = _v(_row(income, "Net Income"))
            assets = _v(_row(balance, "Total Assets"))
            equity = _v(_row(balance, "Stockholders Equity", "Common Stock Equity"))
            debt = _v(_row(balance, "Total Debt"))
            current_assets = _v(_row(balance, "Current Assets"))
            current_liabilities = _v(_row(balance, "Current Liabilities"))
            retained_earnings = _v(_row(balance, "Retained Earnings"))
            interest_expense = _v(
                _row(
                    income,
                    "Interest Expense",
                    "Interest Expense Non Operating",
                    "Interest Expense Non Operating And Other",
                )
            )
            if interest_expense is None:
                interest_expense = _quarterly_share_of_annual_interest(pd.to_datetime(date, errors="coerce"))
            ebitda = _v(_row(income, "EBITDA"))
            
            if rev is None and net_inc is None and assets is None and equity is None:
                continue

            shares = _v(_row(balance, "Ordinary Shares Number", "Share Issued"))
            if shares is None:
                shares = _v(_row(income, "Basic Average Shares", "Diluted Average Shares"))

            roe = (net_inc / equity) if (net_inc and equity and equity != 0) else None
            roa = (net_inc / assets) if (net_inc and assets and assets != 0) else None
            margin = (net_inc / rev) if (net_inc and rev and rev != 0) else None
            debt_to_equity = (debt / equity) if (debt and equity and equity != 0) else None

            bvps = (equity / shares) if (equity and shares and shares != 0) else None

            eps = _v(_row(income, "Basic EPS", "Diluted EPS"))
            if eps is None and net_inc is not None and shares is not None and shares != 0:
                eps = net_inc / shares
            cfo = _v(_row(cash_flow, "Operating Cash Flow", "Total Cash From Operating Activities"))
            capex = _v(_row(cash_flow, "Capital Expenditure", "Capital Expenditures"))
            receivables = _v(_row(balance, "Accounts Receivable", "Receivables"))
            inventory = _v(_row(balance, "Inventory"))
            payables = _v(_row(balance, "Accounts Payable", "Payables"))
            cogs = _v(_row(income, "Cost Of Revenue", "Cost Of Goods And Services Sold"))
            short_term_investments = _v(_row(balance, "Other Short Term Investments", "Cash Cash Equivalents And Short Term Investments"))
            income_tax_expense = _v(_row(income, "Tax Provision", "Income Tax Expense"))
            pre_tax_income = _v(_row(income, "Pretax Income", "Income Before Tax"))
            rows.append({
                "date":               pd.Timestamp(date).strftime("%Y-%m-%d"),
                "ticker":             ticker,
                "revenue":            rev,
                "gross_profit":       _v(_row(income, "Gross Profit")),
                "operating_profit":   _v(_row(income, "Operating Income", "Total Operating Income As Reported")),
                "net_income":         net_inc,
                "eps":                eps,  
                "total_assets":       assets,
                "total_liabilities":  _v(_row(balance, "Total Liabilities Net Minority Interest")),
                "equity":             equity,
                "total_debt":         debt,
                "cash":               _v(_row(balance, "Cash And Cash Equivalents")),
                "operating_cash_flow": cfo,
                "capex":              capex,
                "accounts_receivable": receivables,
                "inventory":          inventory,
                "accounts_payable":   payables,
                "cogs":               cogs,
                "short_term_investments": short_term_investments,
                "income_tax_expense": income_tax_expense,
                "pre_tax_income":     pre_tax_income,
                "current_assets":      current_assets,
                "current_liabilities": current_liabilities,
                "retained_earnings":   retained_earnings,
                "interest_expense":    interest_expense,
                "ebitda":              ebitda,
                "roe":                roe,
                "roa":                roa,
                "margin":             margin,
                "debt_to_equity":     debt_to_equity,
                "shares_outstanding": shares, 
                "bvps":               bvps    
            })

        if not rows:
            logger.warning("No fundamental rows for %s.", ticker)
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        def _i(k):
            v = info.get(k)
            return float(v) if v is not None else None

        import numpy as np
        df["pe"]                 = _i("trailingPE")
        df["pb"]                 = _i("priceToBook")
        df["dividend"]           = dividend_value if dividend_value is not None else _i("dividendRate")
        df["market_cap"]         = _i("marketCap")

        cols = [
            "date", "ticker",
            "revenue", "gross_profit", "operating_profit", "net_income", "eps",
            "total_assets", "total_liabilities", "equity", "total_debt", "cash", "operating_cash_flow",
            "capex", "accounts_receivable", "inventory", "accounts_payable", "cogs",
            "short_term_investments", "income_tax_expense", "pre_tax_income",
            "current_assets", "current_liabilities", "retained_earnings", "interest_expense", "ebitda", "market_cap",
            "roe", "roa", "pe", "pb", "margin", "debt_to_equity",
            "shares_outstanding", "bvps", "dividend", "risk_free_rate", "market_risk_premium",
        ]
        result = df[[c for c in cols if c in df.columns]].sort_values("date").reset_index(drop=True)
        if "risk_free_rate" not in result.columns:
            result["risk_free_rate"] = np.nan
        if "market_risk_premium" not in result.columns:
            result["market_risk_premium"] = np.nan
        return result

    def fetch_news(self, query, page_size=50):
        """
        Schema (news_df): date, ticker, headline, summary, source, sentiment, event_type
        sentiment  : positive | negative | neutral
        event_type : earnings | dividend | m&a | management_change | expansion | legal | general
        """
        if not self.news_api_key:
            logger.error("NEWS_API_KEY not set in .env")
            return pd.DataFrame()
        try:
            frames = []
            for ticker in self.tickers:
                ticker_query = self._build_ticker_news_query(ticker, query)
                r = requests.get("https://newsapi.org/v2/everything", timeout=10, params={
                    "q": ticker_query, "pageSize": min(int(page_size), 100),
                    "apiKey": self.news_api_key, "language": "en", "sortBy": "publishedAt",
                })
                r.raise_for_status()
                articles = r.json().get("articles", [])
                relevant_articles = [
                    article for article in articles
                    if self._is_relevant_news_article(article, ticker)
                ]
                logger.info(
                    "News query for %s kept %d/%d relevant articles",
                    ticker,
                    len(relevant_articles),
                    len(articles),
                )
                ticker_df = self._build_news(relevant_articles, ticker)
                if ticker_df is not None and not ticker_df.empty:
                    frames.append(ticker_df)

            if not frames:
                logger.warning("No relevant news articles found for tickers=%s", self.tickers)
                empty_df = self._empty_news_frame()
                filename_stub = "_".join(self.tickers[:3])
                empty_df.to_csv(RAW_DATA_DIR / f"news_{filename_stub}.csv", index=False)
                logger.info("Saved empty raw data -> %s", RAW_DATA_DIR / f"news_{filename_stub}.csv")
                return empty_df

            df = pd.concat(frames, ignore_index=True)
            df = self._enforce_schema(df, self._SCHEMA_NEWS)
            df = self._validate_df(df, "news_df")
            filename_stub = "_".join(self.tickers[:3])
            self._save_csv(df, f"news_{filename_stub}.csv")
            logger.info("Fetched %d relevant articles for tickers=%s.", len(df), self.tickers)
            return df
        except Exception as e:
            logger.error("NewsAPI error: %s", e)
            return pd.DataFrame()

    def _build_news(self, articles, ticker):
        rows = []
        for a in articles:
            headline = a.get("title") or ""
            hl = headline.lower()
            sentiment = "neutral"
            if any(k in hl for k in self._SENTIMENT_POSITIVE):
                sentiment = "positive"
            elif any(k in hl for k in self._SENTIMENT_NEGATIVE):
                sentiment = "negative"
            event_type = "general"
            for etype, kws in self._EVENT_KEYWORDS.items():
                if any(k in hl for k in kws):
                    event_type = etype
                    break
            rows.append({
                "date":       (a.get("publishedAt") or "")[:10],
                "ticker":     ticker,
                "headline":   headline,
                "summary":    a.get("description") or "",
                "source":     (a.get("source") or {}).get("name") or "",
                "sentiment":  sentiment,
                "event_type": event_type,
            })
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    def fetch_macro_indicators(self):
        """Macro series in wide format, downloaded once per collector: statements need them too."""
        with self._macro_lock:
            if self._macro_df is None or self._macro_df.empty:
                self._macro_df = self._load_macro_indicators()
            return self._macro_df.copy()

    def _load_macro_indicators(self):
        """
        Schema (macro_df_wide): date, fed_funds_rate, us_10y_yield, us_cpi, dxy, gold_price, oil_price
        """
        data_frames = []

        def _fetch_fred_public(series_id: str, col_name: str) -> pd.DataFrame:
            """Read the CSV behind the FRED charts, which needs no API key."""
            resp = requests.get(
                "https://fred.stlouisfed.org/graph/fredgraph.csv", timeout=15,
                params={"id": series_id, "cosd": self.start_date, "coed": self.end_date},
            )
            resp.raise_for_status()
            df = pd.read_csv(StringIO(resp.text), na_values=".")
            df.columns = ["date", col_name]
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            return df.dropna().set_index("date")

        def _fetch_fred_series(series_id: str, col_name: str) -> pd.DataFrame:
            logger.info("Fetching macro from FRED API: %s (%s) ...", col_name, series_id)
            try:
                if not getattr(self, "fred_api_key", None):
                    return _fetch_fred_public(series_id, col_name)
                url = "https://api.stlouisfed.org/fred/series/observations"
                params = {
                    "series_id": series_id,
                    "api_key": getattr(self, "fred_api_key", None),
                    "file_type": "json",
                    "observation_start": self.start_date,
                    "observation_end": self.end_date,
                }
                resp = requests.get(url, params=params, timeout=15)
                resp.raise_for_status()
                payload = resp.json()
                observations = payload.get("observations", [])
                if not observations:
                    logger.warning("No data found for FRED series %s", series_id)
                    return pd.DataFrame()

                valid_obs = [obs for obs in observations if obs.get("value") not in (None, ".")]
                if not valid_obs:
                    return pd.DataFrame()

                df = pd.DataFrame(valid_obs)[["date", "value"]]
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                df = df.dropna(subset=["value"])
                if df.empty:
                    return pd.DataFrame()
                df = df.rename(columns={"value": col_name})
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.dropna(subset=["date"]).set_index("date")
                return df
            except Exception as e:
                logger.error("Failed FRED macro %s: %s", col_name, e)
                return pd.DataFrame()

        def _fetch_wb_series(country: str, indicator: str, col_name: str) -> pd.DataFrame:
            try:
                start_year = pd.Timestamp(self.start_date).year
                end_year = pd.Timestamp(self.end_date).year
                url = (
                    f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}"
                    f"?format=json&date={start_year - 5}:{end_year}&per_page=400"
                )
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                payload = resp.json()
                if not (isinstance(payload, list) and len(payload) > 1 and payload[1]):
                    logger.warning("World Bank %s/%s returned empty payload.", country, indicator)
                    return pd.DataFrame()

                rows = []
                for r in payload[1]:
                    y = r.get("date")
                    v = r.get("value")
                    if y is None or v is None:
                        continue
                    rows.append({"date": pd.Timestamp(f"{y}-01-01"), col_name: float(v)})

                if not rows:
                    logger.warning("World Bank %s/%s has no valid rows.", country, indicator)
                    return pd.DataFrame()

                return pd.DataFrame(rows).set_index("date").sort_index()
            except Exception as e:
                logger.error("Failed World Bank fetch %s/%s: %s", country, indicator, e)
                return pd.DataFrame()

        def _fetch_imf_world_growth() -> pd.DataFrame:
            logger.info("Fetching IMF global growth (NGDP_RPCH/W00) ...")
            try:
                start_year = pd.Timestamp(self.start_date).year
                end_year = pd.Timestamp(self.end_date).year
                periods = ",".join(str(y) for y in range(start_year, end_year + 1))
                url = f"https://www.imf.org/external/datamapper/api/v2/NGDP_RPCH/W00?periods={periods}"
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                payload = resp.json()

                values = payload.get("values", {})
                indicator_map = values.get("NGDP_RPCH", {}) if isinstance(values, dict) else {}
                world_map = indicator_map.get("W00", {}) if isinstance(indicator_map, dict) else {}

                rows = []
                for y, v in (world_map.items() if isinstance(world_map, dict) else []):
                    if v is None:
                        continue
                    rows.append({"date": pd.Timestamp(f"{y}-01-01"), "imf_global_growth": float(v)})

                if not rows:
                    logger.warning("IMF NGDP_RPCH/W00 aggregate not available in payload.")
                    return pd.DataFrame()
                return pd.DataFrame(rows).set_index("date").sort_index()
            except Exception as e:
                logger.error("Failed IMF global growth fetch: %s", e)
                return pd.DataFrame()

        def _fetch_imf_country_growth(country_code: str, col_name: str) -> pd.DataFrame:
            logger.info("Fetching IMF growth (NGDP_RPCH/%s) ...", country_code)
            try:
                start_year = pd.Timestamp(self.start_date).year
                end_year = pd.Timestamp(self.end_date).year
                periods = ",".join(str(y) for y in range(start_year, end_year + 1))
                url = f"https://www.imf.org/external/datamapper/api/v2/NGDP_RPCH/{country_code}?periods={periods}"
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                payload = resp.json()

                values = payload.get("values", {})
                indicator_map = values.get("NGDP_RPCH", {}) if isinstance(values, dict) else {}
                country_map = indicator_map.get(country_code, {}) if isinstance(indicator_map, dict) else {}
                if not country_map and isinstance(indicator_map, dict):
                    country_map = indicator_map.get("", {})

                rows = []
                for y, v in (country_map.items() if isinstance(country_map, dict) else []):
                    if v is None:
                        continue
                    rows.append({"date": pd.Timestamp(f"{y}-01-01"), col_name: float(v)})

                if not rows:
                    logger.warning("IMF NGDP_RPCH/%s returned no valid rows.", country_code)
                    return pd.DataFrame()
                return pd.DataFrame(rows).set_index("date").sort_index()
            except Exception as e:
                logger.error("Failed IMF growth fetch %s: %s", country_code, e)
                return pd.DataFrame()

        def _us_gdp_growth() -> pd.DataFrame:
            df = _fetch_fred_series("A191RL1Q225SBEA", "us_gdp_growth")
            if df.empty:
                logger.warning("FRED us_gdp_growth unavailable; using IMF NGDP_RPCH/USA fallback.")
                df = _fetch_imf_country_growth("USA", "us_gdp_growth")
            return df

        def _world_growth() -> pd.DataFrame:
            df = _fetch_imf_world_growth()
            if df.empty:
                logger.warning("IMF world aggregate unavailable; using World Bank world GDP growth fallback.")
                df = _fetch_wb_series("WLD", "NY.GDP.MKTP.KD.ZG", "imf_global_growth")
            return df

        tasks = [
            (_fetch_fred_series, "FEDFUNDS", "fed_funds_rate"),
            (_fetch_fred_series, "DGS10", "us_10y_yield"),
            (_fetch_fred_series, "CPIAUCSL", "us_cpi"),
            (_us_gdp_growth,),
            (_world_growth,),
            (_fetch_wb_series, "US", "BX.KLT.DINV.CD.WD", "us_fdi_inflow"),
            (_fetch_wb_series, "VN", "NY.GDP.MKTP.KD.ZG", "vn_gdp_growth"),
            (_fetch_wb_series, "VN", "FR.INR.LEND", "vn_interest_rate"),
            (_fetch_wb_series, "VN", "BX.KLT.DINV.CD.WD", "vn_fdi_inflow"),
            (_fetch_wb_series, "VN", "FP.CPI.TOTL.ZG", "vn_cpi"),
            (_fetch_wb_series, "VN", "SL.UEM.TOTL.ZS", "vn_unemployment"),
        ]
        yf_indicators = {
            "dxy": "DX-Y.NYB",
            "gold_price": "GC=F",
            "oil_price": "CL=F",
            "fx_rate": "USDVND=X",
        }
        logger.info("Fetching %d macro series ...", len(tasks) + len(yf_indicators))
        with ThreadPoolExecutor(MAX_REQUESTS) as pool:
            futures = [pool.submit(*task) for task in tasks]
            markets = self._download(list(yf_indicators.values()))
            data_frames = [f.result() for f in futures]
        data_frames = [df for df in data_frames if not df.empty]
        for name, symbol in yf_indicators.items():
            if symbol not in markets:
                logger.error("Failed yfinance macro %s.", name)
                continue
            df = markets[symbol][["date", "close"]].rename(columns={"close": name})
            df["date"] = pd.to_datetime(df["date"])
            data_frames.append(df.set_index("date"))

        if not data_frames:
            logger.warning("No macro data fetched.")
            return pd.DataFrame(columns=["date"])

        macro_df = pd.concat(data_frames, axis=1).reset_index()
        macro_df["date"] = pd.to_datetime(macro_df["date"])
        macro_df = macro_df.sort_values("date").reset_index(drop=True)

        value_cols = [c for c in macro_df.columns if c != "date"]
        macro_df[value_cols] = macro_df[value_cols].ffill()

        start_ts = pd.to_datetime(self.start_date)
        end_ts = pd.to_datetime(self.end_date)
        macro_df = macro_df[(macro_df["date"] >= start_ts) & (macro_df["date"] <= end_ts)].reset_index(drop=True)

        macro_df = macro_df.dropna(how='all', subset=value_cols).reset_index(drop=True)

        macro_df["date"] = macro_df["date"].dt.strftime("%Y-%m-%d")

        macro_df = self._normalize_macro_schema(macro_df)

        df = self._validate_df(macro_df, "macro_df_wide")
        self._save_csv(df, "macro_indicators.csv")
        logger.info("Macro fetched: %d rows (FRED Direct API + YFinance).", len(df))
        
        return df
    
    def fetch_industry_data(self, peers=None):
        """
        Schema (industry_df): date, industry_roe, industry_margin, industry_pe, industry_pb
        """
        if peers is None:
            primary = self.tickers[0] if self.tickers else ""
            peers = self._PEER_MAP.get(primary, [t for t in self.tickers if t != primary])

        if not peers:
            logger.warning("No peers for industry data - returning empty.")
            return pd.DataFrame(columns=self._SCHEMA_INDUSTRY)

        logger.info("Computing historical industry data from peers: %s ...", peers)
        all_peer_data = []

        for ticker in peers:
            try:
                symbol = self._yf_symbol(ticker)
                t = yf.Ticker(symbol)
                inc = t.quarterly_financials
                bal = t.quarterly_balance_sheet

                try:
                    price_hist = t.history(start=self.start_date, end=self._yf_end, interval="1d")
                    if isinstance(price_hist.index, pd.DatetimeIndex):
                        if price_hist.index.tz is not None:
                            price_hist.index = price_hist.index.tz_localize(None)
                    else:
                        price_hist.index = pd.to_datetime(price_hist.index, errors='coerce')
                    price_series = price_hist["Close"] if "Close" in price_hist.columns else None
                except Exception:
                    price_series = None

                dates = set()
                if inc is not None and not inc.empty: dates.update(inc.columns)
                if bal is not None and not bal.empty: dates.update(bal.columns)
                
                for d in dates:
                    def _v(df, key1, key2=None):
                        if df is not None and d in df.columns:
                            if key1 in df.index: return float(df.loc[key1, d]) if pd.notna(df.loc[key1, d]) else None
                            if key2 and key2 in df.index: return float(df.loc[key2, d]) if pd.notna(df.loc[key2, d]) else None
                        return None
                    
                    net_inc = _v(inc, "Net Income")
                    rev = _v(inc, "Total Revenue", "Operating Revenue")
                    eq = _v(bal, "Stockholders Equity", "Common Stock Equity")
                    shares = _v(bal, "Ordinary Shares Number", "Share Issued")
                        
                    roe = (4 * net_inc / eq) if (net_inc and eq and eq != 0) else None
                    margin = (net_inc / rev) if (net_inc and rev and rev != 0) else None

                    price_at_date = None
                    if price_series is not None and not price_series.empty:
                        d_ts = pd.Timestamp(d).tz_localize(None)
                        eligible = price_series[price_series.index <= d_ts]
                        if not eligible.empty:
                            price_at_date = float(eligible.iloc[-1])

                    pe = None
                    if price_at_date and net_inc and shares and shares > 0:
                        annualised_eps = 4 * net_inc / shares
                        if annualised_eps > 0:
                            pe = price_at_date / annualised_eps

                    pb = None
                    if price_at_date and eq and shares and shares > 0:
                        bvps = eq / shares
                        if bvps > 0:
                            pb = price_at_date / bvps

                    if roe is not None or margin is not None:
                        all_peer_data.append({
                            "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                            "roe": roe,
                            "margin": margin,
                            "pe": pe,
                            "pb": pb,
                        })
            except Exception as e:
                logger.error("Failed historical data for peer %s: %s", ticker, e)

        if not all_peer_data:
            logger.warning("No historical peer data found.")
            return pd.DataFrame()

        df_peers = pd.DataFrame(all_peer_data)
        industry_df = df_peers.groupby('date').mean().reset_index()
        
        industry_df = industry_df.rename(columns={
            "roe": "industry_roe",
            "margin": "industry_margin",
            "pe": "industry_pe",
            "pb": "industry_pb",
        })
        
        industry_df = industry_df.sort_values("date").reset_index(drop=True)
        industry_df = self._normalize_industry_schema(industry_df)
        df = self._validate_df(industry_df, "industry_df")
        self._save_csv(df, "industry_data.csv")
        logger.info("Historical Industry data compiled: %d quarters.", len(df))
        
        return df

    def fetch_intraday(self, interval="5m", period="5d"):
        """
        Schema (intraday_df): timestamp, ticker, price, volume
        interval : "1m" | "5m" | "15m" | "30m" | "60m" | "90m"
        period   : "1d" | "5d" | "1mo"
        """
        data_map = {}
        for ticker in self.tickers:
            symbol = self._yf_symbol(ticker)
            logger.info("Fetching intraday %s for %s (symbol=%s, period=%s)...", interval, ticker, symbol, period)
            try:
                raw = yf.download(symbol, period=period, interval=interval,
                                  auto_adjust=True, progress=False)
                if raw is None or raw.empty:
                    logger.warning("No intraday data for %s.", ticker)
                    continue
                df = self._flatten(raw)
                df = df.rename(columns={"date": "timestamp"})
                df = pd.DataFrame({
                    "timestamp": df["timestamp"],
                    "ticker":    ticker,
                    "price":     df["close"],
                    "volume":    df["volume"],
                }).sort_values("timestamp").reset_index(drop=True)
                df = self._validate_df(df, f"{ticker}_intraday", date_col="timestamp")
                data_map[ticker] = df
                self._save_csv(df, f"{ticker}_intraday_{interval}.csv")
                logger.info("Fetched %d intraday bars for %s.", len(df), ticker)
            except Exception as e:
                logger.error("Failed intraday %s: %s", ticker, e)
        return data_map

