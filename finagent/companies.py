"""Company names and sectors, and whether an article is about a company as an investment."""

from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path

# Words that say little on their own, so the next word is needed to recognise the company.
_GENERIC = {"American", "Bank", "Core", "Digital", "First", "General", "Home", "International", "Mobile", "National",
            "New", "Pacific", "Southern", "The", "Union", "United", "Vietnam", "Viet", "West"}
_ALIASES = {
    "GOOGL": ["Google", "Alphabet"], "META": ["Meta Platforms", "Facebook", "Instagram"], "GE": ["GE Aerospace"],
    "JPM": ["JPMorgan", "JP Morgan"], "XOM": ["Exxon"], "D": ["Dominion Energy"], "KO": ["Coca-Cola"],
    "VCB": ["Vietcombank"], "BID": ["BIDV"], "CTG": ["VietinBank"], "TCB": ["Techcombank"], "MBB": ["MB Bank"],
    "VPB": ["VPBank"], "VIC": ["Vingroup", "VinFast"], "VHM": ["Vinhomes"], "VRE": ["Vincom Retail"],
    "VNM": ["Vinamilk"], "MSN": ["Masan"], "HPG": ["Hoa Phat"], "FPT": ["FPT Corp", "FPT Software"],
    "MWG": ["Mobile World", "The Gioi Di Dong"], "GAS": ["PetroVietnam Gas", "PV Gas"], "SSI": ["SSI Securities"],
    "PNJ": ["Phu Nhuan Jewelry"], "PLX": ["Petrolimex"], "VJC": ["Vietjet"], "HVN": ["Vietnam Airlines"],
    "SAB": ["Sabeco"], "GVR": ["Vietnam Rubber"], "POW": ["PV Power"], "VND": ["VNDirect"],
}
_MONEY = re.compile(
    r"\b(?:stocks?|shares?|shareholders?|earnings|revenue|profits?|sales|guidance|analysts?|investors?|invest\w*|"
    r"wall street|quarter\w*|results|market|markets|valuation|dividends?|buyback|price target|upgrade[ds]?|"
    r"downgrade[ds]?|nasdaq|nyse|s&p|dow|billion|trillion|ceo|cfo|merger|acqui\w+|antitrust|deal|ipo|etf|"
    r"portfolio|bank|export|capex)\b", re.IGNORECASE)
# The same word with another meaning.
_OTHER_SENSE = {"V": re.compile(
    r"\bvisas?\s+(?:rules?|polic\w+|appli\w+|bans?|free|holders?|program\w*|fees?|require\w+|process\w*|"
    r"restrict\w+|backlog|interviews?|waivers?|overstay\w*|sponsor\w*)\b", re.IGNORECASE)}
_RELEASE = re.compile(r"\b(?:web-?(?:dl|rip)|blu-?ray|brrip|[hx]\.?26[45]|\d{3,4}p|s\d{2}e\d{2}|portable|torrent)\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def _companies() -> dict[str, tuple[str, str]]:
    with Path(__file__).with_name("companies.csv").open(encoding="utf-8", newline="") as file:
        return {ticker: (name, sector) for ticker, name, sector in csv.reader(file)}


def name_of(ticker: str) -> str | None:
    """Short company name, or None for a symbol that is not in ``companies.csv``."""
    return _companies().get(ticker, (None, None))[0]


def sector_of(ticker: str) -> str | None:
    """Sector of a well-known company that is not among the built-in stocks of ``universe``."""
    return _companies().get(ticker, (None, None))[1] or None


def well_known() -> dict[str, str]:
    """Sector of every company that is not among the built-in stocks of ``universe``."""
    return {ticker: sector for ticker, (_, sector) in _companies().items() if sector}


def in_sector(sector: str) -> list[str]:
    """Well-known US companies of ``sector`` that are not among the built-in stocks."""
    return [ticker for ticker, group in well_known().items() if group == sector]


def _known_as(ticker: str) -> list[str]:
    if ticker in _ALIASES:
        return _ALIASES[ticker]
    words = (name_of(ticker) or "").split()
    if not words:
        return []
    return [" ".join(words[:2]) if words[0] in _GENERIC else words[0]]


def about(ticker: str, headline: object, summary: object = "") -> bool:
    """Whether an article is about the company behind ``ticker``, and about business.

    News searches also return pirated films tagged AMZN and visa rules for V, so a ticker alone is not enough.
    """
    title = str(headline)
    text = f"{title} {summary}" if isinstance(summary, str) else title
    other = _OTHER_SENSE.get(ticker)
    if _RELEASE.search(text) or not _MONEY.search(text) or other and other.search(text):
        return False
    named = any(re.search(rf"\b(?:{re.escape(n)}|{re.escape(n.upper())})\b", text) for n in _known_as(ticker))
    listed = re.search(rf"(?:\$|\b(?:NASDAQ|NYSE|HOSE|HSX)\s*:\s*){re.escape(ticker)}\b", text)
    return bool(named or listed)
