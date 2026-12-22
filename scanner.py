import json
import re
import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import yfinance as yf

OUT_PATH = Path("data/screener_latest.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

KR_UNIVERSE = {
    "005930.KS": ("삼성전자", "반도체"),
    "000660.KS": ("SK하이닉스", "반도체"),
    "005380.KS": ("현대차", "자동차"),
    "000270.KS": ("기아", "자동차"),
    "012330.KS": ("현대모비스", "자동차부품"),
    "105560.KS": ("KB금융", "금융"),
    "055550.KS": ("신한지주", "금융"),
    "086790.KS": ("하나금융지주", "금융"),
    "316140.KS": ("우리금융지주", "금융"),
    "032830.KS": ("삼성생명", "보험"),
    "000810.KS": ("삼성화재", "보험"),
    "035420.KS": ("NAVER", "IT"),
    "035720.KS": ("카카오", "IT"),
    "005490.KS": ("POSCO홀딩스", "철강/소재"),
    "051910.KS": ("LG화학", "화학"),
    "015760.KS": ("한국전력", "유틸리티"),
    "017670.KS": ("SK텔레콤", "통신"),
    "030200.KS": ("KT", "통신"),
    "033780.KS": ("KT&G", "필수소비재"),
    "018260.KS": ("삼성에스디에스", "IT서비스"),
}

US_UNIVERSE = {
    "AAPL": ("Apple", "Tech"),
    "MSFT": ("Microsoft", "Tech"),
    "NVDA": ("NVIDIA", "Semiconductor"),
    "GOOGL": ("Alphabet", "Tech"),
    "META": ("Meta", "Tech"),
    "AMZN": ("Amazon", "Consumer"),
    "JPM": ("JPMorgan", "Finance"),
    "BAC": ("Bank of America", "Finance"),
    "JNJ": ("Johnson & Johnson", "Healthcare"),
    "PFE": ("Pfizer", "Healthcare"),
    "KO": ("Coca-Cola", "Consumer"),
    "PEP": ("PepsiCo", "Consumer"),
    "O": ("Realty Income", "REIT"),
    "SCHD": ("Schwab US Div ETF", "ETF"),
    "VZ": ("Verizon", "Telecom"),
    "XOM": ("ExxonMobil", "Energy"),
}


def _to_float(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if np.isfinite(val) else None
    s = str(val).replace(",", "").replace("%", "").replace("원", "").replace("배", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def _fetch_naver_kr(symbol: str) -> dict:
    code = symbol.split(".")[0].zfill(6)
    url = f"https://finance.naver.com/item/main.naver?code={code}"
    out = {}
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("euc-kr", errors="ignore")
        m_price = re.search(r'class="no_today".*?<span class="blind">([\d,]+)</span>', html, re.S)
        if m_price:
            out["price"] = _to_float(m_price.group(1))
        for key, pat in [
            ("per", r'id="_per"[^>]*>([\d,.-]+)</em>'),
            ("pbr", r'id="_pbr"[^>]*>([\d,.-]+)</em>'),
            ("div_yield", r'id="_dvr"[^>]*>([\d,.-]+)</em>'),
            ("target", r'투자의견.*?<em>([\d,]+)</em>'),
        ]:
            m = re.search(pat, html, re.S)
            if m:
                val = _to_float(m.group(1))
                if val is not None and val > 0:
                    out[key] = val
    except Exception:
        pass
    return out


def _fetch_stooq_us(symbol: str) -> float:
    stooq_sym = f"{symbol.lower().replace('.', '-')}.us"
    url = f"https://stooq.com/q/l/?s={stooq_sym}&f=sd2t2ohlcv&h&e=csv"
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").strip().splitlines()
        if len(lines) >= 2:
            cols = lines[1].split(",")
            if len(cols) >= 7:
                val = _to_float(cols[6
