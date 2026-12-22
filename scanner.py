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
                val = _to_float(cols[6])
                if val and val > 0:
                    return val
    except Exception:
        pass
    return 0.0


def _fetch_yf(symbol: str) -> dict:
    out = {}
    try:
        t = yf.Ticker(symbol)
        info = t.info or {}
        for k, keys in [
            ("price", ("currentPrice", "regularMarketPrice", "previousClose")),
            ("target", ("targetMeanPrice",)),
            ("per", ("forwardPE", "trailingPE")),
            ("pbr", ("priceToBook",)),
            ("peg", ("pegRatio",)),
        ]:
            for ik in keys:
                v = _to_float(info.get(ik))
                if v is not None and v > 0:
                    out[k] = v
                    break
        roe = _to_float(info.get("returnOnEquity"))
        if roe is not None:
            out["roe"] = roe * 100.0
        div_y = _to_float(info.get("dividendYield"))
        if div_y is not None:
            out["div_yield"] = div_y * 100.0
        if not out.get("price"):
            hist = t.history(period="5d")
            if hist is not None and not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    out["price"] = float(closes.iloc[-1])
    except Exception:
        pass
    return out


def _estimate_score_and_fair(market, price, target, per, pbr, peg, roe, div_yield):
    anchors = []
    if target and target > 0:
        anchors.append(target)
    if pbr and pbr > 0 and roe and roe > 0:
        fair_pbr = min(roe / 10.0, 2.5)
        anchors.append(price * (fair_pbr / pbr))
    if per and 0 < per < 30:
        anchors.append(price * (12.0 / per))

    fair_price = (sum(anchors) / len(anchors)) if anchors else (target or price)
    upside = ((fair_price - price) / price * 100.0) if (price > 0 and fair_price > 0) else 0.0

    score = 50
    if market == "KR":
        if pbr is not None and 0 < pbr < 1.0:
            score += 15
        elif pbr is not None and 0 < pbr < 1.5:
            score += 8
        if per is not None and 0 < per < 10:
            score += 15
        elif per is not None and 0 < per < 15:
            score += 8
    else:
        if peg is not None and 0 < peg < 1.0:
            score += 15
        elif peg is not None and 0 < peg < 1.5:
            score += 8
        if per is not None and 0 < per < 20:
            score += 10

    if roe is not None:
        if roe >= 15:
            score += 10
        elif roe >= 10:
            score += 5
    if div_yield >= 3.0:
        score += 10
    elif div_yield >= 1.5:
        score += 5
    if upside >= 20:
        score += 10
    elif upside >= 10:
        score += 5

    return round(float(fair_price), 2), round(float(upside), 1), int(min(100, max(0, score)))


def scan_market(universe: dict, market: str):
    results = []
    for sym, (name, sector) in universe.items():
        price = target = 0.0
        per = pbr = peg = roe = None
        div_yield = 0.0

        if market == "KR":
            nv = _fetch_naver_kr(sym)
            price = nv.get("price") or 0.0
            target = nv.get("target") or 0.0
            per, pbr = nv.get("per"), nv.get("pbr")
            div_yield = nv.get("div_yield") or 0.0
            if price == 0 or per is None or pbr is None:
                yfd = _fetch_yf(sym)
                price = price or (yfd.get("price") or 0.0)
                target = target or (yfd.get("target") or 0.0)
                per = per if per is not None else yfd.get("per")
                pbr = pbr if pbr is not None else yfd.get("pbr")
                roe = yfd.get("roe")
                div_yield = div_yield or (yfd.get("div_yield") or 0.0)
        else:
            yfd = _fetch_yf(sym)
            price = yfd.get("price") or 0.0
            target = yfd.get("target") or 0.0
            per, pbr, peg, roe = yfd.get("per"), yfd.get("pbr"), yfd.get("peg"), yfd.get("roe")
            div_yield = yfd.get("div_yield") or 0.0
            if price == 0:
                price = _fetch_stooq_us(sym)

        if price <= 0:
            continue

        fair_price, upside, score = _estimate_score_and_fair(
            market, price, target, per, pbr, peg, roe, div_yield
        )
        results.append({
            "ticker": sym,
            "name": name,
            "sector": sector,
            "price": round(price, 2) if market == "US" else int(round(price)),
            "fair_price": round(fair_price, 2) if market == "US" else int(round(fair_price)),
            "upside": upside,
            "score": score,
            "per": round(per, 2) if per is not None else None,
            "pbr": round(pbr, 2) if pbr is not None else None,
            "roe": round(roe, 1) if roe is not None else None,
            "div_yield": round(div_yield, 2),
        })

    return sorted(results, key=lambda x: (x["score"], x["upside"]), reverse=True)


def main():
    kst = timezone(timedelta(hours=9))
    payload = {
        "updated_at": datetime.now(kst).strftime("%Y-%m-%d %H:%M KST"),
        "kr": scan_market(KR_UNIVERSE, "KR"),
        "us": scan_market(US_UNIVERSE, "US"),
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
