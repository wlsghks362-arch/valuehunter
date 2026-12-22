import json
import re
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
import yfinance as yf

OUT_PATH = Path("data/screener_latest.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

FALLBACK_KR_UNIVERSE = {
    "005930.KS": ("삼성전자", "반도체"),
    "000660.KS": ("SK하이닉스", "반도체"),
    "005380.KS": ("현대차", "자동차"),
    "000270.KS": ("기아", "자동차"),
    "105560.KS": ("KB금융", "금융"),
    "055550.KS": ("신한지주", "금융"),
}

FALLBACK_US_UNIVERSE = {
    "AAPL": ("Apple", "IT"),
    "MSFT": ("Microsoft", "IT"),
    "NVDA": ("NVIDIA", "반도체"),
    "GOOGL": ("Alphabet", "IT"),
    "KO": ("Coca-Cola", "필수소비재"),
    "O": ("Realty Income", "리츠"),
}


def _to_float(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if np.isfinite(val) else None
    s = (
        str(val)
        .replace(",", "")
        .replace("%", "")
        .replace("원", "")
        .replace("배", "")
        .strip()
    )
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def get_kr_auto_universe(top_n: int = 120) -> dict:
    """KRX 전체 상장사 중 KOSPI/KOSDAQ 시가총액 상위 N개를 자동 추출"""
    try:
        df = fdr.StockListing("KRX")
        if df is None or df.empty:
            return dict(FALLBACK_KR_UNIVERSE)

        market_col = "Market" if "Market" in df.columns else None
        code_col = "Code" if "Code" in df.columns else ("Symbol" if "Symbol" in df.columns else None)
        name_col = "Name" if "Name" in df.columns else None
        marcap_col = "Marcap" if "Marcap" in df.columns else None
        sector_col = "Sector" if "Sector" in df.columns else ("Dept" if "Dept" in df.columns else None)

        if not code_col or not name_col:
            return dict(FALLBACK_KR_UNIVERSE)

        sub = df.copy()
        if market_col:
            sub = sub[sub[market_col].isin(["KOSPI", "KOSDAQ"])]

        # 스팩/우선주/리츠/ETN 등 단순 노이즈 일부 제외
        exclude_pat = r"(스팩|SPAC|ETN|ETF|선물|인버스|레버리지|\d[A-Z0-9]$)"
        sub = sub[~sub[name_col].astype(str).str.contains(exclude_pat, regex=True, na=False)]

        if marcap_col:
            sub[marcap_col] = pd.to_numeric(sub[marcap_col], errors="coerce").fillna(0)
            sub = sub.sort_values(marcap_col, ascending=False)

        sub = sub.head(top_n)
        universe = {}
        for _, row in sub.iterrows():
            code = str(row[code_col]).zfill(6)
            mkt = str(row[market_col]) if market_col else "KOSPI"
            suffix = ".KS" if mkt == "KOSPI" else ".KQ"
            name = str(row[name_col]).strip()
            sector = (
                str(row[sector_col]).strip()
                if sector_col and pd.notna(row[sector_col]) and str(row[sector_col]).strip()
                else mkt
            )
            universe[f"{code}{suffix}"] = (name, sector)

        return universe or dict(FALLBACK_KR_UNIVERSE)
    except Exception as e:
        print(f"[KR 자동 로드 실패 - 폴백 사용]: {e}")
        return dict(FALLBACK_KR_UNIVERSE)


def get_us_auto_universe(top_n: int = 80) -> dict:
    """미국 S&P500 상장사 리스트를 자동 로드"""
    try:
        df = fdr.StockListing("S&P500")
        if df is None or df.empty:
            return dict(FALLBACK_US_UNIVERSE)

        sym_col = "Symbol" if "Symbol" in df.columns else "Code"
        name_col = "Name" if "Name" in df.columns else sym_col
        sector_col = "Sector" if "Sector" in df.columns else None

        sub = df.head(top_n)
        universe = {}
        for _, row in sub.iterrows():
            sym = str(row[sym_col]).strip().replace(".", "-")
            if not sym:
                continue
            name = str(row[name_col]).strip()
            sector = (
                str(row[sector_col]).strip()
                if sector_col and pd.notna(row[sector_col]) and str(row[sector_col]).strip()
                else "US"
            )
            universe[sym] = (name, sector)

        return universe or dict(FALLBACK_US_UNIVERSE)
    except Exception as e:
        print(f"[US 자동 로드 실패 - 폴백 사용]: {e}")
        return dict(FALLBACK_US_UNIVERSE)


def _fetch_naver_kr(symbol: str) -> dict:
    code = symbol.split(".")[0].zfill(6)
    url = f"https://finance.naver.com/item/main.naver?code={code}"
    out = {}
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("euc-kr", errors="ignore")

        m_price = re.search(
            r'class="no_today".*?<span class="blind">([\d,]+)</span>', html, re.S
        )
        if m_price:
            out["price"] = _to_float(m_price.group(1))

        for key, pat in [
            ("per", r'id="_per"[^>]*>([\d,.-]+)</em>'),
            ("pbr", r'id="_pbr"[^>]*>([\d,.-]+)</em>'),
            ("div_yield", r'id="_dvr"[^>]*>([\d,.-]+)</em>'),
            ("target", r"투자의견.*?<em>([\d,]+)</em>"),
        ]:
            m = re.search(pat, html, re.S)
            if m:
                val = _to_float(m.group(1))
                if val is not None and val > 0:
                    out[key] = val

        m_roe = re.search(
            r"ROE\([^)]*\)\s*</th>(?:\s*<td[^>]*>.*?</td>){1,4}", html, re.S
        )
        if m_roe:
            nums = [
                _to_float(x)
                for x in re.findall(r"<td[^>]*>\s*([-\d.,]+)\s*</td>", m_roe.group(0))
            ]
            nums = [x for x in nums if x is not None]
            if nums:
                out["roe"] = nums[-1]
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


def _estimate_score_and_fair(market, sector, price, target, per, pbr, peg, roe, div_yield):
    anchors = []
    if target and target > 0:
        anchors.append(target)
    if pbr and pbr > 0 and roe and roe > 0:
        req_roe = 8.0 if any(k in sector for k in ("금융", "유틸리티", "통신", "리츠", "ETF")) else 11.0
        cap_pbr = 1.6 if any(k in sector for k in ("금융", "유틸리티", "통신", "리츠")) else 3.0
        fair_pbr = min(max(roe / req_roe, 0.5), cap_pbr)
        anchors.append(price * (fair_pbr / pbr))
    if per and 0 < per < 35:
        base_pe = 9.0 if any(k in sector for k in ("금융", "유틸리티", "통신")) else 15.0
        anchors.append(price * (base_pe / per))

    fair_price = (sum(anchors) / len(anchors)) if anchors else (target or price)
    upside = ((fair_price - price) / price * 100.0) if (price > 0 and fair_price > 0) else 0.0

    score = 50
    trap_flags = []

    if market == "KR":
        pbr_cut = 1.2 if any(k in sector for k in ("금융", "유틸리티", "통신")) else 1.0
        if pbr is not None and 0 < pbr < pbr_cut:
            score += 14
        elif pbr is not None and 0 < pbr < pbr_cut * 1.5:
            score += 7
        if per is not None and 0 < per < 10:
            score += 14
        elif per is not None and 0 < per < 16:
            score += 7
    else:
        if peg is not None and 0 < peg < 1.0:
            score += 14
        elif peg is not None and 0 < peg < 1.6:
            score += 7
        if per is not None and 0 < per < 20:
            score += 10

    if roe is not None:
        if roe >= 15:
            score += 10
        elif roe >= 8:
            score += 5
        elif roe < 0:
            score -= 15
            trap_flags.append("적자ROE")
    else:
        score -= 4

    if div_yield >= 3.5:
        score += 10
    elif div_yield >= 1.5:
        score += 5

    if 15 <= upside <= 80:
        score += 12
    elif 5 <= upside < 15:
        score += 6
    elif upside > 120:
        score -= 12
        trap_flags.append("과대괴리")
    elif upside < -25:
        score -= 10
        trap_flags.append("하방압력")

    if per is None or pbr is None:
        score -= 5
        trap_flags.append("지표결측")

    final_score = int(min(100, max(0, score)))
    if final_score >= 80 and not trap_flags:
        verdict = "강력 저평가"
    elif final_score >= 65:
        verdict = "저평가 우량"
    elif trap_flags:
        verdict = "주의(함정 의심)"
    else:
        verdict = "관망"

    return (
        round(float(fair_price), 2),
        round(float(upside), 1),
        final_score,
        verdict,
        ", ".join(trap_flags) if trap_flags else "-",
    )


def scan_market(universe: dict, market: str, sleep_sec: float = 0.08):
    results = []
    for sym, (name, sector) in universe.items():
        price = target = 0.0
        per = pbr = peg = roe = None
        div_yield = 0.0

        if market == "KR":
            nv = _fetch_naver_kr(sym)
            price = nv.get("price") or 0.0
            target = nv.get("target") or 0.0
            per, pbr, roe = nv.get("per"), nv.get("pbr"), nv.get("roe")
            div_yield = nv.get("div_yield") or 0.0
            if price == 0 or per is None or pbr is None or roe is None:
                yfd = _fetch_yf(sym)
                price = price or (yfd.get("price") or 0.0)
                target = target or (yfd.get("target") or 0.0)
                per = per if per is not None else yfd.get("per")
                pbr = pbr if pbr is not None else yfd.get("pbr")
                roe = roe if roe is not None else yfd.get("roe")
                div_yield = div_yield or (yfd.get("div_yield") or 0.0)
        else:
            yfd = _fetch_yf(sym)
            price = yfd.get("price") or 0.0
            target = yfd.get("target") or 0.0
            per, pbr, peg, roe = (
                yfd.get("per"),
                yfd.get("pbr"),
                yfd.get("peg"),
                yfd.get("roe"),
            )
            div_yield = yfd.get("div_yield") or 0.0
            if price == 0:
                price = _fetch_stooq_us(sym)

        if price <= 0:
            continue

        fair_price, upside, score, verdict, flags = _estimate_score_and_fair(
            market, sector, price, target, per, pbr, peg, roe, div_yield
        )
        results.append({
            "ticker": sym,
            "name": name,
            "sector": sector,
            "price": round(price, 2) if market == "US" else int(round(price)),
            "fair_price": round(fair_price, 2) if market == "US" else int(round(fair_price)),
            "upside": upside,
            "score": score,
            "verdict": verdict,
            "flags": flags,
            "per": round(per, 2) if per is not None else None,
            "pbr": round(pbr, 2) if pbr is not None else None,
            "roe": round(roe, 1) if roe is not None else None,
            "div_yield": round(div_yield, 2),
        })
        time.sleep(sleep_sec)

    return sorted(results, key=lambda x: (x["score"], x["upside"]), reverse=True)


def main():
    kst = timezone(timedelta(hours=9))
    kr_univ = get_kr_auto_universe(top_n=120)
    us_univ = get_us_auto_universe(top_n=80)

    payload = {
        "updated_at": datetime.now(kst).strftime("%Y-%m-%d %H:%M KST"),
        "kr": scan_market(kr_univ, "KR", sleep_sec=0.05),
        "us": scan_market(us_univ, "US", sleep_sec=0.12),
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
