import argparse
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


def _get_kr_auto_universe(top_n: int = 600) -> dict:
    """KRX 전체(KOSPI + KOSDAQ)에서 시총 상위 N개 자동 추출"""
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
        print(f"[KR 자동 로드 실패]: {e}")
        return dict(FALLBACK_KR_UNIVERSE)


def _get_us_auto_universe(sp_top: int = 500, nq_top: int = 150) -> dict:
    """미국 S&P500 + NASDAQ 리스트 병합 자동 로드"""
    universe = {}
    for listing, limit in (("S&P500", sp_top), ("NASDAQ", nq_top)):
        try:
            df = fdr.StockListing(listing)
            if df is None or df.empty:
                continue
            sym_col = "Symbol" if "Symbol" in df.columns else "Code"
            name_col = "Name" if "Name" in df.columns else sym_col
            sector_col = "Sector" if "Sector" in df.columns else ("Industry" if "Industry" in df.columns else None)

            for _, row in df.head(limit).iterrows():
                sym = str(row[sym_col]).strip().replace(".", "-")
                if not sym or sym in universe:
                    continue
                name = str(row[name_col]).strip()
                sector = (
                    str(row[sector_col]).strip()
                    if sector_col and pd.notna(row[sector_col]) and str(row[sector_col]).strip()
                    else listing
                )
                universe[sym] = (name, sector)
        except Exception as e:
            print(f"[US {listing} 로드 실패]: {e}")
    return universe or dict(FALLBACK_US_UNIVERSE)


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
            ("target", r"투자의견.*?<em>([\d,]+)</em>"),
        ]:
            m = re.search(pat, html, re.S)
            if m:
                val = _to_float(m.group(1))
                if val is not None and val > 0:
                    out[key] = val

        m_roe = re.search(r"ROE\([^)]*\)\s*</th>(?:\s*<td[^>]*>.*?</td>){1,4}", html, re.S)
        if m_roe:
            nums = [_to_float(x) for x in re.findall(r"<td[^>]*>\s*([-\d.,]+)\s*</td>", m_roe.group(0))]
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


def _fetch_yf(symbol: str, fetch_div_freq: bool = True) -> dict:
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
            ("dps", ("dividendRate", "trailingAnnualDividendRate")),
            ("high_52w", ("fiftyTwoWeekHigh",)),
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
        dte = _to_float(info.get("debtToEquity"))
        if dte is not None:
            out["debt_to_equity"] = dte
        fcf = _to_float(info.get("freeCashflow"))
        if fcf is not None:
            out["fcf"] = fcf

        if fetch_div_freq and (out.get("div_yield") or 0) > 0:
            divs = t.dividends
            if divs is not None and not divs.empty:
                cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=380)
                recent = divs[divs.index >= cutoff]
                if not recent.empty:
                    out["div_freq"] = int(min(12, len(recent)))
                    if not out.get("dps"):
                        out["dps"] = float(recent.sum())

        if not out.get("price"):
            hist = t.history(period="5d")
            if hist is not None and not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    out["price"] = float(closes.iloc[-1])
    except Exception:
        pass
    return out


def _estimate_v3(
    market, sector, price, target, per, pbr, peg, roe, div_yield,
    debt_to_equity=None, fcf=None, high_52w=None
):
    anchors = []
    used_sources = []
    is_fin_util = any(
        k in str(sector)
        for k in ("금융", "은행", "보험", "증권", "유틸리티", "통신", "리츠", "ETF", "Finance", "Utility", "REIT")
    )

    if target and target > 0:
        anchors.append(target)
        used_sources.append("Target")
    if pbr and pbr > 0 and roe and roe > 0:
        req_roe = 8.0 if is_fin_util else 11.0
        cap_pbr = 1.6 if is_fin_util else 3.0
        fair_pbr = min(max(roe / req_roe, 0.5), cap_pbr)
        anchors.append(price * (fair_pbr / pbr))
        used_sources.append("PBR/ROE")
    if per and 0 < per < 35:
        base_pe = 9.0 if is_fin_util else 15.0
        anchors.append(price * (base_pe / per))
        used_sources.append("PER")

    fair_price = (sum(anchors) / len(anchors)) if anchors else (target or price)
    mos_price = fair_price * 0.80
    upside = ((fair_price - price) / price * 100.0) if (price > 0 and fair_price > 0) else 0.0
    drawdown_52w = ((price - high_52w) / high_52w * 100.0) if (high_52w and high_52w > 0) else None

    score = 50
    trap_flags = []

    if market == "KR":
        pbr_cut = 1.2 if is_fin_util else 1.0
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

    if not is_fin_util:
        if debt_to_equity is not None and debt_to_equity > 200:
            score -= 10
            trap_flags.append("고부채")
        if fcf is not None and fcf < 0:
            score -= 10
            trap_flags.append("현금유출")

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

    return {
        "fair_price": round(float(fair_price), 2),
        "mos_price": round(float(mos_price), 2),
        "upside": round(float(upside), 1),
        "drawdown_52w": round(float(drawdown_52w), 1) if drawdown_52w is not None else None,
        "anchor_mix": "+".join(used_sources) if used_sources else "현재가",
        "score": final_score,
        "verdict": verdict,
        "flags": ", ".join(trap_flags) if trap_flags else "-",
    }


def scan_market(universe: dict, market: str, sleep_sec: float = 0.05):
    results = []
    for sym, (name, sector) in universe.items():
        price = target = 0.0
        per = pbr = peg = roe = dps = dte = fcf = high_52w = None
        div_yield = 0.0
        div_freq = 0

        if market == "KR":
            nv = _fetch_naver_kr(sym)
            price = nv.get("price") or 0.0
            target = nv.get("target") or 0.0
            per, pbr, roe = nv.get("per"), nv.get("pbr"), nv.get("roe")
            div_yield = nv.get("div_yield") or 0.0

            yfd = _fetch_yf(sym, fetch_div_freq=True)
            price = price or (yfd.get("price") or 0.0)
            target = target or (yfd.get("target") or 0.0)
            per = per if per is not None else yfd.get("per")
            pbr = pbr if pbr is not None else yfd.get("pbr")
            roe = roe if roe is not None else yfd.get("roe")
            div_yield = div_yield or (yfd.get("div_yield") or 0.0)
            dps = yfd.get("dps")
            div_freq = yfd.get("div_freq") or (1 if div_yield > 0 else 0)
            dte = yfd.get("debt_to_equity")
            fcf = yfd.get("fcf")
            high_52w = yfd.get("high_52w")
        else:
            yfd = _fetch_yf(sym, fetch_div_freq=True)
            price = yfd.get("price") or 0.0
            target = yfd.get("target") or 0.0
            per, pbr, peg, roe = yfd.get("per"), yfd.get("pbr"), yfd.get("peg"), yfd.get("roe")
            div_yield = yfd.get("div_yield") or 0.0
            dps = yfd.get("dps")
            div_freq = yfd.get("div_freq") or (4 if div_yield > 0 else 0)
            dte = yfd.get("debt_to_equity")
            fcf = yfd.get("fcf")
            high_52w = yfd.get("high_52w")
            if price == 0:
                price = _fetch_stooq_us(sym)

        if price <= 0:
            continue

        if (dps is None or dps == 0) and div_yield > 0:
            dps = price * (div_yield / 100.0)

        m = _estimate_v3(
            market, sector, price, target, per, pbr, peg, roe, div_yield, dte, fcf, high_52w
        )
        results.append({
            "ticker": sym,
            "name": name,
            "sector": sector,
            "price": round(price, 2) if market == "US" else int(round(price)),
            "fair_price": round(m["fair_price"], 2) if market == "US" else int(round(m["fair_price"])),
            "mos_price": round(m["mos_price"], 2) if market == "US" else int(round(m["mos_price"])),
            "upside": m["upside"],
            "drawdown_52w": m["drawdown_52w"],
            "anchor_mix": m["anchor_mix"],
            "score": m["score"],
            "verdict": m["verdict"],
            "flags": m["flags"],
            "per": round(per, 2) if per is not None else None,
            "pbr": round(pbr, 2) if pbr is not None else None,
            "roe": round(roe, 1) if roe is not None else None,
            "div_yield": round(div_yield, 2),
            "dps": round(dps, 2) if (dps is not None and market == "US") else (int(round(dps)) if dps is not None else 0),
            "div_freq": int(div_freq),
        })
        time.sleep(sleep_sec)

    if results:
        df_tmp = pd.DataFrame(results)
        df_tmp["sector_pct"] = (df_tmp.groupby("sector")["score"].rank(pct=True) * 100).round(1)
        results = df_tmp.sort_values(["score", "upside"], ascending=False).to_dict(orient="records")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=["all", "kr", "us"], default="all")
    parser.add_argument("--kr-top", type=int, default=600)
    parser.add_argument("--sp-top", type=int, default=500)
    parser.add_argument("--nq-top", type=int, default=150)
    args = parser.parse_args()

    kst = timezone(timedelta(hours=9))

    if OUT_PATH.exists():
        try:
            payload = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            payload = {"updated_at": "", "kr": [], "us": []}
    else:
        payload = {"updated_at": "", "kr": [], "us": []}

    payload["updated_at"] = datetime.now(kst).strftime("%Y-%m-%d %H:%M KST")

    if args.market in ("all", "kr"):
        kr_univ = _get_kr_auto_universe(top_n=args.kr_top)
        payload["kr"] = scan_market(kr_univ, "KR", sleep_sec=0.05)

    if args.market in ("all", "us"):
        us_univ = _get_us_auto_universe(sp_top=args.sp_top, nq_top=args.nq_top)
        payload["us"] = scan_market(us_univ, "US", sleep_sec=0.10)

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
