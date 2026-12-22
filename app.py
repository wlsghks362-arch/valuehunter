import json
import re
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="밸류헌터 - 실시간 저평가 추적기", layout="wide")

WATCHLIST_PATH = Path(__file__).parent / "watchlist.json"
DEFAULT_WATCHLIST = {
    "KR": {
        "005930.KS": "삼성전자",
        "000660.KS": "SK하이닉스",
        "005380.KS": "현대차",
        "000270.KS": "기아",
        "105560.KS": "KB금융",
        "055550.KS": "신한지주",
    },
    "US": {
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "NVDA": "NVIDIA",
        "GOOGL": "Alphabet",
        "KO": "Coca-Cola",
        "O": "Realty Income",
    },
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def load_watchlist() -> dict:
    if WATCHLIST_PATH.exists():
        try:
            data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
            kr = data.get("KR") or DEFAULT_WATCHLIST["KR"]
            us = data.get("US") or DEFAULT_WATCHLIST["US"]
            return {"KR": dict(kr), "US": dict(us)}
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_WATCHLIST))


def save_watchlist(data: dict) -> None:
    try:
        WATCHLIST_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


if "watchlist" not in st.session_state:
    st.session_state.watchlist = load_watchlist()


def _to_float(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if np.isfinite(val) else None
    s = str(val).replace(",", "").replace("%", "").replace("원", "").replace("배", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def _fetch_naver_kr(symbol: str) -> dict:
    """국내 종목: 네이버 금융에서 실시간 현재가, PER, PBR, 배당수익률, 목표가 파싱"""
    code = symbol.split(".")[0].zfill(6)
    url = f"https://finance.naver.com/item/main.naver?code={code}"
    out = {}
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("euc-kr", errors="ignore")

        # 현재가
        m_price = re.search(r'class="no_today".*?<span class="blind">([\d,]+)</span>', html, re.S)
        if m_price:
            out["price"] = _to_float(m_price.group(1))

        # PER, PBR, 배당수익률, 목표주가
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
    """미국 종목: Stooq 일간 종가 CSV (Yahoo 차단 시 우회용)"""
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


def _fetch_yf_info(symbol: str) -> dict:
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


@st.cache_data(ttl=180, show_spinner=False)
def fetch_stock_data(tickers: dict, market: str):
    rows = []
    sources_used = set()

    for symbol, name in tickers.items():
        price = 0.0
        target = 0.0
        per = pbr = peg = roe = None
        div_yield = 0.0
        source = "-"

        if market == "KR":
            nv = _fetch_naver_kr(symbol)
            if nv.get("price"):
                price = nv["price"]
                source = "Naver"
            target = nv.get("target") or 0.0
            per = nv.get("per")
            pbr = nv.get("pbr")
            div_yield = nv.get("div_yield") or 0.0

            # 누락된 값은 yfinance로 보강
            if price == 0 or target == 0 or per is None or pbr is None:
                yfd = _fetch_yf_info(symbol)
                if price == 0 and yfd.get("price"):
                    price = yfd["price"]
                    source = "Yahoo"
                if target == 0 and yfd.get("target"):
                    target = yfd["target"]
                if per is None:
                    per = yfd.get("per")
                if pbr is None:
                    pbr = yfd.get("pbr")
                if roe is None:
                    roe = yfd.get("roe")
                if div_yield == 0 and yfd.get("div_yield"):
                    div_yield = yfd["div_yield"]
        else:
            yfd = _fetch_yf_info(symbol)
            if yfd.get("price"):
                price = yfd["price"]
                source = "Yahoo"
            target = yfd.get("target") or 0.0
            per = yfd.get("per")
            pbr = yfd.get("pbr")
            peg = yfd.get("peg")
            roe = yfd.get("roe")
            div_yield = yfd.get("div_yield") or 0.0

            if price == 0:
                sp = _fetch_stooq_price_val if False else _fetch_stooq_us(symbol)
                if sp > 0:
                    price = sp
                    source = "Stooq"

        if source != "-":
            sources_used.add(source)

        upside = ((target - price) / price * 100.0) if (price > 0 and target > 0) else 0.0

        # 저평가 종합 점수 (0~100점)
        score = 50
        if market == "KR":
            if pbr is not None and 0 < pbr < 1.0: score += 15
            elif pbr is not None and 0 < pbr < 1.5: score += 8
            if per is not None and 0 < per < 10: score += 15
            elif per is not None and 0 < per < 15: score += 8
        else:
            if peg is not None and 0 < peg < 1.0: score += 15
            elif peg is not None and 0 < peg < 1.5: score += 8
            if per is not None and 0 < per < 20: score += 10

        if roe is not None:
            if roe >= 15: score += 10
            elif roe >= 10: score += 5
        if div_yield >= 3.0: score += 10
        elif div_yield >= 1.5: score += 5
        if upside >= 20: score += 10
        elif upside >= 10: score += 5

        rows.append({
            "티커": symbol,
            "종목명": name,
            "현재가": round(price, 2) if market == "US" else int(round(price)),
            "목표가": round(target, 2) if market == "US" else int(round(target)),
            "상승여력(%)": round(upside, 1),
            "종합점수": int(min(100, max(0, score))),
            "PER": round(per, 2) if per is not None else np.nan,
            "PBR": round(pbr, 2) if pbr is not None else np.nan,
            "배당수익률(%)": round(div_yield, 2),
            "출처": source,
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by=["종합점수", "상승여력(%)"], ascending=False)
    return df, sorted(sources_used)


def render_watchlist_editor(market: str):
    with st.expander("⚙️ 실시간 종목리스트 추가 / 삭제"):
        c1, c2, c3 = st.columns([2, 2, 1])
        ph_t = "035720.KS" if market == "KR" else "META"
        ph_n = "카카오" if market == "KR" else "Meta"
        new_t = c1.text_input("티커", placeholder=ph_t, key=f"add_t_{market}").strip().upper()
        new_n = c2.text_input("종목명", placeholder=ph_n, key=f"add_n_{market}").strip()
        if c3.button("추가", key=f"btn_add_{market}", use_container_width=True):
            if new_t:
                st.session_state.watchlist[market][new_t] = new_n or new_t
                save_watchlist(st.session_state.watchlist)
                st.cache_data.clear()
                st.rerun()

        current = st.session_state.watchlist[market]
        rm_list = st.multiselect(
            "삭제할 종목 선택",
            options=list(current.keys()),
            format_func=lambda k: f"{current[k]} ({k})",
            key=f"rm_{market}",
        )
        if st.button("선택 삭제", key=f"btn_rm_{market}") and rm_list:
            for k in rm_list:
                current.pop(k, None)
            save_watchlist(st.session_state.watchlist)
            st.cache_data.clear()
            st.rerun()


def render_market(market: str, currency: str):
    render_watchlist_editor(market)
    tickers = st.session_state.watchlist[market]
    if not tickers:
        st.warning("추적 중인 종목이 없습니다. 위에서 티커를 추가해 주세요.")
        return

    with st.spinner("실시간 시세 및 저평가 지표를 조회 중..."):
        df, sources = fetch_stock_data(tickers, market)

    if sources:
        st.caption(f"시세 출처: {', '.join(sources)} (3분 주기 자동 갱신)")

    k1, k2, k3 = st.columns(3)
    k1.metric("추적 종목 수", f"{len(df)}개")
    k2.metric("평균 상승여력", f"{df['상승여력(%)'].mean():.1f}%")
    k3.metric("평균 배당수익률", f"{df['배당수익률(%)'].mean():.2f}%")

    preset = st.radio(
        "조건별 빠른 필터",
        ["전체 보기", "강력 저평가 (80점+)", "고배당 안전형 (3%+)", "상승여력 높음 (15%+)"],
        horizontal=True,
        key=f"preset_{market}",
    )
    filtered = df.copy()
    if preset == "강력 저평가 (80점+)":
        filtered = filtered[filtered["종합점수"] >= 80]
    elif preset == "고배당 안전형 (3%+)":
        filtered = filtered[filtered["배당수익률(%)"] >= 3.0]
    elif preset == "상승여력 높음 (15%+)":
        filtered = filtered[filtered["상승여력(%)"] >= 15.0]

    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("💰 용돈벌이 시뮬레이터")
    if not filtered.empty:
        c1, c2 = st.columns([1, 2])
        with c1:
            sel = st.selectbox("종목 선택", filtered["종목명"].tolist(), key=f"sel_{market}")
            default_amt = 1000000 if market == "KR" else 1000
            step_amt = 100000 if market == "KR" else 100
            invest = st.number_input(
                f"투자 금액 ({currency})",
                min_value=1,
                value=default_amt,
                step=step_amt,
                key=f"inv_{market}",
            )
        row = filtered[filtered["종목명"] == sel].iloc[0]
        price = float(row["현재가"])
        target = float(row["목표가"])
        div_y = float(row["배당수익률(%)"])

        if price > 0:
            qty = invest / price
            gain = (target - price) * qty if target > 0 else 0.0
            annual_div = invest * (div_y / 100.0)
            total = gain + annual_div

            with c2:
                m1, m2, m3 = st.columns(3)
                m1.metric("예상 매수 수량", f"{qty:.2f}주")
                if market == "KR":
                    m2.metric("목표가 도달 시 시세차익", f"{gain:,.0f}원")
                    m3.metric("연 예상 배당금", f"{annual_div:,.0f}원")
                    st.info(f"**총 예상 수익 (시세차익 + 1년 배당):** {total:,.0f}원")
                else:
                    m2.metric("목표가 도달 시 시세차익", f"${gain:,.2f}")
                    m3.metric("연 예상 배당금", f"${annual_div:,.2f}")
                    st.info(f"**총 예상 수익 (시세차익 + 1년 배당):** ${total:,.2f}")
        else:
            with c2:
                st.warning("현재가가 0원으로 조회되어 시뮬레이션을 계산할 수 없습니다. 잠시 후 새로고침해 주세요.")


st.title("🎯 밸류헌터 (실시간 저평가 추적기)")
st.caption("저평가 우량주 점수화 및 용돈벌이 예상 수익 시뮬레이터")

if st.button("🔄 지금 새로고침"):
    st.cache_data.clear()
    st.rerun()

tab_kr, tab_us = st.tabs(["🇰🇷 국내 주식 (KR)", "🇺🇸 미국 주식 (US)"])
with tab_kr:
    render_market("KR", "원")
with tab_us:
    render_market("US", "$")
