import json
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

def load_watchlist() -> dict:
    if WATCHLIST_PATH.exists():
        try:
            data = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
            return {
                "KR": data.get("KR", DEFAULT_WATCHLIST["KR"]),
                "US": data.get("US", DEFAULT_WATCHLIST["US"]),
            }
        except Exception:
            pass
    save_watchlist(DEFAULT_WATCHLIST)
    return json.loads(json.dumps(DEFAULT_WATCHLIST))

def save_watchlist(data: dict) -> None:
    WATCHLIST_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

if "watchlist" not in st.session_state:
    st.session_state.watchlist = load_watchlist()

@st.cache_data(ttl=300)
def fetch_stock_data(tickers: dict, market: str) -> pd.DataFrame:
    rows = []
    for symbol, name in tickers.items():
        try:
            info = yf.Ticker(symbol).info or {}
            price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
            target_price = info.get("targetMeanPrice") or 0
            pe = info.get("forwardPE") or info.get("trailingPE")
            pb = info.get("priceToBook")
            peg = info.get("pegRatio")
            roe = (info.get("returnOnEquity") or 0) * 100
            div_yield = (info.get("dividendYield") or 0) * 100

            upside = ((target_price - price) / price * 100) if (price and target_price) else 0.0

            score = 50
            if market == "KR":
                if pb is not None and 0 < pb < 1.0: score += 15
                elif pb is not None and 0 < pb < 1.5: score += 8
                if pe is not None and 0 < pe < 10: score += 15
                elif pe is not None and 0 < pe < 15: score += 8
            else:
                if peg is not None and 0 < peg < 1.0: score += 15
                elif peg is not None and 0 < peg < 1.5: score += 8
                if pe is not None and 0 < pe < 20: score += 10

            if roe >= 15: score += 10
            elif roe >= 10: score += 5
            if div_yield >= 3.0: score += 10
            elif div_yield >= 1.5: score += 5
            if upside >= 20: score += 10
            elif upside >= 10: score += 5

            rows.append({
                "티커": symbol,
                "종목명": name,
                "현재가": round(float(price), 2) if market == "US" else int(round(float(price))),
                "목표가": round(float(target_price), 2) if market == "US" else int(round(float(target_price))),
                "상승여력(%)": round(float(upside), 1),
                "종합점수": int(min(100, max(0, score))),
                "PER": round(float(pe), 2) if pe is not None else np.nan,
                "PBR": round(float(pb), 2) if pb is not None else np.nan,
                "배당수익률(%)": round(float(div_yield), 2),
            })
        except Exception:
            continue
    df = pd.DataFrame(rows)
    return df.sort_values("종합점수", ascending=False) if not df.empty else df

def render_watchlist_editor(market: str):
    st.markdown("#### 실시간 종목리스트 조정")
    c1, c2, c3 = st.columns([2, 2, 1])
    placeholder_ticker = "035720.KS" if market == "KR" else "META"
    placeholder_name = "카카오" if market == "KR" else "Meta"
    new_ticker = c1.text_input("티커 추가", placeholder=placeholder_ticker, key=f"add_t_{market}").strip().upper()
    new_name = c2.text_input("종목명", placeholder=placeholder_name, key=f"add_n_{market}").strip()
    if c3.button("추가", key=f"btn_add_{market}", use_container_width=True):
        if new_ticker:
            st.session_state.watchlist[market][new_ticker] = new_name or new_ticker
            save_watchlist(st.session_state.watchlist)
            st.cache_data.clear()
            st.rerun()

    current = st.session_state.watchlist[market]
    remove_list = st.multiselect(
        "제외할 종목 선택",
        options=list(current.keys()),
        format_func=lambda k: f"{current[k]} ({k})",
        key=f"rm_{market}",
    )
    if st.button("선택 종목 삭제", key=f"btn_rm_{market}") and remove_list:
        for k in remove_list:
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

    with st.spinner("실시간 주가 및 지표를 불러오는 중..."):
        df = fetch_stock_data(tickers, market)

    if df.empty:
        st.error("시세 조회에 실패했습니다. 티커 형식(.KS / .KQ)이나 네트워크를 확인해 주세요.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("추적 종목 수", f"{len(df)}개")
    k2.metric("평균 상승여력", f"{df['상승여력(%)'].mean():.1f}%")
    k3.metric("평균 배당수익률", f"{df['배당수익률(%)'].mean():.2f}%")

    st.dataframe(df, use_container_width=True, hide_index=True)

st.title("🎯 밸류헌터 (실시간 저평가 추적기)")
if st.button("🔄 지금 새로고침"):
    st.cache_data.clear()
    st.rerun()

tab_kr, tab_us = st.tabs(["🇰🇷 국내 주식 (KR)", "🇺🇸 미국 주식 (US)"])
with tab_kr:
    render_market("KR", "원")
with tab_us:
    render_market("US", "$")
