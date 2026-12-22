import json
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="밸류헌터 v3 - 퀀트 스크리너", layout="wide")
DATA_PATH = Path(__file__).parent / "data" / "screener_latest.json"


@st.cache_data(ttl=120)
def load_data():
    if DATA_PATH.exists():
        try:
            return json.loads(DATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"updated_at": "아직 스캔 전 (GitHub Actions 실행 필요)", "kr": [], "us": []}


def _freq_label(n):
    try:
        n = int(n)
    except Exception:
        return "-"
    if n <= 0:
        return "무배당"
    if n == 1:
        return "연 1회"
    if n == 2:
        return "연 2회(반기)"
    if n == 4:
        return "연 4회(분기)"
    if n >= 12:
        return "월배당(12회)"
    return f"연 {n}회"


def analyze_single_ticker(raw_ticker: str):
    sym = raw_ticker.strip().upper()
    if sym.isdigit() and len(sym) == 6:
        sym = f"{sym}.KS"
    market = "KR" if sym.endswith((".KS", ".KQ")) else "US"
    try:
        t = yf.Ticker(sym)
        info = t.info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose") or 0
        if not price:
            hist = t.history(period="5d")
            if hist is not None and not hist.empty:
                price = float(hist["Close"].dropna().iloc[-1])
        if not price:
            return None, f"`{sym}` 시세를 찾을 수 없습니다. (한국 6자리 코드는 `005930` 또는 `005930.KS`, 미국은 `AAPL` 형식)"

        target = info.get("targetMeanPrice") or 0
        per = info.get("forwardPE") or info.get("trailingPE")
        pbr = info.get("priceToBook")
        roe = (info.get("returnOnEquity") * 100.0) if info.get("returnOnEquity") is not None else None
        div_y = (info.get("dividendYield") * 100.0) if info.get("dividendYield") is not None else 0.0
        dps = info.get("dividendRate") or (price * div_y / 100.0 if div_y else 0)
        dte = info.get("debtToEquity")
        fcf = info.get("freeCashflow")
        high_52w = info.get("fiftyTwoWeekHigh")

        div_freq = 0
        if div_y > 0:
            divs = t.dividends
            if divs is not None and not divs.empty:
                cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=380)
                recent = divs[divs.index >= cutoff]
                div_freq = int(min(12, len(recent))) if not recent.empty else (4 if market == "US" else 1)

        anchors, srcs = [], []
        if target and target > 0:
            anchors.append(target)
            srcs.append("Target")
        if pbr and pbr > 0 and roe and roe > 0:
            anchors.append(price * (min(max(roe / 11.0, 0.5), 3.0) / pbr))
            srcs.append("PBR/ROE")
        if per and 0 < per < 35:
            anchors.append(price * (15.0 / per))
            srcs.append("PER")

        fair = (sum(anchors) / len(anchors)) if anchors else price
        mos = fair * 0.8
        upside = (fair - price) / price * 100.0
        dd52 = ((price - high_52w) / high_52w * 100.0) if high_52w else None

        score, flags = 50, []
        if per and 0 < per < 15:
            score += 12
        if pbr and 0 < pbr < 1.5:
            score += 10
        if roe is not None:
            score += 10 if roe >= 15 else (5 if roe >= 8 else -15)
            if roe < 0:
                flags.append("적자ROE")
        if div_y >= 3.0:
            score += 8
        if 10 <= upside <= 80:
            score += 10
        if dte is not None and dte > 200:
            score -= 10
            flags.append("고부채")
        if fcf is not None and fcf < 0:
            score -= 10
            flags.append("현금유출")
        score = int(min(100, max(0, score)))

        return {
            "symbol": sym,
            "name": info.get("shortName") or sym,
            "market": market,
            "price": price,
            "fair": fair,
            "mos": mos,
            "upside": upside,
            "dd52": dd52,
            "score": score,
            "anchor_mix": "+".join(srcs) if srcs else "현재가",
            "per": per,
            "pbr": pbr,
            "roe": roe,
            "div_y": div_y,
            "dps": dps,
            "div_freq": _freq_label(div_freq),
            "flags": ", ".join(flags) if flags else "-",
        }, None
    except Exception as e:
        return None, f"조회 중 오류가 발생했습니다: {e}"


def render_tab(items: list, market: str, currency: str):
    if not items:
        st.warning("스캔된 데이터가 없습니다. GitHub → Actions → Daily Value Scan → Run workflow를 실행해 주세요.")
        return

    df = pd.DataFrame(items)
    if "div_freq" in df.columns:
        df["배당주기"] = df["div_freq"].apply(_freq_label)
    else:
        df["배당주기"] = "-"

    df = df.rename(columns={
        "ticker": "티커",
        "name": "종목명",
        "sector": "섹터",
        "price": "현재가",
        "fair_price": "적정주가(추정)",
        "mos_price": "안전마진가(20%)",
        "upside": "상승여력(%)",
        "drawdown_52w": "52주고점대비(%)",
        "anchor_mix": "적정가출처",
        "score": "종합점수",
        "sector_pct": "섹터상위(%)",
        "verdict": "판정",
        "flags": "주의태그",
        "per": "PER",
        "pbr": "PBR",
        "roe": "ROE(%)",
        "div_yield": "배당수익률(%)",
        "dps": "주당배당금",
    })

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("스캔된 종목", f"{len(df):,}개")
    k2.metric("강력 저평가(80점+)", f"{int((df['종합점수'] >= 80).sum()):,}개")
    k3.metric("평균 기대 상승여력", f"{df['상승여력(%)'].mean():.1f}%")
    k4.metric("평균 배당수익률", f"{df['배당수익률(%)'].mean():.2f}%")

    with st.container(border=True):
        preset = st.radio(
            "빠른 프리셋",
            ["전체 보기", "안전마진 매수권 (20% 할인)", "강력 저평가 (함정 제외)", "고배당 안전형 (3.5%+)"],
            horizontal=True,
            key=f"pre_{market}",
        )
        c_q, c_sec = st.columns([2, 1])
        q = c_q.text_input("종목명 또는 티커 검색", key=f"q_{market}")
        sectors = ["전체 섹터"] + sorted(df["섹터"].dropna().unique().tolist())
        sec = c_sec.selectbox("섹터 필터", sectors, key=f"sec_{market}")

        f1, f2, f3 = st.columns(3)
        max_per = f1.slider("최대 PER (배 이하)", 5, 50, 35, key=f"per_{market}")
        max_pbr = f2.slider("최대 PBR (배 이하)", 0.5, 6.0, 3.5, 0.1, key=f"pbr_{market}")
        min_div = f3.slider("최소 배당수익률 (% 이상)", 0.0, 10.0, 0.0, 0.5, key=f"div_{market}")

    fdf = df.copy()
    if preset == "안전마진 매수권 (20% 할인)" and "안전마진가(20%)" in fdf.columns:
        fdf = fdf[(fdf["현재가"] <= fdf["안전마진가(20%)"]) & (fdf["주의태그"] == "-")]
    elif preset == "강력 저평가 (함정 제외)":
        fdf = fdf[(fdf["종합점수"] >= 80) & (fdf["주의태그"] == "-")]
    elif preset == "고배당 안전형 (3.5%+)":
        fdf = fdf[fdf["배당수익률(%)"] >= 3.5]

    if sec != "전체 섹터":
        fdf = fdf[fdf["섹터"] == sec]
    if q.strip():
        mask = fdf["종목명"].str.contains(q.strip(), case=False, na=False) | fdf["티커"].str.contains(q.strip(), case=False, na=False)
        fdf = fdf[mask]

    fdf = fdf[
        (fdf["PER"].isna() | (fdf["PER"] <= max_per))
        & (fdf["PBR"].isna() | (fdf["PBR"] <= max_pbr))
        & (fdf["배당수익률(%)"] >= min_div)
    ]

    num_fmt = "%,d" if market == "KR" else "$%,.2f"
    col_cfg = {
        "현재가": st.column_config.NumberColumn(format=num_fmt),
        "적정주가(추정)": st.column_config.NumberColumn(format=num_fmt),
        "안전마진가(20%)": st.column_config.NumberColumn(format=num_fmt),
        "주당배당금": st.column_config.NumberColumn(format=num_fmt),
        "상승여력(%)": st.column_config.NumberColumn(format="%.1f%%"),
        "52주고점대비(%)": st.column_config.NumberColumn(format="%.1f%%"),
        "배당수익률(%)": st.column_config.NumberColumn(format="%.2f%%"),
        "섹터상위(%)": st.column_config.NumberColumn(format="%.1f%%"),
    }
    show_cols = [
        c for c in [
            "티커", "종목명", "섹터", "판정", "종합점수", "섹터상위(%)",
            "현재가", "적정주가(추정)", "안전마진가(20%)", "상승여력(%)", "적정가출처",
            "배당수익률(%)", "주당배당금", "배당주기", "PER", "PBR", "ROE(%)", "52주고점대비(%)", "주의태그"
        ] if c in fdf.columns
    ]
    st.dataframe(fdf[show_cols], use_container_width=True, hide_index=True, column_config=col_cfg)

    st.divider()
    st.subheader("💰 용돈벌이 시뮬레이터 (세금·수수료 반영)")
    if not fdf.empty:
        c1, c2 = st.columns([1, 2])
        with c1:
            sel = st.selectbox("종목 선택", fdf["종목명"].tolist(), key=f"sel_{market}")
            default_amt = 1_000_000 if market == "KR" else 1_000
            step_amt = 100_000 if market == "KR" else 100
            invest = st.number_input(
                f"투자 금액 ({currency})", min_value=1, value=default_amt, step=step_amt, key=f"inv_{market}"
            )
            fee_pct = st.number_input("매매 수수료 (편도 %)", min_value=0.0, max_value=1.0, value=0.015 if market == "KR" else 0.07, step=0.01, key=f"fee_{market}")
            apply_tax = st.checkbox("배당소득세 15.4% 반영", value=True, key=f"tax_{market}")
            apply_us_cap = st.checkbox("미국 양도세 22% 반영 (연 250만원 공제 별도)", value=(market == "US"), key=f"cap_{market}") if market == "US" else False

        row = fdf[fdf["종목명"] == sel].iloc[0]
        price = float(row["현재가"])
        fair = float(row["적정주가(추정)"])
        div_y = float(row["배당수익률(%)"])
        dps_val = float(row.get("주당배당금", 0) or 0)
        freq_txt = row.get("배당주기", "-")

        if price > 0:
            qty = invest / price
            raw_gain = max(0.0, (fair - price) * qty)
            fee_cost = invest * (fee_pct / 100.0) * 2
            net_gain = (raw_gain - fee_cost) * (1 - 0.22) if apply_us_cap else (raw_gain - fee_cost)
            raw_div = qty * dps_val if dps_val > 0 else invest * (div_y / 100.0)
            net_div = raw_div * (1 - 0.154) if apply_tax else raw_div
            total = net_gain + net_div

            with c2:
                m1, m2, m3 = st.columns(3)
                m1.metric("예상 매수 수량", f"{qty:,.2f}주")
                if market == "KR":
                    m2.metric("적정주가 도달 시 차익(세후)", f"{net_gain:,.0f}원")
                    m3.metric(f"연 예상 배당금 ({freq_txt})", f"{net_div:,.0f}원")
                    st.success(f"**총 예상 수익 (시세차익 + 1년 배당):** {total:,.0f}원  (투자금: {invest:,.0f}원 / 수수료: -{fee_cost:,.0f}원)")
                else:
                    m2.metric("적정주가 도달 시 차익(세후)", f"${net_gain:,.2f}")
                    m3.metric(f"연 예상 배당금 ({freq_txt})", f"${net_div:,.2f}")
                    st.success(f"**총 예상 수익 (시세차익 + 1년 배당):** ${total:,.2f}  (투자금: ${invest:,.2f} / 수수료: -${fee_cost:,.2f})")


data = load_data()
st.title("🎯 밸류헌터 v3 (퀀트 저평가 자동 스캐너)")
st.caption(f"마지막 자동 스캔: {data.get('updated_at')} | PC · 모바일 공용 대시보드")

tab_kr, tab_us, tab_search = st.tabs(["🇰🇷 국내 주식 (KR)", "🇺🇸 미국 주식 (US)", "🔎 실시간 종목 진단"])
with tab_kr:
    render_tab(data.get("kr", []), "KR", "원")
with tab_us:
    render_tab(data.get("us", []), "US", "$")
with tab_search:
    st.subheader("🔎 원하는 종목 실시간 가치·점수 진단")
    st.caption("목록에 없는 중소형주도 입력하면 즉시 퀀트 점수와 배당 정보를 계산합니다. (예: `005930`, `035420.KS`, `PLTR`, `SCHD`)")
    inp = st.text_input("종목 코드(6자리) 또는 미국 티커 입력", placeholder="예: 005930 또는 PLTR")
    if st.button("실시간 진단 실행", type="primary") and inp.strip():
        with st.spinner("실시간 데이터 분석 중..."):
            res, err = analyze_single_ticker(inp)
        if err:
            st.error(err)
        else:
            cur = "원" if res["market"] == "KR" else "$"
            fmt = (lambda v: f"{v:,.0f}원") if res["market"] == "KR" else (lambda v: f"${v:,.2f}")
            st.markdown(f"### {res['name']} (`{res['symbol']}`) — **{res['score']}점**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("현재가", fmt(res["price"]))
            c2.metric("적정주가(추정)", fmt(res["fair"]), f"{res['upside']:+.1f}%")
            c3.metric("안전마진가(20%)", fmt(res["mos"]))
            c4.metric(f"주당 배당금 ({res['div_freq']})", fmt(res["dps"]), f"연 {res['div_y']:.2f}%")
            st.info(
                f"**적정가 출처:** {res['anchor_mix']} | "
                f"**PER:** {res['per'] or '-'} | **PBR:** {res['pbr'] or '-'} | **ROE:** {f'{res[\"roe\"]:.1f}%' if res['roe'] is not None else '-'} | "
                f"**주의태그:** {res['flags']}"
            )
