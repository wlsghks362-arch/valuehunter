import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="밸류헌터 - 저평가 자동 스캐너", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "screener_latest.json"

@st.cache_data(ttl=120)
def load_data():
    if DATA_PATH.exists():
        try:
            return json.loads(DATA_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"updated_at": "아직 스캔 전 (GitHub Actions 실행 필요)", "kr": [], "us": []}

def render_tab(items: list, market: str, currency: str):
    if not items:
        st.warning("스캔된 데이터가 없습니다. GitHub → Actions → Daily Value Scan → Run workflow를 한 번 실행해 주세요.")
        return

    df = pd.DataFrame(items)
    df = df.rename(columns={
        "ticker": "티커",
        "name": "종목명",
        "sector": "섹터",
        "price": "현재가",
        "fair_price": "적정주가(추정)",
        "upside": "상승여력(%)",
        "score": "종합점수",
        "per": "PER",
        "pbr": "PBR",
        "roe": "ROE(%)",
        "div_yield": "배당수익률(%)",
    })

    # KPI 카드
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("스캔된 종목", f"{len(df)}개")
    k2.metric("강력 저평가(80점+)", f"{(df['종합점수'] >= 80).sum()}개")
    k3.metric("평균 기대 상승여력", f"{df['상승여력(%)'].mean():.1f}%")
    k4.metric("평균 배당수익률", f"{df['배당수익률(%)'].mean():.2f}%")

    # 프리셋 & 슬라이더 필터
    with st.container(border=True):
        preset = st.radio(
            "빠른 프리셋",
            ["전체 보기", "강력 저평가 (80점+)", "고배당 안전형 (3%+)", "상승여력 높음 (20%+)"],
            horizontal=True,
            key=f"pre_{market}",
        )
        q = st.text_input("종목명 또는 티커 검색", key=f"q_{market}")
        f1, f2, f3 = st.columns(3)
        max_per = f1.slider("최대 PER (배 이하)", 5, 50, 40, key=f"per_{market}")
        max_pbr = f2.slider("최대 PBR (배 이하)", 0.5, 5.0, 3.0, 0.1, key=f"pbr_{market}")
        min_div = f3.slider("최소 배당수익률 (% 이상)", 0.0, 10.0, 0.0, 0.5, key=f"div_{market}")

    fdf = df.copy()
    if preset == "강력 저평가 (80점+)":
        fdf = fdf[fdf["종합점수"] >= 80]
    elif preset == "고배당 안전형 (3%+)":
        fdf = fdf[fdf["배당수익률(%)"] >= 3.0]
    elif preset == "상승여력 높음 (20%+)":
        fdf = fdf[fdf["상승여력(%)"] >= 20.0]

    if q.strip():
        mask = fdf["종목명"].str.contains(q.strip(), case=False, na=False) | fdf["티커"].str.contains(q.strip(), case=False, na=False)
        fdf = fdf[mask]

    fdf = fdf[
        (fdf["PER"].isna() | (fdf["PER"] <= max_per)) &
        (fdf["PBR"].isna() | (fdf["PBR"] <= max_pbr)) &
        (fdf["배당수익률(%)"] >= min_div)
    ]

    st.dataframe(fdf, use_container_width=True, hide_index=True)

    # 용돈벌이 시뮬레이터
    st.divider()
    st.subheader("💰 용돈벌이 시뮬레이터 (세후 실수령 추정)")
    if not fdf.empty:
        c1, c2 = st.columns([1, 2])
        with c1:
            sel = st.selectbox("종목 선택", fdf["종목명"].tolist(), key=f"sel_{market}")
            default_amt = 1000000 if market == "KR" else 1000
            step_amt = 100000 if market == "KR" else 100
            invest = st.number_input(
                f"투자 금액 ({currency})", min_value=1, value=default_amt, step=step_amt, key=f"inv_{market}"
            )
            apply_tax = st.checkbox("배당소득세 15.4% 반영", value=True, key=f"tax_{market}")

        row = fdf[fdf["종목명"] == sel].iloc[0]
        price = float(row["현재가"])
        fair = float(row["적정주가(추정)"])
        div_y = float(row["배당수익률(%)"])

        if price > 0:
            qty = invest / price
            gain = max(0.0, (fair - price) * qty)
            raw_div = invest * (div_y / 100.0)
            net_div = raw_div * (1 - 0.154) if apply_tax else raw_div
            total = gain + net_div

            with c2:
                m1, m2, m3 = st.columns(3)
                m1.metric("예상 매수 수량", f"{qty:.2f}주")
                if market == "KR":
                    m2.metric("적정주가 도달 시 차익", f"{gain:,.0f}원")
                    m3.metric("연 예상 배당금", f"{net_div:,.0f}원")
                    st.success(f"**총 예상 수익 (시세차익 + 1년 배당):** {total:,.0f}원")
                else:
                    m2.metric("적정주가 도달 시 차익", f"${gain:,.2f}")
                    m3.metric("연 예상 배당금", f"${net_div:,.2f}")
                    st.success(f"**총 예상 수익 (시세차익 + 1년 배당):** ${total:,.2f}")

data = load_data()
st.title("🎯 밸류헌터 (저평가 자동 스캐너)")
st.caption(f"마지막 자동 스캔: {data.get('updated_at')} | PC · 모바일 공용 대시보드")

tab_kr, tab_us = st.tabs(["🇰🇷 국내 주식 (KR)", "🇺🇸 미국 주식 (US)"])
with tab_kr:
    render_tab(data.get("kr", []), "KR", "원")
with tab_us:
    render_tab(data.get("us", []), "US", "$")
