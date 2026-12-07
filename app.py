import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_FILE = Path(__file__).resolve().parent / "results" / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


st.set_page_config(page_title="따릉이 대여 수준 예측", page_icon="🚲")
st.title("따릉이 대여 수준 예측")
st.caption("대여소의 하루 조건으로 대여 수준을 분류합니다.")

if not MODEL_FILE.is_file():
    st.error("학습한 모델 파일이 없습니다. 로컬에서 train.py를 실행해 주세요.")
    st.stop()

artifact = load_model()
categories = artifact["categories"]
bounds = artifact["bounds"]
defaults = artifact["defaults"]

left, right = st.columns(2)
with left:
    weekday = st.selectbox("요일", [day for day in "월화수목금토일" if day in categories["요일"]])
    docks = st.number_input("거치대 수 (개)", value=round(defaults["거치대수"]), step=1)
    rain = st.number_input("강수량 (mm)", value=round(defaults["강수량"], 1), step=0.1)
with right:
    station = st.selectbox("대여소 유형", categories["대여소유형"])
    temperature = st.number_input("기온 (°C)", value=round(defaults["기온"], 1), step=0.1)
    wind = st.number_input("풍속 (m/s)", value=round(defaults["풍속"], 1), step=0.1)

values = {"요일": weekday, "대여소유형": station, "거치대수": docks,
          "기온": temperature, "강수량": rain, "풍속": wind}
numeric = {field: values[field] for field in bounds}
invalid = (any(not math.isfinite(value) for value in numeric.values())
           or docks <= 0 or rain < 0 or wind < 0 or temperature < -273.15)
outside = [f"{field} ({low:g}~{high:g})" for field, (low, high) in bounds.items()
           if not low <= numeric[field] <= high]

if invalid:
    st.error("입력값을 확인해 주세요. 거치대는 1개 이상, 강수량과 풍속은 0 이상이어야 합니다.")
elif outside:
    st.warning("학습 범위를 벗어난 입력은 예측을 보류합니다. " + ", ".join(outside))
else:
    prediction = artifact["model"].predict(pd.DataFrame([values]))[0]
    st.success(f"예측 결과 · 대여 {prediction}")

st.caption(f"사용 모델 · {artifact['name']}")
st.subheader("모델의 한계")
st.markdown("- 이 모델은 가상 데이터로 학습했으므로 서울시 실제 대여량의 예측 성능을 확인하지 않았다.\n- 하루 대여 수준만 분류한다. 정확한 대여 건수나 특정 시간대의 자전거 재고는 예측하지 않는다.")
