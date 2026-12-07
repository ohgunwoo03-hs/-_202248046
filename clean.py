from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "raw" / "따릉이_C.csv"
OUTPUT = ROOT / "data" / "clean.csv"
FEATURES = ["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속"]
TARGET = "대여수준"
GROUP = "관측그룹"
WEEKDAYS = list("월화수목금토일")


def main():
    if not SOURCE.is_file():
        raise SystemExit(f"C그룹 원본 파일이 필요합니다: {SOURCE}")
    data = pd.read_csv(SOURCE, encoding="utf-8-sig", dtype=str)
    required = set(FEATURES) | {TARGET, "날짜", "대여소번호"}
    if required - set(data.columns):
        raise SystemExit(f"필수 열 누락: {sorted(required - set(data.columns))}")

    original_rows = len(data)
    data = data.drop_duplicates().copy()
    print(f"원본 {original_rows}행, 완전 중복 제거 {original_rows - len(data)}행")
    date = pd.to_datetime(data["날짜"], format="%Y-%m-%d", errors="raise")
    weekday = date.dt.dayofweek.map(dict(enumerate(WEEKDAYS)))
    print(f"요일 표기 통일 {(data['요일'] != weekday).sum()}행")
    data["요일"] = weekday

    temperature = data["기온"].str.strip()
    print(f"기온 단위 접미사 제거 {temperature.str.endswith('도', na=False).sum()}행")
    data["기온"] = pd.to_numeric(temperature.str.replace(r"도$", "", regex=True), errors="coerce")
    print(f"기온 -99 결측 처리 {data['기온'].eq(-99).sum()}행")
    data["기온"] = data["기온"].mask(data["기온"].eq(-99))

    for column in ("거치대수", "강수량", "풍속"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    docks = data["거치대수"]
    invalid = docks.notna() & ((docks <= 0) | (docks % 1 != 0))
    print(f"비양수·비정수 거치대수 결측 처리 {invalid.sum()}행")
    data["거치대수"] = docks.mask(invalid)
    print(f"강수량 결측 {data['강수량'].isna().sum()}행, 훈련 중앙값 대체 대상으로 유지")
    for column in ("강수량", "풍속"):
        data[column] = data[column].mask(data[column] < 0)

    if not data[TARGET].isin(["많음", "적음"]).all():
        raise SystemExit("대여수준에 많음·적음 이외의 값이 있습니다.")
    if data["대여소번호"].isna().any() or data["대여소유형"].isna().any():
        raise SystemExit("대여소번호 또는 대여소유형이 비어 있습니다.")

    keys = pd.MultiIndex.from_frame(data[["날짜", "대여소번호"]])
    data[GROUP] = pd.factorize(keys, sort=True)[0] + 1
    print(f"반복되는 날짜·대여소 묶음 {data[GROUP].value_counts().gt(1).sum()}개, 분할에만 사용")
    for column in ("담당자연락처", "대여건수"):
        if column in data:
            print(f"{column} 제외 {data[column].notna().sum()}행")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data[[*FEATURES, TARGET, GROUP]].to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"저장: data/clean.csv ({len(data)}행)")


if __name__ == "__main__":
    main()
