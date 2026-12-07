import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clean import FEATURES, GROUP, ROOT, TARGET

SEED = 42
LABELS = ["적음", "많음"]
CATEGORICAL = FEATURES[:2]
NUMERIC = FEATURES[2:]
OUTPUT = ROOT / "results"


def pipeline(model):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return make_pipeline(preprocess, model)


def main():
    source = ROOT / "data" / "clean.csv"
    if not source.is_file():
        raise SystemExit("data/clean.csv가 없습니다. python clean.py를 먼저 실행하세요.")
    data = pd.read_csv(source, encoding="utf-8-sig")
    x, y, groups = data[FEATURES], data[TARGET], data[GROUP]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(x, y, groups))
    x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx]
    overlap = len(set(train_groups) & set(groups.iloc[test_idx]))
    if overlap:
        raise RuntimeError("훈련과 테스트에 동일한 관측 묶음이 있습니다.")

    estimators = {
        "기준선": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀": LogisticRegression(max_iter=1000, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(16,), solver="lbfgs", alpha=2,
                             max_iter=4000, tol=1e-3, random_state=SEED),
    }
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    validation = {
        name: cross_val_score(pipeline(model), x_train, y_train, groups=train_groups,
                              cv=inner, scoring="accuracy", error_score="raise").mean()
        for name, model in estimators.items()
    }
    chosen = max(("로지스틱 회귀", "MLP"), key=validation.get)
    report = [
        f"난수 시드 {SEED}, 훈련 {len(train_idx)}행, 테스트 {len(test_idx)}행, 관측 묶음 중복 {overlap}개",
        "결측 대체·스케일링·인코딩은 각 훈련 분할의 Pipeline에서 학습",
        "모델 | 훈련 정확도 | 테스트 정확도 | 훈련 내 교차검증 정확도",
    ]
    predictions = {}
    fitted = {}
    for name, estimator in estimators.items():
        model = pipeline(estimator).fit(x_train, y_train)
        predicted = model.predict(x_test)
        predictions[name], fitted[name] = predicted, model
        report.append(f"{name} | {model.score(x_train, y_train):.3f} | "
                      f"{accuracy_score(y_test, predicted):.3f} | {validation[name]:.3f}")

    predicted = predictions[chosen]
    matrix = confusion_matrix(y_test, predicted, labels=LABELS)
    report.extend([
        f"앱 모델: {chosen} (훈련 내 교차검증 {validation[chosen]:.3f})",
        "혼동행렬: 행은 실제, 열은 예측 (적음, 많음)",
        f"적음 | {matrix[0, 0]} | {matrix[0, 1]}",
        f"많음 | {matrix[1, 0]} | {matrix[1, 1]}",
    ])
    wrong = x_test.assign(실제=y_test, 예측=predicted)
    wrong = wrong.loc[wrong["실제"] != wrong["예측"]]
    report.append(f"오분류 {len(wrong)}행")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wrong.to_csv(OUTPUT / "wrong_examples.csv", index=False, encoding="utf-8-sig")
    joblib.dump({
        "model": fitted[chosen],
        "name": chosen,
        "categories": {k: sorted(x_train[k].dropna().unique().tolist()) for k in CATEGORICAL},
        "bounds": {k: (float(x_train[k].min()), float(x_train[k].max())) for k in NUMERIC},
        "defaults": {k: float(x_train[k].median()) for k in NUMERIC},
    }, OUTPUT / "model.joblib")
    content = "\n".join(report)
    (OUTPUT / "train_log.txt").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
