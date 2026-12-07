import argparse
import ast
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXCLUDED = {"raw", ".venv", "venv", "__pycache__", ".git"}
PLACEHOLDER = re.compile(r"\[작성 필요\]|\b(?:TODO|TBD)\b|___", re.IGNORECASE)
SECRET = re.compile(
    r"""(?im)^\s*(?:[\w.]+\.)?(?:[\w]*api[_-]?key|secret_key|access_token)\s*[:=]\s*(['"])(?=\S)(?!\1).+?\1"""
)
PRIVATE_COLUMN = re.compile(r"이름|성명|학번|연락처|전화|휴대폰|주소|이메일|e-?mail|phone", re.I)
PRIVATE_VALUE = re.compile(
    r"(?<!\d)01[016789][ .-]?\d{3,4}[ .-]?\d{4}(?!\d)|[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}"
)


def public_paths(suffixes):
    return sorted(p for p in ROOT.rglob("*") if p.is_file()
                  and p.suffix.lower() in suffixes
                  and not (set(p.relative_to(ROOT).parts[:-1]) & EXCLUDED))


def read_text(path):
    return path.read_text(encoding="utf-8-sig") if path.is_file() else ""


def csv_contents():
    path = ROOT / "data/clean.csv"
    if not path.is_file():
        return [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        return next(reader, []), list(reader)


def python_syntax():
    paths = public_paths({".py"})
    for path in paths:
        try:
            ast.parse(read_text(path), filename=str(path.relative_to(ROOT)))
        except (SyntaxError, UnicodeError) as err:
            return False, str(err)
    return bool(paths), f"{len(paths)}개 파일"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()

    readme = read_text(ROOT / "README.md")
    ai_log = read_text(ROOT / "AI_LOG.md")
    columns, rows = csv_contents()
    syntax_ok, syntax_detail = python_syntax()
    log = ROOT / "results/train_log.txt"
    inputs = [ROOT / name for name in ("clean.py", "train.py", "data/clean.csv")]
    fresh = (log.is_file() and all(p.is_file() for p in inputs)
             and log.stat().st_mtime_ns > max(p.stat().st_mtime_ns for p in inputs))
    secret_files = [p.relative_to(ROOT).as_posix()
                    for p in public_paths({".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json"})
                    if SECRET.search(read_text(p))]
    private = (bool(columns) and not any(PRIVATE_COLUMN.search(x) for x in columns)
               and not any(PRIVATE_VALUE.search(x) for row in rows for x in row))

    checks = [
        ("README", "넣으면" in readme and not PLACEHOLDER.search(readme), "문제 문장과 빈칸 확인"),
        ("데이터", len(rows) >= 100, f"{len(rows)}행"),
        ("코드 문법", syntax_ok, syntax_detail),
        ("실행 증거", fresh, "학습 로그와 입력 파일의 수정 시각 비교"),
        ("틀린 사례", (ROOT / "results/wrong_examples.csv").is_file(), "오분류 CSV 확인"),
        ("비밀키", not secret_files, ", ".join(secret_files) or "할당 패턴 없음"),
        ("개인정보", private, "정제 데이터의 열 이름과 값 확인"),
        ("AI 기록", bool(ai_log.strip()) and not PLACEHOLDER.search(ai_log), "직접 검증·성찰 기록 확인"),
    ]
    lines = [f"{i}. {name} {'PASS' if ok else 'FAIL'} · {detail}"
             for i, (name, ok, detail) in enumerate(checks, start=1)]
    failures = sum(not ok for _, ok, _ in checks)
    lines.append(f"FAIL {failures}개")
    report = "\n".join(lines)
    if args.output:
        output = args.output.resolve()
        if output.exists() and not (
            output.parent == ROOT and output.name == "check_final.txt"
        ):
            parser.error("기존 파일을 덮어쓸 수 없습니다. 새 파일을 지정해 주세요.")
        output.write_text(report + "\n", encoding="utf-8")
    print(report)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
