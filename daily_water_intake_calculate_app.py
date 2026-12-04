from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "water_intake_model.joblib"
)

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Weight (kg)",
    "Physical Activity Level",
    "Weather",
]

AGE_RANGE = (18, 69)
WEIGHT_RANGE = (45, 109)
CHOICES = {
    "Gender": ["Female", "Male"],
    "Physical Activity Level": ["Low", "Moderate", "High"],
    "Weather": ["Cold", "Normal", "Hot"],
}


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"저장된 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict):
        if "model" not in artifact:
            raise ValueError("모델 파일에 'model' 항목이 없습니다.")
        model = artifact["model"]
        metadata = artifact.get("metadata", {})
    else:
        model = artifact
        metadata = {}

    print(f"모델 로드 성공: {MODEL_PATH.name}")
    return {"model": model, "metadata": metadata}


def _ask_integer(prompt, minimum, maximum):
    while True:
        value = input(prompt).strip()
        try:
            number = int(value)
        except ValueError:
            print("정수로 입력해 주세요.")
            continue

        if minimum <= number <= maximum:
            return number
        print(f"{minimum}부터 {maximum} 사이의 값을 입력해 주세요.")


def _ask_number(prompt, minimum, maximum):
    while True:
        value = input(prompt).strip()
        try:
            number = float(value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue

        if minimum <= number <= maximum:
            return number
        print(f"{minimum}부터 {maximum} 사이의 값을 입력해 주세요.")


def _ask_choice(column, options):
    options_by_lowercase = {option.casefold(): option for option in options}
    choices_text = ", ".join(options)
    while True:
        value = input(f"{column} ({choices_text}): ").strip().casefold()
        if value in options_by_lowercase:
            return options_by_lowercase[value]
        print(f"다음 중 하나를 입력해 주세요: {choices_text}")


def get_user_input(feature_columns=None):
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS

    supported_columns = set(FEATURE_COLUMNS)
    unsupported_columns = [
        column for column in feature_columns if column not in supported_columns
    ]
    if unsupported_columns:
        raise ValueError(f"입력 처리가 정의되지 않은 피처입니다: {unsupported_columns}")

    values = {}
    for column in feature_columns:
        if column == "Age":
            values[column] = _ask_integer(
                f"나이 ({AGE_RANGE[0]}~{AGE_RANGE[1]}): ",
                AGE_RANGE[0],
                AGE_RANGE[1],
            )
        elif column == "Weight (kg)":
            values[column] = _ask_number(
                f"체중(kg) ({WEIGHT_RANGE[0]}~{WEIGHT_RANGE[1]}): ",
                WEIGHT_RANGE[0],
                WEIGHT_RANGE[1],
            )
        else:
            values[column] = _ask_choice(column, CHOICES[column])

    return pd.DataFrame([values], columns=feature_columns)


def predict_water_intake(model, user_data):
    if user_data.empty:
        raise ValueError("예측할 사용자 입력값이 없습니다.")

    predictions = model.predict(user_data)
    if len(predictions) != 1:
        raise ValueError("사용자 1명의 예측 결과를 반환하지 않았습니다.")
    return float(predictions[0])


def main():
    try:
        artifact = load_model()
    except (FileNotFoundError, ValueError) as error:
        print(f"모델 로드 실패: {error}")
        return

    feature_columns = artifact["metadata"].get(
        "feature_columns",
        FEATURE_COLUMNS,
    )
    user_data = get_user_input(feature_columns)
    predicted_intake = predict_water_intake(artifact["model"], user_data)
    print("\n입력값 확인:")
    print(user_data.to_string(index=False))
    print(f"\n기본 일일 권장 수분 섭취량 예측값: {predicted_intake:.2f} L")


if __name__ == "__main__":
    main()
