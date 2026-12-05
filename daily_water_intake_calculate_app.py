import math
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
CUP_SIZE_LITERS = 0.25
HIGH_ACTIVITY_ADJUSTMENT_LITERS = 0.25
HOT_WEATHER_ADJUSTMENT_LITERS = 0.25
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


def get_consumed_water():
    while True:
        value = input("오늘 이미 마신 수분량(L): ").strip()
        try:
            consumed_liters = float(value)
        except ValueError:
            print("마신 수분량을 숫자로 입력해 주세요.")
            continue

        if math.isfinite(consumed_liters) and consumed_liters >= 0:
            return consumed_liters
        print("마신 수분량은 0 이상의 유한한 숫자로 입력해 주세요.")


def calculate_remaining_water(target_liters, consumed_liters):
    remaining_liters = max(0.0, target_liters - consumed_liters)
    cups_needed = math.ceil(remaining_liters / CUP_SIZE_LITERS)
    return remaining_liters, cups_needed


def apply_condition_adjustments(predicted_liters, user_data):
    user_values = user_data.iloc[0]
    adjustments = {}
    if user_values["Physical Activity Level"] == "High":
        adjustments["High 활동량"] = HIGH_ACTIVITY_ADJUSTMENT_LITERS
    if user_values["Weather"] == "Hot":
        adjustments["더운 날씨"] = HOT_WEATHER_ADJUSTMENT_LITERS

    adjustment_total = sum(adjustments.values())
    final_recommended_liters = predicted_liters + adjustment_total
    return final_recommended_liters, adjustment_total, adjustments


def main():
    print("=== 일일 수분 섭취량 안내 ===")
    print("기본 예측량을 계산한 뒤 기온·활동량을 보정하고 남은 섭취량을 안내합니다.")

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
    print("\n입력값 확인:")
    print(user_data.to_string(index=False))

    predicted_intake = predict_water_intake(artifact["model"], user_data)
    print("\n=== 기능 1: 기본 수분 섭취량 예측 ===")
    print(f"모델 기본 예측량: {predicted_intake:.2f} L")

    final_recommended_intake, adjustment_total, adjustments = (
        apply_condition_adjustments(predicted_intake, user_data)
    )
    print("\n=== 기능 2: 기온·운동량에 따른 수분량 보정 ===")
    if adjustments:
        for condition, amount in adjustments.items():
            print(f"{condition} 추가 보정: +{amount:.2f} L")
    else:
        print("조건별 추가 보정: 없음")
    print(f"추가 보정 합계: +{adjustment_total:.2f} L")
    print(f"최종 일일 권장량: {final_recommended_intake:.2f} L")

    print("\n=== 기능 3: 남은 수분 섭취량 계산 ===")
    consumed_liters = get_consumed_water()
    remaining_liters, cups_needed = calculate_remaining_water(
        final_recommended_intake,
        consumed_liters,
    )

    print(f"오늘 이미 마신 수분량: {consumed_liters:.2f} L")
    print(f"남은 필요 수분량: {remaining_liters:.2f} L")
    print(
        f"표준 컵(250mL) 기준 앞으로 마실 양: "
        f"{cups_needed}잔 (잔 수는 올림 계산)"
    )
    if remaining_liters == 0:
        print("예측된 오늘의 권장량에 도달했습니다.")
    else:
        print("수분량과 컵 수는 모델 예측 및 설정된 보정 기준에 따른 참고값입니다.")


if __name__ == "__main__":
    main()
