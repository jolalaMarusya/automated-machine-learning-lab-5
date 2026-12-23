import math

NUMERIC = (
    "duration", "credit_amount", "installment_commitment", "residence_since",
    "age", "existing_credits", "num_dependents",
)
CATEGORICAL = (
    "checking_status", "credit_history", "purpose", "savings_status", "employment",
    "personal_status", "other_parties", "property_magnitude", "other_payment_plans",
    "housing", "job", "own_telephone", "foreign_worker",
)
FEATURES = NUMERIC + CATEGORICAL
TARGET = "class"
ROW_ID = "row_id"
LABELS = {0: "bad", 1: "good"}


def validate_features(value):
    if not isinstance(value, dict):
        raise ValueError("features must be an object")
    missing, extra = sorted(set(FEATURES) - value.keys()), sorted(value.keys() - set(FEATURES))
    if missing or extra:
        raise ValueError(f"invalid features; missing={missing}, extra={extra}")
    for field in NUMERIC:
        number = value[field]
        if (
            type(number) not in (int, float)
            or not 1 <= number <= 2**31 - 1
            or not math.isfinite(number)
            or number != int(number)
        ):
            raise ValueError(f"{field} must be a positive integer")
    for field in CATEGORICAL:
        text = value[field]
        if not isinstance(text, str) or not text.strip() or len(text) > 128:
            raise ValueError(f"{field} must be a non-empty string of at most 128 characters")
    return {field: int(value[field]) if field in NUMERIC else value[field] for field in FEATURES}
