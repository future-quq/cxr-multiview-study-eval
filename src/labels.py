"""2026 official class order. IDs are one-based; No Finding is a target."""
import re

CLASS_NAMES = [
    "Enlarged Cardiomediastinum", "Pneumothorax", "Consolidation", "Pneumonia",
    "Edema", "Cardiomegaly", "Atelectasis", "Lung Opacity", "Pleural Effusion",
    "No Finding",
]
CLASS_IDS = list(range(1, 11))
CLASS_NAMES_ZH = [
    "纵隔心影增大", "气胸", "肺部实变", "肺炎", "肺水肿", "心影扩大",
    "肺不张", "肺部阴影", "胸腔积液", "无异常发现",
]
ID_COLUMNS = ["Subject_id", "Study_id"]
SUBMISSION_COLUMNS = [*ID_COLUMNS, "Predict_class", "Probability"]


def column_key(value):
    return re.sub(r"[\W_]+", "", str(value).strip().lower())


CLASS_ALIASES = {column_key(name): name for name in CLASS_NAMES}
CLASS_ALIASES.update(zip(map(column_key, CLASS_NAMES_ZH), CLASS_NAMES))
CLASS_ALIASES.update({str(i): name for i, name in zip(CLASS_IDS, CLASS_NAMES)})


def class_id(value):
    value = str(value).strip()
    try:
        number = float(value)
        if number.is_integer() and 1 <= number <= 10:
            return int(number)
    except ValueError:
        pass
    key = column_key(value)
    if not key.isdigit() and key in CLASS_ALIASES:
        return CLASS_NAMES.index(CLASS_ALIASES[key]) + 1
    raise ValueError(f"未知类别 {value!r}；官方类别 ID 必须为 1..10")
