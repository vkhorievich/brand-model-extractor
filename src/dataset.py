import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

# Словарь брендов (с вариантами написания) и моделей для разметки реальных отзывов
BRAND_ALIASES: dict[str, list[str]] = {
    "Samsung": ["samsung", "самсунг"],
    "Apple": ["apple", "эппл", "эпл"],
    "Xiaomi": ["xiaomi", "сяоми", "ксиоми"],
    "POCO": ["poco", "поко"],
    "Realme": ["realme", "реалми"],
    "Huawei": ["huawei", "хуавей"],
    "Honor": ["honor", "хонор"],
    "Sony": ["sony", "сони"],
    "JBL": ["jbl", "джейбиэль", "жбл"],
    "ASUS": ["asus", "асус"],
    "Lenovo": ["lenovo", "леново"],
    "Dyson": ["dyson", "дайсон"],
    "LG": ["lg", "элджи", "лдж"],
    "Philips": ["philips", "филипс"],
    "Bosch": ["bosch", "бош"],
    "Redmi": ["redmi", "редми"],
}

BRAND_MODELS: dict[str, list[str]] = {
    "Samsung": ["galaxy s23", "galaxy s24", "galaxy a54", "galaxy a55", "galaxy buds", "galaxy tab"],
    "Apple": ["iphone 15", "iphone 14", "iphone 13", "iphone 11", "айфон", "airpods pro", "airpods", "macbook", "ipad"],
    "Xiaomi": ["redmi note 12", "redmi note 13", "redmi buds", "mi band", "smart band", "редми"],
    "POCO": ["poco x6", "poco f5", "poco m5"],
    "Realme": ["realme 11", "realme 12", "buds air", "gt neo"],
    "Huawei": ["freebuds", "matebook", "watch gt", "pura 70"],
    "Honor": ["magicbook", "choice earbuds", "honor 90", "x8b"],
    "Sony": ["wh-1000xm5", "wh-1000xm4", "wf-1000xm5", "playstation 5", "ps5", "dualsense"],
    "JBL": ["tune 510bt", "tune 720bt", "charge 5", "flip 6", "wave buds", "tune", "charge", "flip"],
    "ASUS": ["rog zephyrus", "tuf gaming", "zenbook", "vivobook"],
    "Lenovo": ["thinkpad", "legion", "ideapad", "yoga"],
    "Dyson": ["v15", "v11", "supersonic", "airwrap"],
    "LG": ["ultragear", "oled", "nanocell"],
    "Philips": ["oneblade", "sonicare", "series 5000"],
    "Bosch": ["series 6", "series 4", "unlimited"],
    "Redmi": ["note 12", "note 13", "buds", "redmi"],
}


def _build_review_text(row: pd.Series) -> str:
    parts: list[str] = []
    for col in ("text", "pros", "cons"):
        if col in row and pd.notna(row[col]):
            val = str(row[col]).strip()
            if val and val.lower() not in ("nan", "none", "нет", "минусов нет", "плюсов нет"):
                parts.append(val)
    combined = " | ".join(parts) if parts else ""
    return re.sub(r"\s+", " ", combined).strip()


def _extract_mentions(text: str) -> tuple[str, str]:
    low = text.lower()
    found_brand = "Unknown"

    for brand, aliases in BRAND_ALIASES.items():
        for alias in aliases:
            if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", low):
                found_brand = brand
                break
        if found_brand != "Unknown":
            break

    found_model = "Unknown"
    search_pool = (
        BRAND_MODELS[found_brand]
        if found_brand in BRAND_MODELS
        else [m for models in BRAND_MODELS.values() for m in models]
    )
    for model in sorted(search_pool, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(model)}(?!\w)", low):
            found_model = model
            break

    return found_brand, found_model


def prepare_from_raw_csv(
    raw_csv_path: str = "data/raw_reviews.csv",
    data_dir: str = "data",
    max_scan_rows: int = 5000,
    target_rows: int = 300,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    os.makedirs(data_dir, exist_ok=True)
    splits_dir = os.path.join(data_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)

    raw_df = pd.read_csv(raw_csv_path)
    if len(raw_df) > max_scan_rows:
        raw_df = raw_df.sample(n=max_scan_rows, random_state=random_state)

    matched_records = []
    fallback_records = []

    for _, row in raw_df.iterrows():
        text = _build_review_text(row)
        if not text:
            continue
        brand, model = _extract_mentions(text)
        rec = {
            "text": text,
            "brand": brand,
            "model": model,
            "category": row["category"] if "category" in raw_df.columns else "unknown",
        }
        if brand != "Unknown" or model != "Unknown":
            matched_records.append(rec)
        else:
            fallback_records.append(rec)

    # Формируем выборку: в приоритете отзывы с найденными брендами/моделями
    combined = matched_records + fallback_records
    df = pd.DataFrame(combined).drop_duplicates(subset=["text"]).reset_index(drop=True)
    if len(df) > target_rows:
        df = df.iloc[:target_rows].reset_index(drop=True)

    full_path = os.path.join(data_dir, "reviews_dataset.csv")
    df.to_csv(full_path, index=False, encoding="utf-8")

    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=random_state)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=random_state)

    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(splits_dir, "val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False, encoding="utf-8")

    return train_df, val_df, test_df


if __name__ == "__main__":
    tr, va, te = prepare_from_raw_csv()
    print(f"Готово! Сплиты -> train: {len(tr)}, val: {len(va)}, test: {len(te)}")