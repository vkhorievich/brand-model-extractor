import os
import pandas as pd


def run_eda(
    data_path: str = "data/reviews_dataset.csv",
    splits_dir: str = "data/splits",
) -> dict:
    # Загружаем подготовленный датасет и проверяем сплиты
    df = pd.read_csv(data_path)

    total_rows = len(df)
    missing_by_col = df.isna().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    duplicate_texts = (
        int(df["text"].astype(str).duplicated().sum()) if "text" in df.columns else 0
    )

    text_lens_chars = df["text"].astype(str).str.len()
    text_lens_words = df["text"].astype(str).str.split().str.len()

    brand_counts = (
        df["brand"].astype(str).value_counts()
        if "brand" in df.columns
        else pd.Series(dtype=int)
    )
    model_counts = (
        df["model"].astype(str).value_counts()
        if "model" in df.columns
        else pd.Series(dtype=int)
    )

    split_sizes = {}
    for split_name in ("train", "val", "test"):
        split_file = os.path.join(splits_dir, f"{split_name}.csv")
        if os.path.exists(split_file):
            split_sizes[split_name] = len(pd.read_csv(split_file))

    print("=== ПАСПОРТ ДАТАСЕТА И EDA ===")
    print(f"Файл: {data_path}")
    print(
        f"Объём выборки: {total_rows} записей, столбцов: {df.shape[1]} "
        f"({list(df.columns)})"
    )
    if split_sizes:
        print(f"Разбиение (train / val / test): {split_sizes}")

    print("\n--- Пропуски и дубликаты ---")
    print(f"Пропуски по столбцам: {missing_by_col}")
    print(
        f"Полных дубликатов строк: {duplicate_rows} | "
        f"дубликатов текстов: {duplicate_texts}"
    )

    print("\n--- Длина отзывов ---")
    print(
        f"Символы -> min: {text_lens_chars.min()}, "
        f"median: {text_lens_chars.median():.1f}, "
        f"mean: {text_lens_chars.mean():.1f}, max: {text_lens_chars.max()}"
    )
    print(
        f"Слова   -> min: {text_lens_words.min()}, "
        f"median: {text_lens_words.median():.1f}, "
        f"mean: {text_lens_words.mean():.1f}, max: {text_lens_words.max()}"
    )

    print("\n--- Распределение брендов (brand) ---")
    print(f"Уникальных брендов: {len(brand_counts)}")
    print(brand_counts.head(12).to_string())

    print("\n--- Распределение моделей (model) ---")
    print(f"Уникальных моделей: {len(model_counts)}")
    print(model_counts.head(12).to_string())

    return {
        "total_rows": total_rows,
        "missing_by_col": missing_by_col,
        "duplicate_rows": duplicate_rows,
        "duplicate_texts": duplicate_texts,
        "unique_brands": len(brand_counts),
        "unique_models": len(model_counts),
        "split_sizes": split_sizes,
    }


if __name__ == "__main__":
    run_eda()