import os
import pandas as pd
from sklearn.model_selection import train_test_split


def create_dataset(output_path: str = "data/reviews_dataset.csv") -> pd.DataFrame:
    """
    Формирует начальный набор отзывов из e-commerce с разметкой бренда и модели.

    Тут: на этапе отладки пайплайна используется небольшой синтетический
    набор данных , дальше выборку можно расширить
    или подгрузить внешний датасет без изменения логики обработки.
    """
    # Синтетические примеры отзывов: текст отзыва, целевой бренд и модель товара
    samples = {
        "text": [
            "Купил телефон Samsung Galaxy S23 в интернет-магазине, камера просто супер!",
            "Ноутбук Apple MacBook Pro 14 работает отлично, но цена кусается.",
            "Телевизор Xiaomi Mi TV выдает отличную картинку за свои деньги.",
            "Смартфон Xiaomi Redmi Note 12 зависает иногда при играх.",
            "Планшет Samsung Galaxy Tab S9 удобен для конспектов и рисования.",
            "Наушники Apple AirPods Pro 2 хорошо подавляют шум в метро."
        ],
        "brand": ["Samsung", "Apple", "Xiaomi", "Xiaomi", "Samsung", "Apple"],
        "model": [
            "Galaxy S23",
            "MacBook Pro 14",
            "Mi TV",
            "Redmi Note 12",
            "Galaxy Tab S9",
            "AirPods Pro 2"
        ],
    }

    df = pd.DataFrame(samples)

    # Гарантируем существование директории для сохранения данных
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    return df


def run_eda(df: pd.DataFrame) -> None:
    """
    Выполняет базовый разведочный анализ данных (EDA) для этапа 2 курсовой работы:
    - объем выборки;
    - проверка пропусков и дубликатов;
    - распределение целевых сущностей (брендов).
    """
    print("=== Разведочный анализ данных (EDA) ===")
    print(f"Объем выборки (количество записей): {len(df)}")
    print(f"Количество дубликатов по тексту отзыва: {df.duplicated(subset=['text']).sum()}")
    print("Количество пропусков по столбцам:")
    print(df.isna().sum())
    print("\nРаспределение по брендам:")
    print(df["brand"].value_counts())


def split_dataset(df: pd.DataFrame, output_dir: str = "data/splits") -> None:
    """
    Разбивает датасет на обучающую (train), валидационную (val) и тестовую (test)
    выборки. Тестовая выборка сохраняется отдельно и не используется при обучении.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Сначала отделяем тестовую выборку (например, ~20%, минимум 1-2 примера на малом объеме)
    train_val_df, test_df = train_test_split(
        df, test_size=2, random_state=42
    )
    # Затем оставшуюся часть делим на train и val
    train_df, val_df = train_test_split(
        train_val_df, test_size=1, random_state=42
    )

    train_df.to_csv(f"{output_dir}/train.csv", index=False, encoding="utf-8")
    val_df.to_csv(f"{output_dir}/val.csv", index=False, encoding="utf-8")
    test_df.to_csv(f"{output_dir}/test.csv", index=False, encoding="utf-8")

    print("\n=== Разбиение на выборки завершено ===")
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")


if __name__ == "__main__":
    # Точка входа для запуска подготовки данных, EDA и разбиения
    dataset_df = create_dataset()
    run_eda(dataset_df)
    split_dataset(dataset_df)