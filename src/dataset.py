import os
import pandas as pd
from sklearn.model_selection import train_test_split


def build_sample_dataset() -> pd.DataFrame:
    # Набор примеров отзывов с брендом и моделью для отладки пайплайна и анализа ошибок
    rows = [
        {"text": "Купил телефон Samsung Galaxy S23 в интернет-магазине, экран яркий и плавный.", "brand": "Samsung", "model": "Galaxy S23"},
        {"text": "Ноутбук Apple MacBook Pro 14 работает отлично, батарея держит целый день.", "brand": "Apple", "model": "MacBook Pro 14"},
        {"text": "Xiaomi Redmi Note 12 шустрый за свои деньги, но камера вечером середнячок.", "brand": "Xiaomi", "model": "Redmi Note 12"},
        {"text": "Смартфон Apple iPhone 15 Pro хорошо снимает видео, корпус греется под нагрузкой.", "brand": "Apple", "model": "iPhone 15 Pro"},
        {"text": "Взял планшет Samsung Galaxy Tab S9 для конспектов — стилус супер.", "brand": "Samsung", "model": "Galaxy Tab S9"},
        {"text": "Пылесос Dyson V15 Detect мощно тянет шерсть, но шумноват на турборежиме.", "brand": "Dyson", "model": "V15 Detect"},
        {"text": "Наушники Sony WH-1000XM5 отлично гасят гул в метро и самолёте.", "brand": "Sony", "model": "WH-1000XM5"},
        {"text": "Пользуюсь ASUS ROG Zephyrus G14 для учёбы и игр, компактный и мощный.", "brand": "ASUS", "model": "ROG Zephyrus G14"},
        {"text": "Кофемашина DeLonghi Magnifica S варит вкусный эспрессо каждое утро.", "brand": "DeLonghi", "model": "Magnifica S"},
        {"text": "Монитор LG UltraGear 27GP850 порадовал герцовкой и цветопередачей.", "brand": "LG", "model": "UltraGear 27GP850"},
        {"text": "Часы Garmin Forerunner 265 точно считают пульс на пробежках.", "brand": "Garmin", "model": "Forerunner 265"},
        {"text": "Консоль Sony PlayStation 5 Slim тихая, геймпад DualSense нравится.", "brand": "Sony", "model": "PlayStation 5 Slim"},
        {"text": "Смартфон Google Pixel 8 делает отличные фото ночью, связь стабильная.", "brand": "Google", "model": "Pixel 8"},
        {"text": "Ноутбук Lenovo ThinkPad X1 Carbon лёгкий, клавиатура очень удобная для кода.", "brand": "Lenovo", "model": "ThinkPad X1 Carbon"},
        {"text": "Фен Dyson Supersonic быстро сушит волосы и не перегревает.", "brand": "Dyson", "model": "Supersonic"},
        {"text": "Взял телевизор Samsung Neo QLED QN90C — картинка сочная даже днём.", "brand": "Samsung", "model": "Neo QLED QN90C"},
        {"text": "Планшет Apple iPad Air M2 отлично подходит для заметок и монтажа.", "brand": "Apple", "model": "iPad Air M2"},
        {"text": "Робот-пылесос Roborock S8 Pro Ultra сам моет швабру и строит карту квартиры.", "brand": "Roborock", "model": "S8 Pro Ultra"},
    ]
    return pd.DataFrame(rows)


def prepare_splits(
    df: pd.DataFrame,
    data_dir: str = "data",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    os.makedirs(data_dir, exist_ok=True)
    splits_dir = os.path.join(data_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)

    full_path = os.path.join(data_dir, "reviews_dataset.csv")
    df.to_csv(full_path, index=False, encoding="utf-8")

    # Делим на train (70%), val (15%) и test (15%) с фиксированным seed для воспроизводимости
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=random_state)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=random_state)

    train_df.to_csv(os.path.join(splits_dir, "train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(splits_dir, "val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(splits_dir, "test.csv"), index=False, encoding="utf-8")

    return train_df, val_df, test_df


if __name__ == "__main__":
    dataset_df = build_sample_dataset()
    train_d, val_d, test_d = prepare_splits(dataset_df)
    print(f"Всего записей: {len(dataset_df)}")
    print(f"Размеры сплитов -> train: {len(train_d)}, val: {len(val_d)}, test: {len(test_d)}")