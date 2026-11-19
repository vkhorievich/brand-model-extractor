import pandas as pd


class DictionaryBaseline:
    # Простой бейзлайн по словарю из train, чтобы сравнить с нейросетью
    def __init__(self) -> None:
        self.brands: list[str] = []
        self.models: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> None:
        # Забираем уникальные бренды и модели из обучающей выборки
        self.brands = sorted(
            {str(b).strip() for b in train_df["brand"].dropna() if str(b).strip()}
        )
        self.models = sorted(
            {str(m).strip() for m in train_df["model"].dropna() if str(m).strip()}
        )

    def predict_one(self, text: str) -> dict[str, str]:
        text_lower = str(text).lower()

        # Берём первое совпадение в тексте, без учёта регистра
        # Берём первое совпадение — если в отзыве два товара, возьмётся первый
        found_brand = ""
        for brand in self.brands:
            if brand.lower() in text_lower:
                found_brand = brand
                break

        found_model = ""
        for model in self.models:
            if model.lower() in text_lower:
                found_model = model
                break

        return {"pred_brand": found_brand, "pred_model": found_model}

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        preds = result["text"].apply(self.predict_one)
        result["pred_brand"] = preds.apply(lambda x: x["pred_brand"])
        result["pred_model"] = preds.apply(lambda x: x["pred_model"])
        return result


def evaluate_exact_match(df_with_preds: pd.DataFrame) -> dict[str, float]:
    # Считаем долю точных совпадений по бренду, модели и обоим сразу
    # Заменяем NaN на пустую строку, чтобы сравнение не ломалось на пропусках
    brand_acc = (
        df_with_preds["brand"].fillna("") == df_with_preds["pred_brand"].fillna("")
    ).mean()
    model_acc = (
        df_with_preds["model"].fillna("") == df_with_preds["pred_model"].fillna("")
    ).mean()
    both_acc = (
        (df_with_preds["brand"].fillna("") == df_with_preds["pred_brand"].fillna(""))
        & (df_with_preds["model"].fillna("") == df_with_preds["pred_model"].fillna(""))
    ).mean()

    return {
        "brand_accuracy": float(brand_acc),
        "model_accuracy": float(model_acc),
        "joint_accuracy": float(both_acc),
    }


if __name__ == "__main__":
    # Тест берём отдельно, обучение/сбор словаря — только на train
    train_data = pd.read_csv("data/splits/train.csv")
    test_data = pd.read_csv("data/splits/test.csv")

    baseline = DictionaryBaseline()
    baseline.fit(train_data)

    test_preds = baseline.predict(test_data)
    metrics = evaluate_exact_match(test_preds)

    print("=== Результаты Baseline на тестовой выборке ===")
    print(test_preds[["text", "brand", "pred_brand", "model", "pred_model"]])
    print("\nМетрики точности (Exact Match):")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.2f}")