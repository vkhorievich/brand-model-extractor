import os
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from src.baseline import DictionaryBaseline, evaluate_exact_match

os.environ.setdefault("HF_HOME", r"D:\hf_cache")


class EncoderExtractor(nn.Module):
    def __init__(self, model_name: str, num_brands: int, num_models: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, cache_dir=os.getenv("HF_HOME", r"D:\hf_cache"))
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.brand_head = nn.Linear(hidden_size, num_brands)
        self.model_head = nn.Linear(hidden_size, num_models)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = (
            outputs.last_hidden_state
            if hasattr(outputs, "last_hidden_state")
            else outputs[0]
        )
        cls_emb = self.dropout(hidden_states[:, 0, :])
        return self.brand_head(cls_emb), self.model_head(cls_emb)


def compute_f1_scores(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    # Считаем Macro F1 и Weighted F1 для оценки качества при дисбалансе классов
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return {"macro_f1": 0.0, "weighted_f1": 0.0}

    total = len(y_true)
    f1_per_label: list[float] = []
    weights: list[int] = []

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        support = sum(1 for t in y_true if t == label)
        f1_per_label.append(f1)
        weights.append(support)

    macro_f1 = sum(f1_per_label) / len(f1_per_label)
    weighted_f1 = (
        sum(f1 * w for f1, w in zip(f1_per_label, weights)) / total if total > 0 else 0.0
    )
    return {"macro_f1": macro_f1, "weighted_f1": weighted_f1}


def evaluate_encoder(
    test_df: pd.DataFrame,
    checkpoint_path: str = "artifacts/encoder_model/checkpoint.pt",
    max_len: int = 64,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_name = checkpoint["model_name"]
    brands = checkpoint["brands"]
    models = checkpoint["models"]

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=r"D:\hf_cache")

    model = EncoderExtractor(model_name, len(brands), len(models)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pred_brands = []
    pred_models = []

    for text in test_df["text"].astype(str):
        tokens = tokenizer.tokenize(text)
        max_body_len = max(1, max_len - 2)
        tokens = tokens[:max_body_len]

        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        token_ids = [cls_id] + tokenizer.convert_tokens_to_ids(tokens) + [sep_id]
        attn_mask = [1] * len(token_ids)

        if len(token_ids) < max_len:
            pad_len = max_len - len(token_ids)
            token_ids = token_ids + [pad_id] * pad_len
            attn_mask = attn_mask + [0] * pad_len

        input_ids_tensor = torch.tensor([token_ids], dtype=torch.long).to(device)
        mask_tensor = torch.tensor([attn_mask], dtype=torch.long).to(device)

        with torch.no_grad():
            b_logits, m_logits = model(input_ids_tensor, mask_tensor)
            b_idx = torch.argmax(b_logits, dim=-1).item()
            m_idx = torch.argmax(m_logits, dim=-1).item()

        pred_brands.append(brands[b_idx])
        pred_models.append(models[m_idx])

    result_df = test_df.copy()
    result_df["pred_brand"] = pred_brands
    result_df["pred_model"] = pred_models
    return result_df


def build_summary_metrics(preds_df: pd.DataFrame) -> dict[str, float]:
    exact = evaluate_exact_match(preds_df)
    brand_f1 = compute_f1_scores(
        preds_df["brand"].astype(str).tolist(),
        preds_df["pred_brand"].astype(str).tolist(),
    )
    model_f1 = compute_f1_scores(
        preds_df["model"].astype(str).tolist(),
        preds_df["pred_model"].astype(str).tolist(),
    )
    return {
        "joint_acc (main)": exact["joint_accuracy"],
        "brand_acc": exact["brand_accuracy"],
        "model_acc": exact["model_accuracy"],
        "brand_macro_f1": brand_f1["macro_f1"],
        "brand_weighted_f1": brand_f1["weighted_f1"],
        "model_macro_f1": model_f1["macro_f1"],
        "model_weighted_f1": model_f1["weighted_f1"],
    }


def print_confusion_matrix(y_true: list[str], y_pred: list[str], title: str) -> None:
    labels = sorted(set(y_true) | set(y_pred))
    index_map = {label: idx for idx, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]

    for t, p in zip(y_true, y_pred):
        matrix[index_map[t]][index_map[p]] += 1

    cm_df = pd.DataFrame(matrix, index=labels, columns=labels)
    print(f"\n=== МАТРИЦА ОШИБОК: {title} (строки — true, столбцы — pred) ===")
    print(cm_df.to_string())


def print_error_analysis(
    preds_df: pd.DataFrame,
    extra_preds_df: pd.DataFrame | None = None,
    min_errors: int = 10,
) -> None:
    def _collect_errors(df: pd.DataFrame, split_label: str) -> list[dict]:
        err_rows = df[
            (df["brand"] != df["pred_brand"])
            | (df["model"] != df["pred_model"])
        ]
        collected = []
        for _, row in err_rows.iterrows():
            short_text = str(row["text"]).replace("\n", " ")[:110]
            reason = "Дисбаланс классов / редкий класс или разговорное упоминание"
            if row["brand"] == "Unknown" and row["pred_brand"] != "Unknown":
                reason = "Ложное срабатывание (модель предсказала бренд там, где в разметке Unknown)"
            elif row["brand"] != "Unknown" and row["pred_brand"] == "Unknown":
                reason = "Пропуск упоминания бренда (редкий класс / шум в тексте)"
            elif row["model"] != row["pred_model"]:
                reason = "Ошибка определения модели (высокая вариативность или редкий класс)"

            collected.append(
                {
                    "split": split_label,
                    "brand": row["brand"],
                    "model": row["model"],
                    "pred_brand": row["pred_brand"],
                    "pred_model": row["pred_model"],
                    "reason": reason,
                    "text": short_text,
                }
            )
        return collected

    all_errors = _collect_errors(preds_df, "test")
    test_errors_count = len(all_errors)

    if len(all_errors) < min_errors and extra_preds_df is not None:
        val_errors = _collect_errors(extra_preds_df, "val")
        needed = min_errors - len(all_errors)
        all_errors.extend(val_errors[:needed])

    print(
        f"\n=== АНАЛИЗ ОШИБОК (на тесте ошибочных строк: {test_errors_count} из {len(preds_df)}; "
        f"в разборе показано: {len(all_errors)}) ==="
    )

    for idx, item in enumerate(all_errors, start=1):
        print(
            f"{idx}. [{item['split']}] true=({item['brand']}, {item['model']}) -> "
            f"pred=({item['pred_brand']}, {item['pred_model']}) | "
            f"причина: {item['reason']} | текст: \"{item['text']}...\""
        )

if __name__ == "__main__":
    train_data = pd.read_csv("data/splits/train.csv")
    val_data = pd.read_csv("data/splits/val.csv")
    test_data = pd.read_csv("data/splits/test.csv")

    baseline = DictionaryBaseline()
    baseline.fit(train_data)
    baseline_preds = baseline.predict(test_data)
    base_summary = build_summary_metrics(baseline_preds)

    summary_rows = [{"Model": "DictionaryBaseline", **base_summary}]

    encoder_preds = None
    if os.path.exists("artifacts/encoder_model/checkpoint.pt"):
        encoder_preds = evaluate_encoder(test_data)
        enc_summary = build_summary_metrics(encoder_preds)
        summary_rows.append({"Model": "RuBERT (fine-tuned)", **enc_summary})

    summary_df = pd.DataFrame(summary_rows).set_index("Model")
    print("=== СВОДНАЯ ТАБЛИЦА МЕТРИК НА ТЕСТЕ ===")
    print(summary_df.round(3).to_string())

    if encoder_preds is not None:

        print_confusion_matrix(
            encoder_preds["brand"].astype(str).tolist(),
            encoder_preds["pred_brand"].astype(str).tolist(),
            title="brand",
        )
        print_confusion_matrix(
            encoder_preds["model"].astype(str).tolist(),
            encoder_preds["pred_model"].astype(str).tolist(),
            title="model",
        )
        val_preds = evaluate_encoder(val_data)
        print_error_analysis(encoder_preds, extra_preds_df=val_preds, min_errors=10)