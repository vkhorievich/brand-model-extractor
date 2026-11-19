import os
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from baseline import DictionaryBaseline, evaluate_exact_match

# Держим кэш на диске D:
os.environ.setdefault("HF_HOME", r"D:\hf_cache")


class EncoderExtractor(nn.Module):
    # Та же архитектура модели с двумя головами для загрузки весов из чекпоинта
    def __init__(self, model_name: str, num_brands: int, num_models: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, cache_dir=r"D:\hf_cache")
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.brand_head = nn.Linear(hidden_size, num_brands)
        self.model_head = nn.Linear(hidden_size, num_models)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        cls_emb = self.dropout(hidden_states[:, 0, :])
        return self.brand_head(cls_emb), self.model_head(cls_emb)


def evaluate_encoder(test_df: pd.DataFrame, checkpoint_path: str = "artifacts/encoder_model/checkpoint.pt", max_len: int = 64) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Загружаем сохраненный чекпоинт со словарями и весами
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

    # Прогоняем каждый тестовый отзыв через модель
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


if __name__ == "__main__":
    train_data = pd.read_csv("data/splits/train.csv")
    test_data = pd.read_csv("data/splits/test.csv")

    print("=== Сравнение моделей на тестовой выборке ===")

    # 1. Считаем Baseline
    baseline = DictionaryBaseline()
    baseline.fit(train_data)
    baseline_preds = baseline.predict(test_data)
    baseline_metrics = evaluate_exact_match(baseline_preds)

    print("\n[Baseline (Dictionary)]:")
    for k, v in baseline_metrics.items():
        print(f"  {k}: {v:.2f}")

    # 2. Считаем Encoder-модель
    if os.path.exists("artifacts/encoder_model/checkpoint.pt"):
        encoder_preds = evaluate_encoder(test_data)
        encoder_metrics = evaluate_exact_match(encoder_preds)

        print("\n[Encoder Model (RuBERT fine-tuned)]:")
        for k, v in encoder_metrics.items():
            print(f"  {k}: {v:.2f}")
        
        print("\Предсказания Encoder-модели на тесте:")
        print(encoder_preds[["text", "brand", "pred_brand", "model", "pred_model"]])
    else:
        print("\nЧекпоинт не найден. Сначала запустите python src/train.py")