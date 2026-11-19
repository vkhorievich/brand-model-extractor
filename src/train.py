import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

# Держим кэш моделей на диске D:, чтобы не нагружать диск C:
os.environ.setdefault("HF_HOME", r"D:\hf_cache")


class ReviewDataset(Dataset):
    # Готовим тензоры текстов и целевых меток (бренд + модель) для PyTorch
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: AutoTokenizer,
        brand2id: dict[str, int],
        model2id: dict[str, int],
        max_len: int = 64,
    ) -> None:
        self.texts = df["text"].astype(str).tolist()
        self.brand_ids = [brand2id.get(str(b), 0) for b in df["brand"].fillna("")]
        self.model_ids = [model2id.get(str(m), 0) for m in df["model"].fillna("")]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Токенизируем напрямую и режем до max_len с учётом [CLS] и [SEP]
        tokens = self.tokenizer.tokenize(self.texts[idx])
        max_body_len = max(1, self.max_len - 2)
        tokens = tokens[:max_body_len]

        cls_id = self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else 101
        sep_id = self.tokenizer.sep_token_id if self.tokenizer.sep_token_id is not None else 102
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        token_ids = [cls_id] + self.tokenizer.convert_tokens_to_ids(tokens) + [sep_id]
        attn_mask = [1] * len(token_ids)

        if len(token_ids) < self.max_len:
            pad_len = self.max_len - len(token_ids)
            token_ids = token_ids + [pad_id] * pad_len
            attn_mask = attn_mask + [0] * pad_len

        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "brand_label": torch.tensor(self.brand_ids[idx], dtype=torch.long),
            "model_label": torch.tensor(self.model_ids[idx], dtype=torch.long),
        }


class EncoderExtractor(nn.Module):
    # Encoder-модель поверх предобученного трансформера с двумя головами классификации
    def __init__(self, model_name: str, num_brands: int, num_models: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, cache_dir=r"D:\hf_cache")
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.brand_head = nn.Linear(hidden_size, num_brands)
        self.model_head = nn.Linear(hidden_size, num_models)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # В некоторых версиях transformers модель возвращает tuple, где outputs[0] — last_hidden_state
        hidden_states = (
            outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        )
        cls_emb = self.dropout(hidden_states[:, 0, :])
        return self.brand_head(cls_emb), self.model_head(cls_emb)


def train_model(
    model_name: str = "DeepPavlov/rubert-base-cased",
    epochs: int = 10,
    batch_size: int = 2,
    lr: float = 5e-5,
    save_dir: str = "artifacts/encoder_model",
) -> None:
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство для обучения: {device}")

    train_df = pd.read_csv("data/splits/train.csv")
    val_df = pd.read_csv("data/splits/val.csv")

    # Собираем словари классов по train (добавляем пустой класс "" для неизвестных/отсутствующих)
    brands = [""] + sorted({str(b) for b in train_df["brand"].dropna() if str(b).strip()})
    models = [""] + sorted({str(m) for m in train_df["model"].dropna() if str(m).strip()})
    brand2id = {b: i for i, b in enumerate(brands)}
    model2id = {m: i for i, m in enumerate(models)}

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=r"D:\hf_cache")
    train_ds = ReviewDataset(train_df, tokenizer, brand2id, model2id)
    val_ds = ReviewDataset(val_df, tokenizer, brand2id, model2id)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = EncoderExtractor(model_name, len(brands), len(models)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            b_labels = batch["brand_label"].to(device)
            m_labels = batch["model_label"].to(device)

            b_logits, m_logits = model(input_ids, attention_mask)
            # Суммарный лосс по двум задачам: бренд и модель
            loss = criterion(b_logits, b_labels) + criterion(m_logits, m_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Быстрая проверка loss на валидации после эпохи
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                b_labels = batch["brand_label"].to(device)
                m_labels = batch["model_label"].to(device)

                b_logits, m_logits = model(input_ids, attention_mask)
                val_loss += (
                    criterion(b_logits, b_labels) + criterion(m_logits, m_labels)
                ).item()

        print(
            f"Эпоха {epoch}/{epochs} | train_loss: {total_loss / len(train_loader):.4f} "
            f"| val_loss: {val_loss / max(1, len(val_loader)):.4f}"
        )

    os.makedirs(save_dir, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": model_name,
            "brands": brands,
            "models": models,
        },
        os.path.join(save_dir, "checkpoint.pt"),
    )
    print(f"Модель сохранена в {save_dir}/checkpoint.pt")


if __name__ == "__main__":
    train_model()