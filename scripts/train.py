"""
train.py — تدريب nanoAi Context Brain (GRU)
===============================================
يقرأ كل ملفات data/*.txt، يبني قاموسًا موحدًا، ويدرّب نموذج GRU صغيرًا
مناسبًا لهاتف محدود الموارد. يحفظ ملفًا واحدًا فقط يُستبدل في مكانه،
ويستكمل تلقائيًا من النموذج السابق إن وُجد (تدريب تراكمي).

الاستخدام:
    python scripts/train.py --config configs/config.yaml
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from torch.optim.lr_scheduler import StepLR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_tools.loader import load_all_text
from models.gru_model import NanoAiContextBrain
from models.vocab import build_vocab, encode
from utils.logger import TrainingLogger
from utils.checkpoint import CheckpointManager
from utils.config_loader import load_config


def build_sequences(tokens, seq_len, augment_reverse=False):
    X, Y = [], []
    for i in range(len(tokens) - seq_len):
        X.append(tokens[i:i + seq_len])
        Y.append(tokens[i + 1:i + seq_len + 1])

    if augment_reverse:
        # تكرار العينات بترتيب معكوس كزيادة بيانات بسيطة (اختياري عبر config)
        n = len(X)
        for i in range(n):
            X.append(list(reversed(X[i])))
            Y.append(list(reversed(Y[i])))

    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def evaluate(model, loader, criterion, vocab_size, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            logits, _ = model(bx)
            loss = criterion(logits.reshape(-1, vocab_size), by.reshape(-1))
            total += loss.item()
    return total / max(1, len(loader))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = TrainingLogger()

    torch.manual_seed(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------------------------------------------
    # تحضير البيانات: كل ملفات data/*.txt + فلتر التنظيف الموحّد
    # -----------------------------------------------------------------
    combined_text = load_all_text(cfg["data"]["data_dir"])
    words = combined_text.split()

    seq_len = cfg["model"]["seq_len"]
    if len(words) <= seq_len:
        logger.warning("البيانات قليلة جدًا للتدريب. شغّل dataset_tools/scraper.py أولاً.")
        return

    vocab, inv_vocab = build_vocab(words, min_freq=cfg["model"]["min_freq"])
    vocab_size = len(vocab)
    tokens = encode(words, vocab)

    X, Y = build_sequences(tokens, seq_len, augment_reverse=cfg["training"].get("augment_reverse", False))

    full_dataset = TensorDataset(X, Y)
    val_size = max(1, int(len(full_dataset) * cfg["data"]["val_ratio"]))
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg["training"]["seed"])
    )

    batch_size = cfg["training"]["batch_size"]
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # -----------------------------------------------------------------
    # النموذج + تدريب تراكمي (استكمال من نموذج سابق إن وُجد)
    # -----------------------------------------------------------------
    mc = cfg["model"]
    model = NanoAiContextBrain(vocab_size, mc["embed_dim"], mc["hidden_dim"], mc["num_layers"]).to(device)

    ckpt = CheckpointManager(cfg["checkpoint"]["dir"], cfg["checkpoint"]["filename"])
    if cfg["checkpoint"].get("incremental", True):
        ckpt.warm_start(model, vocab, device, logger)

    total_params = model.count_parameters()
    logger.info(f"⚡ القاموس: {vocab_size} كلمة | العينات: {len(full_dataset)} | الجهاز: {device}")
    logger.info(f"📐 عدد معاملات النموذج: {total_params:,} (الهدف: ~{mc.get('target_params', 500000):,})")

    tc = cfg["training"]
    criterion = nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])
    optimizer = optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    scheduler = StepLR(optimizer, step_size=tc["lr_step_size"], gamma=tc["lr_gamma"])

    # -----------------------------------------------------------------
    # حلقة التدريب: إيقاف مبكر + حفظ أفضل نسخة فقط (ملف واحد)
    # -----------------------------------------------------------------
    epochs = tc["epochs"]
    patience = tc["patience"]
    logger.info(f"--- بدء التدريب (حتى {epochs} دورة مع إيقاف مبكر) ---")

    best_val = float("inf")
    patience_counter = 0
    settings = {
        "embed_dim": mc["embed_dim"], "hidden_dim": mc["hidden_dim"],
        "num_layers": mc["num_layers"], "seq_len": seq_len,
    }

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _ = model(bx)
            loss = criterion(logits.reshape(-1, vocab_size), by.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=tc["grad_clip_norm"])
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        train_loss = total_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, criterion, vocab_size, device)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(f"الدورة {epoch+1}/{epochs} | فقد التدريب: {train_loss:.4f} | فقد التحقق: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            path = ckpt.save(model, vocab, inv_vocab, settings, val_loss=val_loss)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"⏹️ إيقاف مبكر عند الدورة {epoch+1} (لا تحسن منذ {patience} دورات).")
                break

    logger.info(f"✅ انتهى التدريب. أفضل فقد تحقق: {best_val:.4f}")
    logger.info(f"تم حفظ أفضل نسخة في: {ckpt.path}")


if __name__ == "__main__":
    main()
