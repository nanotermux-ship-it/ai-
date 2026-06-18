"""
inference.py — محادثة تفاعلية مع نموذج nanoAi المدرَّب
===========================================================
الاستخدام:
    python scripts/inference.py --config configs/config.yaml
    python scripts/inference.py --prompt "ما اسمك؟"
"""
import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_tools.cleaner import clean_text
from models.gru_model import NanoAiContextBrain
from utils.checkpoint import CheckpointManager
from utils.config_loader import load_config

SPECIAL_TOKENS = ('[USER]', '[BOT]')
UNK_TOKEN = '[UNK]'


def load_model(cfg, device):
    ckpt = CheckpointManager(cfg["checkpoint"]["dir"], cfg["checkpoint"]["filename"])
    if not ckpt.exists():
        print(f"❌ لم يتم العثور على {ckpt.path}. شغّل scripts/train.py أولاً!")
        sys.exit(1)

    checkpoint = ckpt.load(map_location=device)
    vocab = checkpoint["vocab"]
    inv_vocab = checkpoint["inv_vocab"]
    settings = checkpoint["settings"]
    vocab_size = len(vocab)

    model = NanoAiContextBrain(
        vocab_size, settings["embed_dim"], settings["hidden_dim"], settings.get("num_layers", 2)
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab, inv_vocab, vocab_size


def generate_response(model, vocab, inv_vocab, user_text, device, max_len=20):
    cleaned = clean_text(user_text)
    full_prompt = f"[USER] {cleaned} [BOT]"

    unk_id = vocab.get(UNK_TOKEN)
    tokens = []
    for w in full_prompt.split():
        if w in vocab:
            tokens.append(vocab[w])
        elif unk_id is not None:
            tokens.append(unk_id)

    if not tokens:
        return "لم أفهم أي كلمة من سؤالك، جرّب صياغة أخرى."

    input_tensor = torch.tensor([tokens], dtype=torch.long, device=device)
    generated_words = []
    hidden = None

    with torch.no_grad():
        for _ in range(max_len):
            logits, hidden = model(input_tensor, hidden)
            next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
            word = inv_vocab.get(next_token, UNK_TOKEN)

            if word in SPECIAL_TOKENS:
                break
            if word != UNK_TOKEN:
                generated_words.append(word)

            input_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)

    if not generated_words:
        return "لم أتوصل لإجابة واضحة، جرّب إعادة صياغة السؤال."
    return " ".join(generated_words)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--prompt", default=None, help="سؤال واحد مباشر بدل المحادثة التفاعلية")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, inv_vocab, vocab_size = load_model(cfg, device)
    max_len = cfg["inference"]["max_new_tokens"]

    if args.prompt:
        print(generate_response(model, vocab, inv_vocab, args.prompt, device, max_len))
        return

    print("🤖 تم تحميل عقل nanoAi بنجاح!")
    print(f"📐 القاموس: {vocab_size} كلمة | الجهاز: {device}")
    print("💡 اكتب 'خروج' لإنهاء المحادثة.")
    print("=" * 50)

    while True:
        user_input = input("\n👤 أنت: ")
        if user_input.strip().lower() in ("خروج", "exit"):
            print("🤖 nanoAi: مع السلامة! 👋")
            break
        if not user_input.strip():
            continue

        response = generate_response(model, vocab, inv_vocab, user_input, device, max_len)
        print(f"🤖 nanoAi: {response}")
        print("-" * 30)


if __name__ == "__main__":
    main()
