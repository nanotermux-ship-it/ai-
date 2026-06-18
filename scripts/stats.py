"""
stats.py — يساعد على ضبط min_freq بحيث يقترب حجم النموذج من الهدف (~500K معامل)
=================================================================================
الاستخدام:
    python scripts/stats.py --config configs/config.yaml
"""
import os
import sys
import argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_tools.loader import load_all_text
from utils.config_loader import load_config


def gru_layer_params(input_size, hidden_size):
    # weight_ih: (3H, in) | weight_hh: (3H, H) | bias_ih + bias_hh: 2*(3H)
    return 3 * hidden_size * input_size + 3 * hidden_size * hidden_size + 2 * 3 * hidden_size


def estimate_total_params(vocab_size, embed_dim, hidden_dim, num_layers):
    embed = vocab_size * embed_dim
    rnn = gru_layer_params(embed_dim, hidden_dim)
    for _ in range(1, num_layers):
        rnn += gru_layer_params(hidden_dim, hidden_dim)
    fc = hidden_dim * vocab_size + vocab_size
    return embed + rnn + fc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    mc = cfg["model"]
    embed_dim, hidden_dim, num_layers = mc["embed_dim"], mc["hidden_dim"], mc["num_layers"]
    target_params = mc.get("target_params", 500_000)

    combined = load_all_text(cfg["data"]["data_dir"])
    words = combined.split()
    counts = Counter(words)

    print(f"📊 إجمالي عدد الكلمات: {len(words):,}")
    print(f"📊 عدد الكلمات الفريدة: {len(counts):,}")
    print()
    print(f"{'min_freq':>10} | {'حجم القاموس':>12} | {'تقدير المعاملات':>18} | الفرق عن الهدف")
    print("-" * 65)

    best_min_freq, best_diff = None, None
    for min_freq in [1, 2, 3, 4, 5, 7, 10, 15, 20, 30]:
        kept = sum(1 for w, c in counts.items() if c >= min_freq)
        vocab_size = kept + 3
        params = estimate_total_params(vocab_size, embed_dim, hidden_dim, num_layers)
        diff = params - target_params

        marker = ""
        if best_diff is None or abs(diff) < abs(best_diff):
            best_min_freq, best_diff = min_freq, diff
            marker = " <-- أقرب للهدف"

        print(f"{min_freq:>10} | {vocab_size:>12,} | {params:>18,} | {diff:+,}{marker}")

    print()
    print(f"🎯 الهدف: ~{target_params:,} معامل (embed_dim={embed_dim}, hidden_dim={hidden_dim}, num_layers={num_layers})")
    if best_min_freq is not None:
        print(f"✅ القيمة المقترحة لـ model.min_freq في config.yaml: {best_min_freq}")

    if len(words) < 20_000:
        print()
        print("⚠️ عدد الكلمات الحالي قليل نسبيًا لهذا الحجم من النموذج.")
        print("   شغّل dataset_tools/scraper.py عدة مرات لزيادة البيانات قبل التدريب.")


if __name__ == "__main__":
    main()
