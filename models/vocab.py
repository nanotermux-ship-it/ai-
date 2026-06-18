from collections import Counter


def build_vocab(words, min_freq=2):
    """يبني قاموسًا من الكلمات، مع دمج الكلمات النادرة (< min_freq) في [UNK].

    هذا يقلل تشتت القاموس ويعطي [UNK] إشارة تدريب حقيقية، بدل أن يبقى
    تمثيله عشوائيًا وغير مدرَّب أبدًا.
    """
    counts = Counter(words)
    kept_words = sorted(w for w, c in counts.items() if c >= min_freq)

    vocab = {w: i for i, w in enumerate(kept_words)}
    if '[UNK]' not in vocab:
        vocab['[UNK]'] = len(vocab)
    for special in ['[USER]', '[BOT]']:
        if special not in vocab:
            vocab[special] = len(vocab)

    inv_vocab = {i: w for w, i in vocab.items()}
    return vocab, inv_vocab


def encode(words, vocab):
    unk_id = vocab['[UNK]']
    return [vocab.get(w, unk_id) for w in words]
