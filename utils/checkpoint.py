import os
import torch


class CheckpointManager:
    """يحفظ النموذج في ملف واحد يُستبدل في مكانه (لا تراكم ملفات على الهاتف).

    يدعم أيضًا "الاستكمال التراكمي": عند بدء تدريب جديد، إن وُجد نموذج سابق
    بنفس البنية، تُنسخ أوزان GRU مباشرة، وتُنسخ صفوف embedding/fc للكلمات
    المشتركة بين القاموس القديم والجديد، فيُكمل النموذج من خبرته السابقة
    بدل البدء من الصفر — هذا يوفر وقت التدريب مع كل دفعة بيانات جديدة.
    """

    def __init__(self, save_dir="models", filename="nano_chat_model.pth"):
        self.save_dir = save_dir
        self.path = os.path.join(save_dir, filename)
        os.makedirs(save_dir, exist_ok=True)

    def exists(self):
        return os.path.exists(self.path)

    def save(self, model, vocab, inv_vocab, settings, val_loss=None, extra=None):
        state = {
            "model_state_dict": model.state_dict(),
            "vocab": vocab,
            "inv_vocab": inv_vocab,
            "settings": settings,
            "val_loss": val_loss,
        }
        if extra:
            state.update(extra)
        torch.save(state, self.path)
        return self.path

    def load(self, map_location="cpu"):
        if not self.exists():
            return None
        return torch.load(self.path, map_location=map_location, weights_only=False)

    def warm_start(self, model, vocab, device, logger=None):
        """يحاول استكمال أوزان النموذج الجديد من ملف محفوظ سابقًا.
        يعيد عدد الكلمات المشتركة المنقولة (0 إن لم يوجد نموذج سابق أو فشل النقل).
        """
        if not self.exists():
            if logger:
                logger.info("لا يوجد نموذج سابق، سيبدأ التدريب من الصفر.")
            return 0

        try:
            ckpt = self.load(map_location=device)
            prev_vocab = ckpt["vocab"]
            prev_state = ckpt["model_state_dict"]

            reusable = {
                k: v for k, v in prev_state.items()
                if k.startswith("rnn.") and k in model.state_dict()
                and model.state_dict()[k].shape == v.shape
            }
            model.load_state_dict(reusable, strict=False)

            carried = 0
            prev_emb = prev_state.get("embedding.weight")
            prev_fc_w = prev_state.get("fc.weight")
            prev_fc_b = prev_state.get("fc.bias")
            with torch.no_grad():
                for word, new_id in vocab.items():
                    old_id = prev_vocab.get(word)
                    if old_id is None:
                        continue
                    if prev_emb is not None and old_id < prev_emb.shape[0]:
                        model.embedding.weight[new_id] = prev_emb[old_id]
                    if prev_fc_w is not None and old_id < prev_fc_w.shape[0]:
                        model.fc.weight[new_id] = prev_fc_w[old_id]
                        model.fc.bias[new_id] = prev_fc_b[old_id]
                    carried += 1

            if logger:
                logger.info(f"🔄 استكمال من نموذج سابق: {len(reusable)} مصفوفة GRU، "
                            f"{carried}/{len(vocab)} كلمة مشتركة من القاموس القديم.")
            return carried
        except Exception as e:
            if logger:
                logger.warning(f"تعذر استكمال النموذج السابق ({e}) — سيبدأ التدريب من الصفر.")
            return 0
