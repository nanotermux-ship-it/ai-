import os
import glob
from dataset_tools.cleaner import clean_text

DATA_DIR = "data"


def load_all_text(data_dir=DATA_DIR, verbose=True):
    """يقرأ كل ملفات data/*.txt، ينظفها بفلتر موحّد، ويدمجها في نص واحد للتدريب."""
    pattern = os.path.join(data_dir, "*.txt")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"لا توجد ملفات بيانات (*.txt) داخل '{data_dir}/'. "
            f"شغّل dataset_tools/scraper.py أولاً أو ضع ملفات نصية يدويًا في هذا المجلد."
        )

    if verbose:
        print(f"📂 ملفات البيانات ({len(files)}):")

    combined_parts = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        cleaned = clean_text(raw)
        cleaned = " ".join(cleaned.split())

        if verbose:
            print(f"   - {os.path.basename(path)}: {len(cleaned.split()):,} كلمة")

        if cleaned:
            combined_parts.append(cleaned)

    combined = " ".join(combined_parts)
    if verbose:
        print(f"📊 إجمالي الكلمات بعد التجميع: {len(combined.split()):,}")

    return combined
