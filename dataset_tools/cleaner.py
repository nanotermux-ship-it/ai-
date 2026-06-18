import re

# إزالة علامات التشكيل العربية
TASHKEEL_PATTERN = re.compile(r'[\u0617-\u061A\u064B-\u0652]')


def clean_text(text):
    # 1. توحيد الأحرف العربية المتشابهة
    text = re.sub(r'[إأآا]', 'ا', text)
    text = re.sub(r'ة\b', 'ه', text)
    text = re.sub(r'[ىي]', 'ي', text)

    # 2. إزالة التشكيل
    text = TASHKEEL_PATTERN.sub('', text)

    # 3. منع تكرار المسافات
    text = re.sub(r'\s+', ' ', text).strip()
    return text
