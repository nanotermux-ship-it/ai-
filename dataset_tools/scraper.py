"""
scraper.py — جلب بيانات تدريب عربية نقية من مصادر متعددة
=============================================================
المصادر:
  1) محادثات شخصية مبنية على profile.json
  2) أمثال عربية مع شرحها (مصدر محلي نقي 100٪)
  3) ويكيبيديا العربية (API مفتوح، دفعات متوازية، فلاتر جودة)

الاستخدام:
    python dataset_tools/scraper.py --output data --target 1000
"""
import os
import sys
import json
import random
import re
import time
import hashlib
import argparse
import threading
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_tools.cleaner import clean_text

# ---------------------------------------------------------------------------
WIKI_API = "https://ar.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "NanoAiChatbot/1.0 (personal offline chatbot dataset)"}

BATCH_SIZE = 20
MAX_WORKERS = 5
MAX_PARAGRAPHS_PER_PAGE = 3
MAX_SENTENCES = 2
MAX_ANSWER_WORDS = 35
MIN_PARAGRAPH_LEN = 40
MIN_ARABIC_RATIO = 0.6
MAX_CONSECUTIVE_FAILURES = 8

PERSONAL_RATIO = 0.10
PROVERB_RATIO = 0.10

ARABIC_RE = re.compile(r'[\u0600-\u06FF]')
SENTENCE_SPLIT_RE = re.compile(r'(?<=[\.\u061F!])\s+')

DEFAULT_PROFILE = {
    "name": "محمد",
    "role": "مطوّر برمجيات ومهتم بالذكاء الاصطناعي",
    "bio": "أهتم ببناء نماذج صغيرة للهواتف وتطبيقات أندرويد",
    "skills": ["Python", "PyTorch", "Java", "تطوير تطبيقات أندرويد", "معالجة اللغة الطبيعية"],
    "projects": [
        {"name": "شات بوت محلي للهاتف", "desc": "نموذج صغير يعمل بالكامل على الهاتف بدون إنترنت"},
        {"name": "تطبيق تنظيم المهام", "desc": "تطبيق أندرويد لتنظيم المهام اليومية بواجهة بسيطة"}
    ],
    "experience": [{"role": "مطوّر تطبيقات", "place": "شركة تقنية", "years": "سنتان"}],
    "education": "بكالوريوس علوم حاسب",
    "contact": "تواصل عبر البريد الإلكتروني الموجود في ملفي الشخصي",
    "hobbies": ["القراءة", "كرة القدم", "تجربة أدوات الذكاء الاصطناعي"],
    "favorite_tool": "VS Code",
    "goals": "تطوير مساعد ذكي يعمل بالكامل على الهاتف بدون إنترنت",
    "fun_fact": "بدأت البرمجة في سن مبكرة وأحب التجارب الصغيرة"
}

SMALL_TALK = [
    ("السلام عليكم", "وعليكم السلام، كيف أقدر أساعدك؟"),
    ("هلا", "هلا والله، تحت أمرك"),
    ("مرحبا", "مرحبًا بك، كيف يمكنني المساعدة؟"),
    ("كيف حالك؟", "بخير الحمدلله، وانت كيف حالك؟"),
    ("شكرا", "العفو، تحت أمرك في أي وقت"),
    ("شكرا جزيلا", "لا شكر على واجب"),
    ("مع السلامة", "في أمان الله، تواصل معي وقت ما تحتاج"),
    ("تصبح على خير", "وانت من أهله، تصبح على خير"),
    ("صباح الخير", "صباح النور والسرور"),
    ("مساء الخير", "مساء النور"),
    ("شلونك", "تمام الحمدلله، وانت شلونك؟"),
    ("ايش اخبارك", "الحمدلله بخير، وانت؟"),
    ("هل يمكنك مساعدتي؟", "تأكيد، اسأل وانا حاضر"),
    ("ممتاز", "تسلم، سعيد إني قدرت أساعدك"),
    ("من انت بالضبط", "أنا مساعد ذكي صغير يعمل على هاتفك"),
    ("هل انت انسان؟", "لا، أنا برنامج ذكاء اصطناعي صغير"),
    ("ما رأيك بالذكاء الاصطناعي", "أعتقد أنه مجال مثير ومتطور بسرعة"),
    ("اخبرني نكتة", "ليس عندي نكت جاهزة، لكن يسعدني نقاشك"),
    ("وداعا", "إلى اللقاء، تواصل معي في أي وقت"),
    ("كيف الجو اليوم", "لا أملك بيانات عن الطقس الآن"),
]

PROVERBS = [
    ("الصبر مفتاح الفرج", "يقال هذا المثل للحث على الصبر، لأن الصبر غالبًا يؤدي إلى الراحة وحل المشاكل."),
    ("درهم وقاية خير من قنطار علاج", "يعني أن الوقاية من المشكلة أسهل وأرخص من علاجها بعد وقوعها."),
    ("من جد وجد ومن زرع حصد", "يعني أن من يجتهد ويعمل بجدية ينال ما يريد، تمامًا كمن يزرع فإنه يحصد."),
    ("العقل زينة", "يعني أن العقل والتفكير السليم هو أجمل صفة يمكن أن يتحلى بها الإنسان."),
    ("الوقت كالسيف إن لم تقطعه قطعك", "يحث على استغلال الوقت، لأن من لا يستفيد منه يضيع عليه."),
    ("خير الكلام ما قل ودل", "يعني أن الكلام الجيد هو القصير المفيد الذي يوضح المعنى بدون إطالة."),
    ("الجار قبل الدار", "يعني أن اختيار الجيران مهم قبل اختيار المنزل، لأهمية العلاقة بالجيران."),
    ("كل صعب يهون مع الوقت", "يعني أن أي مشكلة أو صعوبة تصبح أسهل بمرور الزمن والتعود عليها."),
    ("العلم في الصغر كالنقش في الحجر", "يعني أن التعلم في سن صغيرة يبقى راسخًا في الذهن مثل النقش الثابت في الحجر."),
    ("من شب على شيء شاب عليه", "يعني أن العادات التي يتعلمها الإنسان في صغره تبقى معه حتى كبره."),
    ("إن غدًا لناظره قريب", "يعني أن المستقبل القريب سيوضح الأمور ويكشف الحقائق."),
    ("رب ضارة نافعة", "يعني أن بعض الأمور التي تبدو ضارة قد تحمل في داخلها فائدة لاحقة."),
    ("اتق شر من أحسنت إليه", "تحذير من أن بعض من نحسن إليهم قد يردون الإحسان بالأذى."),
    ("الطيور على أشكالها تقع", "يعني أن الأشخاص المتشابهين في الصفات يجتمعون مع بعضهم."),
    ("ما حك جلدك إلا ظفرك", "يعني أن الإنسان أحرص الناس على نفسه ومصلحته."),
    ("خير الأمور أوسطها", "يحث على الاعتدال وتجنب التطرف في الأمور."),
    ("لا يلدغ المؤمن من جحر مرتين", "يعني أن العاقل لا يقع في نفس الخطأ مرتين."),
    ("يد واحدة لا تصفق", "يعني أن التعاون بين أكثر من شخص ضروري لإنجاز الأمور."),
    ("الاتحاد قوة", "يعني أن تعاون الناس وتكاتفهم يجعلهم أقوى من تفرقهم."),
    ("لكل داء دواء", "يعني أن لكل مشكلة حلًا، وإن صعب إيجاده في البداية."),
]

PROVERB_TEMPLATES = [
    "ما معنى المثل: {proverb}؟", "اشرح لي مثل: {proverb}",
    "ايش يقصد بالمثل: {proverb}؟", "وضح لي مثل: {proverb}",
    "ما الحكمة من المثل: {proverb}؟",
]

INTRO_TEMPLATES = [
    "ما هو {title}؟", "عرفني عن {title}", "اعطني معلومة عن {title}",
    "ايش تعرف عن {title}؟", "اشرح لي {title} بشكل مبسط", "وضح لي معنى {title}",
]

MORE_TEMPLATES = [
    "أعطني معلومة إضافية عن {title}", "ايش تعرف أكثر عن {title}؟",
    "زدني معلومات عن {title}", "تابع الحديث عن {title}",
    "هل لديك تفاصيل أخرى عن {title}؟",
]


def load_profile(profile_path):
    if not os.path.exists(profile_path):
        with open(profile_path, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_PROFILE, f, ensure_ascii=False, indent=2)
        print(f"📝 تم إنشاء {profile_path} بمعلومات افتراضية. عدّله بمعلوماتك ثم أعد التشغيل.")
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)
    for key, value in DEFAULT_PROFILE.items():
        profile.setdefault(key, value)
    return profile


def personal_qas(profile):
    pairs = []
    name_q = ["ما اسمك؟", "من أنت؟", "عرفني بنفسك", "وش اسمك؟", "اخبرني عنك", "قدم نفسك بسرعة"]
    for q in name_q:
        pairs.append((q, f"اسمي {profile['name']}، {profile['bio']}."))

    role_q = ["ما تخصصك؟", "ايش شغلك؟", "بماذا تعمل؟", "ما هو دورك الوظيفي؟", "وش مجال عملك؟"]
    for q in role_q:
        pairs.append((q, f"أنا {profile['role']}."))

    skills_q = ["ما هي مهاراتك؟", "ايش تعرف تسوي؟", "اذكر مهاراتك التقنية",
                "بماذا تتقن العمل؟", "وش لغات البرمجة اللي تعرفها؟"]
    for q in skills_q:
        skills = profile["skills"][:]
        random.shuffle(skills)
        pairs.append((q, "أعمل بـ " + "، ".join(skills) + "."))

    proj_q = ["احكي لي عن مشروع قمت به", "ما هي مشاريعك؟", "اعطني مثال على مشروع عملته", "وش اشهر مشروع سويته؟"]
    for q in proj_q:
        p = random.choice(profile["projects"])
        pairs.append((q, f"من مشاريعي: {p['name']} - {p['desc']}."))

    exp_q = ["ما هي خبرتك العملية؟", "وين عملت قبل؟", "احكي عن خبرتك"]
    for q in exp_q:
        e = random.choice(profile["experience"])
        pairs.append((q, f"عملت كـ {e['role']} في {e['place']} لمدة {e['years']}."))

    edu_q = ["ما هو تخصصك الدراسي؟", "وين درست؟", "احكي عن تعليمك"]
    for q in edu_q:
        pairs.append((q, profile["education"] + "."))

    contact_q = ["كيف أتواصل معك؟", "هل لديك بريد إلكتروني؟", "وش طريقة التواصل معك؟"]
    for q in contact_q:
        pairs.append((q, profile["contact"] + "."))

    hobbies_q = ["ما هي هواياتك؟", "بماذا تستمتع في وقت فراغك؟", "ايش تسوي وقت الفراغ؟", "ما هي اهتماماتك؟"]
    for q in hobbies_q:
        hobbies = profile["hobbies"][:]
        random.shuffle(hobbies)
        pairs.append((q, "أستمتع بـ " + "، ".join(hobbies) + "."))

    tool_q = ["ما هي أداتك المفضلة في البرمجة؟", "وش المحرر اللي تستخدمه؟", "ايش بيئة العمل المفضلة لك؟"]
    for q in tool_q:
        pairs.append((q, f"أفضّل استخدام {profile['favorite_tool']}."))

    goals_q = ["ما هي أهدافك المستقبلية؟", "ايش تطمح تحققه؟", "وين تشوف نفسك بالمستقبل؟"]
    for q in goals_q:
        pairs.append((q, profile["goals"] + "."))

    fun_q = ["اعطني معلومة طريفة عنك", "هل لديك معلومة غريبة عن نفسك؟", "شيء لا يعرفه الكثيرون عنك؟"]
    for q in fun_q:
        pairs.append((q, profile["fun_fact"] + "."))

    pairs.extend(SMALL_TALK)
    return pairs


def load_json_set(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except (json.JSONDecodeError, OSError):
            return set()
    return set()


def save_json_set(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sorted(data), f, ensure_ascii=False)


def arabic_ratio(text):
    if not text:
        return 0.0
    return len(ARABIC_RE.findall(text)) / max(1, len(text))


def fetch_random_titles(n):
    params = {"action": "query", "format": "json", "list": "random", "rnnamespace": 0, "rnlimit": n}
    try:
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
        r.raise_for_status()
        return [item["title"] for item in r.json()["query"]["random"]]
    except (requests.RequestException, KeyError, ValueError):
        return []


def fetch_extracts_batch(titles):
    if not titles:
        return {}
    payload = {
        "action": "query", "format": "json", "titles": "|".join(titles),
        "prop": "extracts", "explaintext": 1, "exsectionformat": "plain",
    }
    try:
        r = requests.post(WIKI_API, data=payload, headers=HEADERS, timeout=25)
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        return {p["title"]: p.get("extract", "") or "" for p in pages.values() if p.get("title")}
    except (requests.RequestException, ValueError):
        return {}


def split_paragraphs(extract):
    out = []
    for p in extract.split("\n"):
        p = p.strip()
        if not p or p.startswith("=="):
            continue
        if len(p) < MIN_PARAGRAPH_LEN:
            continue
        out.append(p)
    return out


def first_sentences(text, max_sentences=MAX_SENTENCES, max_words=MAX_ANSWER_WORDS):
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()] or [text]
    out, word_count = [], 0
    for s in sentences[:max_sentences]:
        w = len(s.split())
        if out and word_count + w > max_words:
            break
        out.append(s)
        word_count += w
        if word_count >= max_words:
            break
    if not out:
        out = [" ".join(text.split()[:max_words])]
    result = " ".join(out)
    if not result.endswith((".", "؟", "!")):
        result += "."
    return result


def wiki_worker(target_count, seen_titles, seen_hashes, out_f, lock, progress, stop_event):
    consecutive_failures = 0
    while not stop_event.is_set():
        with lock:
            if progress[0] >= target_count:
                stop_event.set()
                return

        titles = fetch_random_titles(BATCH_SIZE)
        if not titles:
            consecutive_failures += 1
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                stop_event.set()
                return
            time.sleep(0.5)
            continue
        consecutive_failures = 0

        with lock:
            candidates = [t for t in titles if t not in seen_titles and not t.startswith("قائمة")]
            for t in candidates:
                seen_titles.add(t)
        if not candidates:
            continue

        extracts = fetch_extracts_batch(candidates)
        for title, extract in extracts.items():
            if stop_event.is_set():
                return
            if not extract or arabic_ratio(extract) < MIN_ARABIC_RATIO:
                continue

            for i, para in enumerate(split_paragraphs(extract)[:MAX_PARAGRAPHS_PER_PAGE]):
                if arabic_ratio(para) < MIN_ARABIC_RATIO:
                    continue
                h = hashlib.md5(para.encode("utf-8")).hexdigest()
                with lock:
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    if progress[0] >= target_count:
                        stop_event.set()
                        return

                answer = first_sentences(para)
                template = random.choice(INTRO_TEMPLATES if i == 0 else MORE_TEMPLATES)
                question = template.format(title=title)
                line = clean_text(f"[USER] {question} [BOT] {answer}")

                with lock:
                    if progress[0] >= target_count:
                        stop_event.set()
                        return
                    out_f.write(line + "\n")
                    out_f.flush()
                    progress[0] += 1
                    if progress[0] % 50 == 0:
                        print(f"   [ويكيبيديا] ... {progress[0]}/{target_count}")


def generate_all(output_dir, target, profile_path, seen_titles_path, seen_hashes_path,
                  max_workers=MAX_WORKERS):
    profile = load_profile(profile_path)
    seen_titles = load_json_set(seen_titles_path)
    seen_hashes = load_json_set(seen_hashes_path)

    personal_count = int(target * PERSONAL_RATIO)
    proverb_count = int(target * PROVERB_RATIO)
    wiki_count = max(0, target - personal_count - proverb_count)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "main_data.txt")

    offline_pairs = []
    while len(offline_pairs) < personal_count:
        for q, a in personal_qas(profile):
            offline_pairs.append((q, a))
            if len(offline_pairs) >= personal_count:
                break

    proverb_target = len(offline_pairs) + proverb_count
    while len(offline_pairs) < proverb_target:
        proverb, meaning = random.choice(PROVERBS)
        template = random.choice(PROVERB_TEMPLATES)
        offline_pairs.append((template.format(proverb=proverb), meaning))

    random.shuffle(offline_pairs)

    written_offline = 0
    progress = [0]
    elapsed = 0.0

    with open(output_path, "a", encoding="utf-8") as f:
        for q, a in offline_pairs:
            f.write(clean_text(f"[USER] {q} [BOT] {a}") + "\n")
            written_offline += 1
        f.flush()

        print(f"🔎 جلب حتى {wiki_count} محادثة من ويكيبيديا العربية "
              f"({max_workers} اتصالات متوازية، {BATCH_SIZE} مقالة/طلب)...")

        lock = threading.Lock()
        stop_event = threading.Event()
        threads = [
            threading.Thread(target=wiki_worker,
                              args=(wiki_count, seen_titles, seen_hashes, f, lock, progress, stop_event))
            for _ in range(max_workers)
        ]
        start = time.time()
        for t in threads:
            t.start()
        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            print("\n⏹️ تم إيقاف التوليد يدويًا، سيتم حفظ ما تم جلبه حتى الآن.")
            stop_event.set()
            for t in threads:
                t.join()
        elapsed = time.time() - start

    save_json_set(seen_titles_path, seen_titles)
    save_json_set(seen_hashes_path, seen_hashes)

    written_wiki = progress[0]
    print(f"📦 تمت إضافة {written_offline + written_wiki} محادثة جديدة إلى {output_path}")
    print(f"   - شخصية/أمثال (محلي): {written_offline} | ويكيبيديا: {written_wiki}")
    print(f"   - وقت جلب ويكيبيديا: {elapsed:.1f} ثانية")
    print(f"   - مقالات مسجَّلة سابقًا: {len(seen_titles):,} | فقرات مسجَّلة سابقًا: {len(seen_hashes):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="مولد بيانات تدريب عربية نقية")
    parser.add_argument("--output", default="data")
    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument("--profile", default="profile.json")
    parser.add_argument("--seen-titles", default="data/seen_titles.json")
    parser.add_argument("--seen-hashes", default="data/seen_paragraphs.json")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()

    generate_all(args.output, args.target, args.profile, args.seen_titles, args.seen_hashes, args.workers)
