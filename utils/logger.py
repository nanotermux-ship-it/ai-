import os
import datetime


class TrainingLogger:
    """مُسجِّل بسيط يطبع في الطرفية ويحفظ نسخة في ملف نصي."""

    def __init__(self, log_dir="logs", filename="train.log"):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, filename)

    def _write(self, level, message):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {level}: {message}"
        print(line)
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass  # لا نوقف التدريب إن فشل الكتابة للسجل

    def info(self, message):
        self._write("INFO", message)

    def warning(self, message):
        self._write("WARN", message)
