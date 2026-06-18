#!/usr/bin/env bash
# تشغيل خط الأنابيب الكامل: جلب بيانات -> تدريب -> محادثة تفاعلية
set -e

TARGET="${1:-1000}"

echo "=== 1) جلب بيانات تدريب (الهدف: $TARGET محادثة) ==="
python3 dataset_tools/scraper.py --output data --target "$TARGET"

echo ""
echo "=== 2) إحصائيات البيانات وحجم القاموس المقترح ==="
python3 scripts/stats.py --config configs/config.yaml

echo ""
echo "=== 3) التدريب ==="
python3 scripts/train.py --config configs/config.yaml

echo ""
echo "=== 4) المحادثة التفاعلية ==="
python3 scripts/inference.py --config configs/config.yaml
