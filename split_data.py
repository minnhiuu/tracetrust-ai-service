"""
TraceTrust AI - Dataset Splitter Utility
Script tự động chia dữ liệu từ thư mục thô (raw_images) thành 80% Train và 20% Validation.

Cách dùng:
1. Tạo thư mục: raw_data/
   ├── FRESH/       (chứa toàn bộ ảnh thịt tươi của bạn)
   ├── HALF_FRESH/  (chứa toàn bộ ảnh thịt ôi vừa của bạn)
   └── SPOILED/     (chứa toàn bộ ảnh thịt hỏng của bạn)
2. Chạy lệnh:
   python split_data.py --ratio 0.8
"""
import argparse
import random
import shutil
from pathlib import Path

from config import settings

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

def split_dataset(raw_dir: Path, ratio: float = 0.8):
    if not raw_dir.exists():
        print(f"[!] Thư mục '{raw_dir}' chưa tồn tại.")
        print(f"    Hãy tạo thư mục '{raw_dir}' và bỏ các thư mục FRESH, HALF_FRESH, SPOILED vào đó.")
        return

    train_base = settings.DATASET_DIR / "train"
    val_base = settings.DATASET_DIR / "val"

    total_train = 0
    total_val = 0

    for cls_name in settings.DEFAULT_CLASSES:
        cls_raw_dir = raw_dir / cls_name
        if not cls_raw_dir.exists():
            print(f"[!] Cảnh báo: Không tìm thấy thư mục {cls_raw_dir}")
            continue

        images = [f for f in cls_raw_dir.iterdir() if f.suffix.lower() in VALID_EXTENSIONS]
        if not images:
            print(f"[!] Thư mục {cls_raw_dir} không có file ảnh hợp lệ.")
            continue

        random.seed(42)
        random.shuffle(images)

        split_idx = int(len(images) * ratio)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        # Tạo thư mục đích
        out_train = train_base / cls_name
        out_val = val_base / cls_name
        out_train.mkdir(parents=True, exist_ok=True)
        out_val.mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            shutil.copy2(img, out_train / img.name)
            total_train += 1

        for img in val_imgs:
            shutil.copy2(img, out_val / img.name)
            total_val += 1

        print(f"[*] Lớp {cls_name:10s}: Tổng {len(images)} ảnh -> Train: {len(train_imgs)}, Val: {len(val_imgs)}")

    print("=" * 60)
    print(f"[✓] Đã phân chia hoàn tất: {total_train} ảnh Train, {total_val} ảnh Val.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chia dữ liệu Train/Val cho TraceTrust AI")
    parser.add_argument("--raw_dir", type=str, default="raw_data", help="Đường dẫn thư mục ảnh thô")
    parser.add_argument("--ratio", type=float, default=0.8, help="Tỉ lệ tập train (mặc định 0.8 = 80%)")
    args = parser.parse_args()

    split_dataset(Path(args.raw_dir), ratio=args.ratio)
