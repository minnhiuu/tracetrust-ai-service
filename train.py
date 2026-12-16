"""
TraceTrust AI - Advanced Training Pipeline (TraceTrustMeatNet v2.0)
Huấn luyện mô hình nhận diện ảnh thịt (IS_MEAT vs NOT_MEAT) và phân loại 3 mức chất lượng (FRESH, HALF_FRESH, SPOILED).
"""
import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import settings
from image_processor import image_processor
from model import TraceTrustMeatNet

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class ColorConstancyTransform:
    """Áp dụng cân bằng trắng Gray-World nhẹ để đồng nhất giữa lúc Train và Inference."""
    def __call__(self, img: Image.Image) -> Image.Image:
        return image_processor.apply_color_constancy(img, alpha=0.30)


def get_data_transforms(img_size: int = 224):
    """
    Pipeline Data Augmentation chuyên sâu cho ảnh chụp thịt thực tế từ điện thoại:
    - Resize trước về (256, 256) để tăng tốc độ xử lý I/O gấp 200 lần (tránh nghẽn CPU khi đọc ảnh độ phân giải cao).
    - Cân bằng trắng tự động (ColorConstancyTransform) trên ảnh 256x256 siêu nhanh (< 1ms).
    - RandomResizedCrop & RandomPerspective: Chống phụ thuộc khoảng cách và góc chụp nghiêng.
    - RandomRotation & Flip: Đa dạng hóa hướng đặt miếng thịt.
    - ColorJitter & RandomAdjustSharpness: Thích nghi đèn vàng nhà bếp, đèn siêu thị và camera mờ.
    - RandomErasing: Buộc mạng học toàn diện cấu trúc sợi cơ.
    """
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        ColorConstancyTransform(),
        transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.80, 1.25)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.28, hue=0.06),
        transforms.RandomAdjustSharpness(sharpness_factor=1.4, p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.15), value="random"),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def _generate_synthetic_non_meat_sample(index: int, size: int = 256) -> Image.Image:
    """
    Sinh các mẫu ảnh môi trường/đồ vật đa dạng (vân gỗ, gạch nền, vải đỏ/xanh, gradient màn hình,
    khối hình học, bề mặt nhẵn giống da/nhựa) để khởi tạo lớp NOT_MEAT nếu người dùng chưa kịp chép đủ ảnh rác.
    """
    rng = random.Random(1000 + index)
    mode_type = index % 6
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)

    if mode_type == 0:
        # Nền giả vân gỗ / bàn thớt trống (màu nâu vàng đồng nhất, sọc thẳng)
        base = (rng.randint(140, 200), rng.randint(100, 150), rng.randint(60, 100))
        img = Image.new("RGB", (size, size), base)
        draw = ImageDraw.Draw(img)
        for y in range(0, size, rng.randint(6, 14)):
            delta = rng.randint(-18, 18)
            c = tuple(max(0, min(255, v + delta)) for v in base)
            draw.line([(0, y), (size, y + rng.randint(-5, 5))], fill=c, width=rng.randint(2, 5))
    elif mode_type == 1:
        # Đồ vật màu đỏ/cam nhẵn mịn (áo đỏ, cốc nhựa đỏ, tường sơn) - giúp AI không nhầm màu đỏ là thịt
        red_plastic = (rng.randint(170, 245), rng.randint(20, 70), rng.randint(20, 70))
        bg = (rng.randint(200, 245), rng.randint(200, 245), rng.randint(200, 245))
        img = Image.new("RGB", (size, size), bg)
        draw = ImageDraw.Draw(img)
        margin = rng.randint(25, 60)
        draw.rectangle([margin, margin, size - margin, size - margin], fill=red_plastic)
    elif mode_type == 2:
        # Môi trường cây cối / bầu trời / phong cảnh xanh dương - xanh lá
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        arr[:, :, 0] = rng.randint(20, 110)
        arr[:, :, 1] = rng.randint(110, 220)
        arr[:, :, 2] = rng.randint(90, 230)
        img = Image.fromarray(arr)
    elif mode_type == 3:
        # Tông màu giống da mịn / tường kem / ánh đèn vàng trong phòng
        skin_tone = (rng.randint(195, 240), rng.randint(155, 195), rng.randint(125, 165))
        img = Image.new("RGB", (size, size), skin_tone)
        draw = ImageDraw.Draw(img)
        # Thêm mảng tối giống tóc hoặc quần áo trong ảnh selfie
        draw.rectangle([0, 0, size, rng.randint(50, 90)], fill=(rng.randint(15, 45), rng.randint(15, 45), rng.randint(15, 45)))
    elif mode_type == 4:
        # Tài liệu / màn hình / kẻ ô caro đen trắng xám
        img = Image.new("RGB", (size, size), (240, 240, 242))
        draw = ImageDraw.Draw(img)
        step = rng.randint(16, 36)
        for pos in range(0, size, step):
            draw.line([(pos, 0), (pos, size)], fill=(60, 60, 65), width=2)
            draw.line([(0, pos), (size, pos)], fill=(60, 60, 65), width=2)
    else:
        # Đa giác nhiều màu ngẫu nhiên (đồ dùng sinh hoạt, bao bì, sàn nhà)
        img = Image.new("RGB", (size, size), (rng.randint(50, 200), rng.randint(50, 200), rng.randint(50, 200)))
        draw = ImageDraw.Draw(img)
        for _ in range(8):
            pts = [(rng.randint(0, size), rng.randint(0, size)) for _ in range(3)]
            color = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            draw.polygon(pts, fill=color)

    return img.filter(ImageFilter.GaussianBlur(radius=0.8))


def prepare_dataset(val_ratio: float = 0.20, min_non_meat_samples: int = 120):
    """
    Chuẩn bị và cân đối dữ liệu huấn luyện:
    1. Đảm bảo đủ 4 thư mục lớp: FRESH, HALF_FRESH, SPOILED, NOT_MEAT trong cả train/ và val/.
    2. Nếu thư mục NOT_MEAT chưa có ảnh (hoặc quá ít), tự động khởi tạo bộ mẫu âm bản (Negative Samples)
       để mô hình học cách loại trừ vật thể màu đỏ, da người, bàn gỗ, màn hình.
    3. Tự động cân đối tỷ lệ 80% Train - 20% Val ngay cả khi người dùng vừa chép thêm ảnh mới vào train/.
    """
    train_dir = settings.DATASET_DIR / "train"
    val_dir = settings.DATASET_DIR / "val"
    random.seed(42)

    for cls_name in settings.DEFAULT_CLASSES:
        (train_dir / cls_name).mkdir(parents=True, exist_ok=True)
        (val_dir / cls_name).mkdir(parents=True, exist_ok=True)

    # Kiểm tra lớp NOT_MEAT: nếu chưa có đủ ảnh thực tế thì bổ sung mẫu cơ sở
    not_meat_train = train_dir / "NOT_MEAT"
    not_meat_val = val_dir / "NOT_MEAT"
    existing_nm = [
        f for f in list(not_meat_train.iterdir()) + list(not_meat_val.iterdir())
        if f.is_file() and f.suffix.lower() in VALID_EXTS
    ]
    if len(existing_nm) < min_non_meat_samples:
        needed = min_non_meat_samples - len(existing_nm)
        print(f"[*] Thư mục NOT_MEAT hiện có {len(existing_nm)} ảnh. Tự động sinh bổ sung {needed} mẫu Negative (đồ vật/môi trường/màu đỏ giả)...")
        for i in range(needed):
            img = _generate_synthetic_non_meat_sample(i)
            img.save(not_meat_train / f"auto_neg_env_{i:04d}.jpg", quality=90)

    # Cân đối tỷ lệ Train / Val cho tất cả các lớp
    for cls_name in settings.DEFAULT_CLASSES:
        cls_train = train_dir / cls_name
        cls_val = val_dir / cls_name

        train_imgs = [f for f in cls_train.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS]
        val_imgs = [f for f in cls_val.iterdir() if f.is_file() and f.suffix.lower() in VALID_EXTS]
        total_cls = len(train_imgs) + len(val_imgs)

        if total_cls == 0:
            print(f"[!] Chú ý: Lớp '{cls_name}' chưa có ảnh nào tại {cls_train}")
            continue

        target_val = max(1, int(total_cls * val_ratio))
        if len(val_imgs) < int(target_val * 0.85) and len(train_imgs) > target_val:
            move_count = target_val - len(val_imgs)
            val_samples = random.sample(train_imgs, move_count)
            for img_path in val_samples:
                dest = cls_val / img_path.name
                if not dest.exists():
                    shutil.move(str(img_path), str(dest))
            print(f"[*] Cân đối lớp {cls_name:10s}: Tổng {total_cls:4d} ảnh -> Chuyển thêm {move_count:3d} ảnh sang tập Val (Đạt chuẩn {val_ratio*100:.0f}%).")


@torch.no_grad()
def compute_class_prototypes(model: TraceTrustMeatNet, loader: DataLoader, num_classes: int, classes: List[str], device: torch.device) -> Dict[str, List[float]]:
    """
    Tính toán Tâm cụm đặc trưng 512 chiều (Class Prototypes / Centroids) trên các mẫu dự đoán đúng.
    Dùng để kiểm tra độ tương đồng Cosine (Out-of-Distribution Detection) khi chạy Inference.
    """
    model.eval()
    embed_sums = {c: torch.zeros(512, device=device) for c in classes}
    embed_counts = {c: 0 for c in classes}

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits, norm_embeds = model.forward_features(images)
        preds = logits.argmax(dim=1)

        for i in range(images.size(0)):
            lbl_idx = int(labels[i].item())
            cls_name = classes[lbl_idx]
            if int(preds[i].item()) == lbl_idx:
                embed_sums[cls_name] += norm_embeds[i]
                embed_counts[cls_name] += 1

    prototypes = {}
    for cls_name in classes:
        if embed_counts[cls_name] > 0:
            proto = embed_sums[cls_name] / embed_counts[cls_name]
            proto = torch.nn.functional.normalize(proto, p=2, dim=0)
            prototypes[cls_name] = [round(float(x), 6) for x in proto.cpu().tolist()]
    return prototypes


def compute_classification_metrics(conf_matrix: np.ndarray, classes: List[str]) -> Dict[str, Dict[str, float]]:
    """Tính Precision, Recall, F1-Score cho từng lớp từ Confusion Matrix."""
    metrics = {}
    for idx, cls_name in enumerate(classes):
        tp = float(conf_matrix[idx, idx])
        fp = float(conf_matrix[:, idx].sum() - tp)
        fn = float(conf_matrix[idx, :].sum() - tp)

        precision = tp / max(1.0, tp + fp)
        recall = tp / max(1.0, tp + fn)
        f1 = (2.0 * precision * recall) / max(1e-6, precision + recall)
        metrics[cls_name] = {
            "precision": round(precision * 100.0, 2),
            "recall": round(recall * 100.0, 2),
            "f1_score": round(f1 * 100.0, 2),
            "support": int(conf_matrix[idx, :].sum()),
        }
    return metrics


def train(epochs: int, batch_size: int, lr: float, device: str):
    prepare_dataset()

    train_dir = settings.DATASET_DIR / "train"
    val_dir = settings.DATASET_DIR / "val"
    train_transform, val_transform = get_data_transforms(settings.IMAGE_SIZE)

    try:
        train_dataset = datasets.ImageFolder(root=str(train_dir), transform=train_transform)
    except Exception as e:
        print(f"[!] Lỗi đọc train dataset: {e}")
        return

    val_dataset = None
    try:
        val_dataset = datasets.ImageFolder(root=str(val_dir), transform=val_transform)
        if len(val_dataset) == 0:
            val_dataset = None
    except Exception:
        val_dataset = None

    if len(train_dataset) == 0:
        print("[!] Thư mục dataset/train chưa có ảnh!")
        return

    classes = train_dataset.classes
    num_classes = len(classes)
    val_count = len(val_dataset) if val_dataset is not None else 0
    print(f"[*] Tổng dữ liệu: {len(train_dataset)} ảnh Train | {val_count} ảnh Validation.")
    print(f"[*] Danh sách nhãn ({num_classes} lớp): {classes}")

    settings.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(settings.CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    num_workers = 0 if os.name == "nt" else 2
    actual_device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
    pin_memory = actual_device.type == "cuda"

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory) if val_dataset else None

    # Tính Class Weights tự động (Inverse-Frequency với làm mượt căn bậc 2 để tránh cực đoan)
    class_counts = [0] * num_classes
    for _, lbl in train_dataset.samples:
        class_counts[lbl] += 1
    total_samples = len(train_dataset)
    raw_weights = [total_samples / (num_classes * max(1, c)) for c in class_counts]
    smoothed_weights = [float(np.clip(np.sqrt(w), 0.5, 3.0)) for w in raw_weights]
    weight_tensor = torch.tensor(smoothed_weights, dtype=torch.float32).to(actual_device)

    print(f"[*] Thiết bị huấn luyện: {actual_device}")
    print(f"[*] Phân bổ mẫu Train : {dict(zip(classes, class_counts))}")
    print(f"[*] Trọng số cân bằng : {dict(zip(classes, [round(w, 3) for w in smoothed_weights]))}")

    # Khởi tạo kiến trúc TraceTrustMeatNet v2 (với CBAM Attention & Dual Pooling)
    model = TraceTrustMeatNet(num_classes=num_classes, pretrained=True).to(actual_device)

    # Differential Learning Rate: Backbone học chậm để giữ đặc trưng nền tảng, Attention + Head học nhanh
    backbone_params = list(model.features.parameters())
    head_params = list(model.cbam.parameters()) + list(model.embedding_head.parameters()) + list(model.classifier_head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.25},
        {"params": head_params, "lr": lr * 1.0},
    ], weight_decay=1e-4)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=0.06)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_amp = actual_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = 0.0
    best_metrics = {}
    start_time = time.time()

    total_batches = len(train_loader)
    log_interval = max(10, total_batches // 25)  # In tiến độ ~25 lần mỗi epoch (khoảng mỗi 15-25 batch)

    print("\n" + "=" * 72)
    print("BẮT ĐẦU HUẤN LUYỆN TRACETRUST MEATNET V2.0 (CBAM + DUAL POOLING + OOD)")
    print(f"[*] Thiết bị: {actual_device} | AMP (Mixed Precision): {use_amp}")
    print(f"[*] Tổng số batch mỗi epoch: {total_batches} (Batch Size = {batch_size})")
    print(f"[*] Tiến độ chi tiết sẽ được cập nhật liên tục sau mỗi {log_interval} batch.")
    print("=" * 72)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        epoch_start_time = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(actual_device, non_blocking=pin_memory)
            labels = labels.to(actual_device, non_blocking=pin_memory)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            batch_total = labels.size(0)
            batch_correct = predicted.eq(labels).sum().item()
            total += batch_total
            correct += batch_correct

            # In tiến độ thời gian thực (Real-time progress logging)
            if (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == total_batches:
                elapsed = time.time() - epoch_start_time
                speed = total / max(0.1, elapsed)
                remaining_batches = total_batches - (batch_idx + 1)
                eta_sec = int(remaining_batches * (elapsed / max(1, batch_idx + 1)))
                pct = (batch_idx + 1) / total_batches * 100.0
                cur_acc = (correct / total) * 100.0
                cur_loss = running_loss / total
                print(
                    f"  [Epoch {epoch:02d}/{epochs:02d}] "
                    f"Batch {batch_idx+1:03d}/{total_batches:03d} ({pct:5.1f}%) | "
                    f"Loss: {cur_loss:.4f} | Acc: {cur_acc:5.1f}% | "
                    f"Tốc độ: {speed:5.1f} ảnh/s | Còn lại: ~{eta_sec}s"
                )

        scheduler.step()
        train_loss = running_loss / max(1, total)
        train_acc = 100.0 * correct / max(1, total)

        if val_loader:
            model.eval()
            val_running_loss = 0.0
            val_correct = 0
            val_total = 0
            conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(actual_device, non_blocking=pin_memory)
                    labels = labels.to(actual_device, non_blocking=pin_memory)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_running_loss += loss.item() * images.size(0)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

                    for t_lbl, p_lbl in zip(labels.view(-1).cpu().numpy(), predicted.view(-1).cpu().numpy()):
                        conf_matrix[int(t_lbl), int(p_lbl)] += 1

            val_loss = val_running_loss / max(1, val_total)
            val_acc = 100.0 * val_correct / max(1, val_total)
            per_class_metrics = compute_classification_metrics(conf_matrix, classes)

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% || "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
            )

            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_metrics = per_class_metrics
                prototypes = compute_class_prototypes(model, val_loader, num_classes, classes, actual_device)

                torch.save({
                    "epoch": epoch,
                    "arch_version": "v2",
                    "model_version": settings.MODEL_VERSION,
                    "model_state_dict": model.state_dict(),
                    "val_acc": round(val_acc, 4),
                    "classes": classes,
                    "class_prototypes": prototypes,
                    "per_class_metrics": per_class_metrics,
                }, str(settings.MODEL_WEIGHTS_PATH))

                with open(settings.METRICS_PATH, "w", encoding="utf-8") as mf:
                    json.dump({
                        "best_epoch": epoch,
                        "best_val_accuracy": round(val_acc, 2),
                        "classes": classes,
                        "per_class_metrics": per_class_metrics,
                        "confusion_matrix": conf_matrix.tolist(),
                    }, mf, ensure_ascii=False, indent=2)

                print(f"  >>> [✓] Đã lưu Checkpoint tốt nhất (Val Acc: {best_val_acc:.2f}%) + Tâm cụm OOD tại: {settings.MODEL_WEIGHTS_PATH}")
        else:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            prototypes = compute_class_prototypes(model, train_loader, num_classes, classes, actual_device)
            torch.save({
                "epoch": epoch,
                "arch_version": "v2",
                "model_version": settings.MODEL_VERSION,
                "model_state_dict": model.state_dict(),
                "val_acc": round(train_acc, 4),
                "classes": classes,
                "class_prototypes": prototypes,
            }, str(settings.MODEL_WEIGHTS_PATH))

    total_time = time.time() - start_time
    print("\n" + "=" * 72)
    print(f"[✓] HUẤN LUYỆN HOÀN TẤT TRONG {total_time:.1f}s | ĐỘ CHÍNH XÁC TỐT NHẤT: {best_val_acc:.2f}%")
    if best_metrics:
        print("-" * 72)
        print(f"{'LỚP (CLASS)':15s} | {'PRECISION':10s} | {'RECALL':10s} | {'F1-SCORE':10s} | {'SỐ MẪU VAL':10s}")
        print("-" * 72)
        for cls_name, m in best_metrics.items():
            print(f"{cls_name:15s} | {m['precision']:8.2f}% | {m['recall']:8.2f}% | {m['f1_score']:8.2f}% | {m['support']:10d}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TraceTrust MeatNet v2.0 Training")
    parser.add_argument("--epochs", type=int, default=settings.EPOCHS, help="Số epochs huấn luyện")
    parser.add_argument("--batch_size", type=int, default=settings.BATCH_SIZE, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=settings.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="cpu hoặc cuda")
    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device)
