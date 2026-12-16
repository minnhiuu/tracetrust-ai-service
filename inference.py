"""
TraceTrust AI - Hybrid Multi-Stage Inference Engine (v2.0)
Quy trình thẩm định ảnh thịt 3 tầng chuyên sâu:
1. Tầng Tiền xử lý & Quang phổ Sinh học (Color Constancy, CIE LAB a*/L*, HSV, Muscle Fiber Texture).
2. Tầng Kiểm định Thịt vs Phi thực phẩm (3-Layer OOD & NOT_MEAT Gate: Bio-Spectral + 4-Class Neural + Prototype Cosine Similarity).
3. Tầng Đánh giá Chất lượng Thịt Đa góc nhìn (Multi-Crop TTA: FRESH / HALF_FRESH / SPOILED) & Đóng gói dữ liệu chuẩn Mobile UI.
"""
import io
import json
import logging
import time
from typing import Dict, Any, List, Optional

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torchvision import transforms

from config import settings
from image_processor import image_processor
from model import TraceTrustMeatNet, build_legacy_mobilenet_v2

logger = logging.getLogger("inference")


class MeatFreshnessPredictor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() and settings.DEVICE == "cuda" else "cpu")
        self.classes: List[str] = settings.DEFAULT_CLASSES
        self.model: Optional[torch.nn.Module] = None
        self.arch_version: str = "v2"
        self.is_custom_weights_loaded: bool = False
        self.class_prototypes: Dict[str, torch.Tensor] = {}

        self.transform = transforms.Compose([
            transforms.Resize((settings.IMAGE_SIZE, settings.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.load_model()

    def load_model(self):
        """Khởi tạo mô hình và tự động nhận diện phiên bản trọng số (v2 CBAM hoặc v1 Legacy)."""
        if settings.CLASSES_PATH.exists():
            try:
                with open(settings.CLASSES_PATH, "r", encoding="utf-8") as f:
                    loaded_classes = json.load(f)
                if isinstance(loaded_classes, list) and len(loaded_classes) >= 3:
                    self.classes = loaded_classes
                logger.info(f"Loaded classes from {settings.CLASSES_PATH}: {self.classes}")
            except Exception as e:
                logger.warning(f"Could not load classes.json: {e}")

        if settings.MODEL_WEIGHTS_PATH.exists():
            try:
                checkpoint = torch.load(str(settings.MODEL_WEIGHTS_PATH), map_location=self.device)
                state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

                # Lấy danh sách classes lưu trong checkpoint nếu có
                if isinstance(checkpoint, dict) and "classes" in checkpoint and isinstance(checkpoint["classes"], list):
                    self.classes = checkpoint["classes"]

                num_classes = len(self.classes)
                # Tự động phát hiện kiến trúc v2 (có cbam / embedding_head) hay v1 (classifier.1.weight)
                is_v2_arch = any(k.startswith("cbam.") or k.startswith("embedding_head.") for k in state_dict.keys())

                if is_v2_arch:
                    self.arch_version = "v2"
                    self.model = TraceTrustMeatNet(num_classes=num_classes, pretrained=False)
                else:
                    self.arch_version = "v1"
                    # Kiểm tra số lớp đầu ra thực tế từ tensor cuối trong state_dict
                    if "classifier.5.weight" in state_dict:
                        ckpt_classes = state_dict["classifier.5.weight"].shape[0]
                        if ckpt_classes != num_classes:
                            self.classes = settings.QUALITY_CLASSES[:ckpt_classes]
                            num_classes = ckpt_classes
                    self.model = build_legacy_mobilenet_v2(num_classes=num_classes, pretrained=False)

                self.model.load_state_dict(state_dict, strict=True)
                self.is_custom_weights_loaded = True

                # Nạp tâm cụm đặc trưng (Class Prototypes) phục vụ OOD Detection nếu có
                if isinstance(checkpoint, dict) and "class_prototypes" in checkpoint:
                    for cls_name, vec in checkpoint["class_prototypes"].items():
                        tensor_vec = torch.tensor(vec, dtype=torch.float32, device=self.device)
                        self.class_prototypes[cls_name] = F.normalize(tensor_vec, p=2, dim=0)

                logger.info(
                    f"[✓] Đã nạp thành công weights ({self.arch_version}, classes={self.classes}) từ: {settings.MODEL_WEIGHTS_PATH}"
                )
            except Exception as e:
                logger.error(f"[!] Lỗi khi nạp weights từ {settings.MODEL_WEIGHTS_PATH}: {e}")
                self.arch_version = "v2"
                self.model = TraceTrustMeatNet(num_classes=len(self.classes), pretrained=True)
        else:
            logger.warning(
                f"[i] Chưa tìm thấy file weights ({settings.MODEL_WEIGHTS_PATH}). "
                "Khởi tạo TraceTrustMeatNet v2 Pretrained. Hãy chạy 'python train.py' sau khi chuẩn bị dữ liệu!"
            )
            self.arch_version = "v2"
            self.model = TraceTrustMeatNet(num_classes=len(self.classes), pretrained=True)

        self.model.to(self.device)
        self.model.eval()

    def _build_mobile_metadata(
        self,
        label: str,
        confidence: float,
        quality_scores: Dict[str, float],
        bio_stats: Dict[str, Any],
        rejection_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Tạo dữ liệu chuẩn hóa giàu thông tin cho ứng dụng Mobile & hệ thống truy xuất nguồn gốc TraceTrust.
        """
        img_quality = bio_stats.get("image_quality", "GOOD")

        if label == "NOT_MEAT":
            reason_detail = rejection_reason or (
                "Hệ thống không phát hiện thấy cấu trúc bó sợi cơ, vân mỡ hay sắc tố Myoglobin đặc trưng của thịt tươi sống."
            )
            if img_quality == "BLURRY":
                reason_detail = "Hình ảnh bị mờ nhòe hoặc mất nét, không thể nhận diện rõ bề mặt thớ thịt."
            elif img_quality == "LOW_LIGHT":
                reason_detail = "Hình ảnh quá tối hoặc thiếu sáng nghiêm trọng, không đủ điều kiện kiểm định."

            return {
                "is_meat": False,
                "quality_grade": "N/A",
                "freshness_score": 0.0,
                "status_color": "#6B7280",
                "summary_title": "Không phải ảnh thịt / Ảnh chưa đạt chuẩn",
                "tissue_condition": reason_detail,
                "safety_recommendation": "Không áp dụng đánh giá an toàn thực phẩm cho hình ảnh phi thực phẩm hoặc ảnh lỗi.",
                "storage_advice": "Vui lòng đặt miếng thịt dưới ánh sáng rõ, chụp cận cảnh thớ thịt (cách 15 - 25cm) trên nền thớt hoặc đĩa.",
                "visual_indicators": {
                    "image_quality": img_quality,
                    "color_status": "Không phát hiện sắc tố Myoglobin đặc trưng",
                    "texture_status": "Không nhận diện được cấu trúc sợi cơ",
                    "meat_coverage_pct": round(bio_stats.get("weighted_meat_ratio", 0.0) * 100.0, 1),
                    "cielab_redness_a": bio_stats.get("cielab_a_star", 0.0),
                },
            }

        # Tính điểm độ tươi thang 0 - 100 trực tiếp từ xác suất mô hình (phạt theo xác suất SPOILED)
        p_fresh = quality_scores.get("FRESH", 0.0)
        p_half = quality_scores.get("HALF_FRESH", 0.0)
        p_spoiled = quality_scores.get("SPOILED", 0.0)
        freshness_score = round(
            max(0.0, min(100.0, (100.0 * p_fresh + 50.0 * p_half) * (1.0 - p_spoiled))),
            1,
        )

        if label == "FRESH":
            return {
                "is_meat": True,
                "quality_grade": "A",
                "freshness_score": freshness_score,
                "status_color": "#10B981",
                "summary_title": "Thịt tươi đạt chuẩn (Hạng A)",
                "tissue_condition": (
                    "Sắc tố Oxymyoglobin đỏ hồng tự nhiên, các bó sợi cơ căng đều, "
                    "vân mỡ sáng trắng và bề mặt có độ đàn hồi tốt."
                ),
                "safety_recommendation": (
                    "Đạt tiêu chuẩn vệ sinh an toàn thực phẩm và chuỗi cung ứng lạnh VietGAP. "
                    "Không phát hiện dấu hiệu oxy hóa hay biến chất vi sinh."
                ),
                "storage_advice": (
                    "Đủ điều kiện đóng gói lưu thông, bảo quản mát ở 0°C - 4°C (sử dụng trong 2 - 3 ngày) "
                    "hoặc cấp đông sâu ở -18°C."
                ),
                "visual_indicators": {
                    "image_quality": img_quality,
                    "color_status": "Đỏ hồng tươi tự nhiên (Oxymyoglobin ổn định)",
                    "texture_status": "Thớ cơ săn chắc, bề mặt khô ráo, đàn hồi cao",
                    "meat_coverage_pct": round(bio_stats.get("weighted_meat_ratio", 0.0) * 100.0, 1),
                    "cielab_redness_a": bio_stats.get("cielab_a_star", 0.0),
                },
            }

        if label == "HALF_FRESH":
            return {
                "is_meat": True,
                "quality_grade": "B",
                "freshness_score": freshness_score,
                "status_color": "#F59E0B",
                "summary_title": "Thịt bắt đầu giảm độ tươi (Hạng B)",
                "tissue_condition": (
                    "Bề mặt thớ thịt xuất hiện vùng ngả màu nâu nhạt hoặc sẫm tái do phản ứng oxy hóa Metmyoglobin, "
                    "độ đàn hồi mô cơ giảm nhẹ."
                ),
                "safety_recommendation": (
                    "Thịt chưa bị phân hủy sâu nhưng đã qua thời gian bảo quản tối ưu, "
                    "vi khuẩn hiếu khí bề mặt bắt đầu phát triển."
                ),
                "storage_advice": (
                    "Khuyến nghị rửa sạch bằng nước muối loãng, gia nhiệt nấu chín kỹ (trên 75°C) "
                    "và sử dụng ngay trong ngày. Không nên tái cấp đông."
                ),
                "visual_indicators": {
                    "image_quality": img_quality,
                    "color_status": "Ngả màu nâu nhạt / sẫm tái (Oxy hóa Metmyoglobin)",
                    "texture_status": "Độ đàn hồi giảm, bề mặt hơi khô hoặc rỉ dịch nhẹ",
                    "meat_coverage_pct": round(bio_stats.get("weighted_meat_ratio", 0.0) * 100.0, 1),
                    "cielab_redness_a": bio_stats.get("cielab_a_star", 0.0),
                },
            }

        # SPOILED
        return {
            "is_meat": True,
            "quality_grade": "F",
            "freshness_score": freshness_score,
            "status_color": "#EF4444",
            "summary_title": "Thịt biến chất / Hư hỏng (Cảnh báo đỏ)",
            "tissue_condition": (
                "Cấu trúc sợi cơ thoái hóa nặng, đổi màu xám đen, xanh lục (Sulfmyoglobin) "
                "hoặc xuất hiện dịch nhớt/đốm nấm mốc do vi sinh vật phân hủy protein."
            ),
            "safety_recommendation": (
                "NGUY HIỂM - Mẫu thịt KHÔNG đạt tiêu chuẩn an toàn thực phẩm VietGAP. "
                "Có nguy cơ chứa độc tố vi khuẩn gây ngộ độc cấp tính."
            ),
            "storage_advice": (
                "Tuyệt đối KHÔNG chế biến hay tiêu thụ. Cần loại bỏ và tiêu hủy đúng quy trình vệ sinh dịch tễ."
            ),
            "visual_indicators": {
                "image_quality": img_quality,
                "color_status": "Biến màu sẫm xám, nâu đen hoặc mốc xanh",
                "texture_status": "Mô cơ nhão, rữa hoặc có lớp màng nhớt bề mặt",
                "meat_coverage_pct": round(bio_stats.get("weighted_meat_ratio", 0.0) * 100.0, 1),
                "cielab_redness_a": bio_stats.get("cielab_a_star", 0.0),
            },
        }

    def _return_not_meat(
        self,
        start_time: float,
        bio_stats: Dict[str, Any],
        confidence: float = 0.95,
        reason: Optional[str] = None,
        mode: str = "hybrid_ood_guard",
    ) -> Dict[str, Any]:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        rem = round((1.0 - confidence) / 3.0, 4)
        all_scores = {
            "NOT_MEAT": round(confidence, 4),
            "FRESH": rem,
            "HALF_FRESH": rem,
            "SPOILED": round(max(0.0, 1.0 - confidence - 2 * rem), 4),
        }
        mobile_meta = self._build_mobile_metadata(
            label="NOT_MEAT",
            confidence=confidence,
            quality_scores={"FRESH": 0.0, "HALF_FRESH": 0.0, "SPOILED": 0.0},
            bio_stats=bio_stats,
            rejection_reason=reason,
        )
        return {
            "success": True,
            "label": "NOT_MEAT",
            "confidence": round(confidence, 4),
            "model_version": settings.MODEL_VERSION,
            "is_acceptable": False,
            "all_scores": all_scores,
            "inference_time_ms": latency_ms,
            "weights_mode": mode,
            **mobile_meta,
        }

    def predict(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        Thực thi quy trình suy luận 3 tầng:
        1. Phân tích chất lượng ảnh & Quang phổ sinh học CIE LAB / HSV.
        2. Kiểm tra điều kiện NOT_MEAT (Ảnh môi trường, con người, đồ vật, ảnh mờ/tối).
        3. Suy luận đa góc nhìn (Full + Center Crop TTA) qua mạng nơ-ron để định lượng FRESH / HALF_FRESH / SPOILED.
        """
        start_time = time.perf_counter()

        # 1. Mở ảnh, chuẩn hóa hướng EXIF từ camera điện thoại và chuyển RGB
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
        if image.mode != "RGB":
            image = image.convert("RGB")

        # 2. Phân tích chỉ số quang học & sinh học trên ảnh
        bio_stats = image_processor.analyze_image_properties(image)
        weighted_meat_ratio = bio_stats["weighted_meat_ratio"]
        raw_meat_ratio = bio_stats["raw_meat_ratio"]
        skin_ratio = bio_stats["skin_like_ratio"]
        texture_score = bio_stats["tissue_texture_score"]
        contrast_score = bio_stats["contrast_score"]
        mean_brightness = bio_stats["mean_brightness"]

        # Lọc nhanh 2A: Ảnh tối đen, cháy trắng hoặc hoàn toàn đồng nhất (màn hình trống, giấy trắng)
        if mean_brightness < 16.0 or (mean_brightness > 246.0 and contrast_score < 8.0) or contrast_score < 5.5:
            return self._return_not_meat(
                start_time,
                bio_stats,
                confidence=0.97,
                reason="Hình ảnh quá tối, bị lóa sáng hoàn toàn hoặc không chứa chi tiết vật thể rõ ràng.",
                mode="image_quality_guard",
            )

        # Lọc nhanh 2B: Không có sắc tố mô thịt trong vùng trung tâm lẫn toàn ảnh (phong cảnh, bàn ghế, tài liệu...)
        if weighted_meat_ratio < 0.09 and raw_meat_ratio < 0.11:
            return self._return_not_meat(
                start_time,
                bio_stats,
                confidence=0.96,
                reason="Không phát hiện vùng sắc tố mô cơ hay cấu trúc thực phẩm tươi sống trong khung hình.",
                mode="biospectral_meat_guard",
            )

        # Lọc nhanh 2C: Phát hiện ảnh chân dung / selfie / bàn tay người (tỷ lệ màu da cao, ít sắc tố đỏ cơ học, bề mặt mịn)
        if skin_ratio > 0.34 and bio_stats["fresh_pigment_ratio"] < 0.18 and texture_score < 10.5:
            return self._return_not_meat(
                start_time,
                bio_stats,
                confidence=0.94,
                reason="Hình ảnh mang đặc trưng sắc tố da người hoặc môi trường cá nhân, không phải mẫu thịt kiểm định.",
                mode="skin_rejection_guard",
            )

        # Lọc nhanh 2D: Vật thể nhựa/vải/hình vẽ màu đỏ trơn nhẵn (không có kết cấu sợi cơ và vân mỡ)
        if texture_score < 3.0 and contrast_score < 14.0:
            return self._return_not_meat(
                start_time,
                bio_stats,
                confidence=0.93,
                reason="Bề mặt vật thể trơn nhẵn đồng nhất, không có cấu trúc sợi cơ hay vân mỡ của thịt.",
                mode="texture_rejection_guard",
            )

        # 3. Cân bằng trắng tự động & Chuẩn bị Multi-Crop + 4 vùng cục bộ (2x2 Spatial Patches)
        balanced_img = image_processor.apply_color_constancy(image, alpha=0.30)
        center_crop_img = image_processor.get_center_crop(balanced_img, crop_ratio=0.82)
        bw, bh = balanced_img.size
        hw, hh = int(bw * 0.55), int(bh * 0.55)
        patches = [
            balanced_img.crop((0, 0, hw, hh)),
            balanced_img.crop((max(0, bw - hw), 0, bw, hh)),
            balanced_img.crop((0, max(0, bh - hh), hw, bh)),
            balanced_img.crop((max(0, bw - hw), max(0, bh - hh), bw, bh)),
        ]

        batch_tensors = torch.stack([
            self.transform(balanced_img),
            self.transform(center_crop_img),
            *[self.transform(p) for p in patches],
        ]).to(self.device)

        with torch.no_grad():
            if self.arch_version == "v2" and isinstance(self.model, TraceTrustMeatNet):
                logits_batch, embeds_batch = self.model.forward_features(batch_tensors)
                # Kết hợp trọng số: 55% toàn cảnh + 45% cận cảnh trung tâm
                combined_logits = 0.55 * logits_batch[0] + 0.45 * logits_batch[1]
                combined_embed = F.normalize(0.55 * embeds_batch[0] + 0.45 * embeds_batch[1], p=2, dim=0)
            else:
                logits_batch = self.model(batch_tensors)
                combined_logits = 0.55 * logits_batch[0] + 0.45 * logits_batch[1]
                combined_embed = None

            temperature = 0.72
            probs = F.softmax(combined_logits / temperature, dim=0)
            patch_probs_list = [F.softmax(logits_batch[idx] / temperature, dim=0) for idx in range(2, 6)]

        raw_scores = {cls_name: float(probs[i].item()) for i, cls_name in enumerate(self.classes)}

        # 4. Kiểm tra lớp NOT_MEAT từ mạng nơ-ron (nếu mô hình được train với 4 lớp)
        if "NOT_MEAT" in raw_scores:
            not_meat_prob = raw_scores["NOT_MEAT"]
            top_cls = max(raw_scores, key=raw_scores.get)
            if top_cls == "NOT_MEAT" or not_meat_prob >= 0.42:
                return self._return_not_meat(
                    start_time,
                    bio_stats,
                    confidence=max(not_meat_prob, 0.88),
                    reason="Mạng nơ-ron TraceTrust AI xác định hình ảnh thuộc nhóm môi trường / phi thực phẩm.",
                    mode="neural_not_meat_classifier",
                )

        # 5. Kiểm tra khoảng cách Cosine với Tâm cụm đặc trưng (Deep Prototype OOD Check)
        if combined_embed is not None and len(self.class_prototypes) > 0:
            meat_sims = [
                float(torch.dot(combined_embed, proto).item())
                for cls_name, proto in self.class_prototypes.items()
                if cls_name in settings.QUALITY_CLASSES
            ]
            if meat_sims and max(meat_sims) < 0.32 and weighted_meat_ratio < 0.25:
                return self._return_not_meat(
                    start_time,
                    bio_stats,
                    confidence=0.91,
                    reason="Đặc trưng hình học sâu của vật thể không khớp với cấu trúc thớ thịt chuẩn.",
                    mode="deep_prototype_ood_guard",
                )

        # 6. Chuẩn hóa xác suất trên 3 lớp chất lượng thịt: FRESH, HALF_FRESH, SPOILED
        quality_scores_raw = {c: raw_scores.get(c, 0.0) for c in settings.QUALITY_CLASSES}
        quality_sum = sum(quality_scores_raw.values())
        if quality_sum <= 1e-6:
            return self._return_not_meat(start_time, bio_stats, confidence=0.90)

        quality_scores = {c: round(v / quality_sum, 4) for c, v in quality_scores_raw.items()}
        predicted_label = max(quality_scores, key=quality_scores.get)
        confidence = float(quality_scores[predicted_label])

        # Kiểm tra 4 vùng cục bộ (2x2) bằng chính mô hình: phát hiện miếng thịt bị ôi/xỉn màu một phần
        if predicted_label == "FRESH":
            worst_patch_scores = None
            worst_severity = 0.0
            for p_probs in patch_probs_list:
                p_raw = {cls_name: float(p_probs[i].item()) for i, cls_name in enumerate(self.classes)}
                if p_raw.get("NOT_MEAT", 0.0) >= 0.42:
                    continue
                p_q_raw = {c: p_raw.get(c, 0.0) for c in settings.QUALITY_CLASSES}
                p_q_sum = sum(p_q_raw.values())
                if p_q_sum <= 1e-6:
                    continue
                p_q = {c: round(v / p_q_sum, 4) for c, v in p_q_raw.items()}
                non_fresh = p_q["SPOILED"] + p_q["HALF_FRESH"]
                if non_fresh >= 0.55:
                    severity = p_q["SPOILED"] * 2.0 + p_q["HALF_FRESH"]
                    if severity > worst_severity:
                        worst_severity = severity
                        worst_patch_scores = p_q
            if worst_patch_scores is not None:
                quality_scores = worst_patch_scores

        # Đồng bộ nhãn hiển thị theo thang điểm thực từ xác suất mô hình
        p_fresh = quality_scores.get("FRESH", 0.0)
        p_half = quality_scores.get("HALF_FRESH", 0.0)
        p_spoiled = quality_scores.get("SPOILED", 0.0)
        score_preview = (100.0 * p_fresh + 50.0 * p_half) * (1.0 - p_spoiled)
        if score_preview >= 70.0:
            predicted_label = "FRESH"
        elif score_preview >= 40.0 and p_spoiled < 0.35:
            predicted_label = "HALF_FRESH"
        else:
            predicted_label = "SPOILED" if p_spoiled >= p_half else "HALF_FRESH"
        confidence = float(quality_scores[predicted_label])

        # Nếu diện tích mô thịt thấp (< 18%) và mạng nơ-ron có độ tự tin thấp (< 48%) -> Từ chối an toàn
        if weighted_meat_ratio < 0.18 and confidence < 0.48:
            return self._return_not_meat(
                start_time,
                bio_stats,
                confidence=0.90,
                reason="Hình ảnh không rõ cấu trúc thớ thịt hoặc bị che khuất quá nhiều bởi bao bì/vật dụng.",
                mode="uncertainty_rejection_guard",
            )

        is_acceptable = predicted_label == "FRESH"
        mobile_meta = self._build_mobile_metadata(
            label=predicted_label,
            confidence=confidence,
            quality_scores=quality_scores,
            bio_stats=bio_stats,
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "success": True,
            "label": predicted_label,
            "confidence": round(confidence, 4),
            "model_version": settings.MODEL_VERSION,
            "is_acceptable": is_acceptable,
            "all_scores": quality_scores,
            "inference_time_ms": latency_ms,
            "weights_mode": f"trained_{self.arch_version}" if self.is_custom_weights_loaded else f"pretrained_{self.arch_version}",
            **mobile_meta,
        }


# Singleton instance
predictor = MeatFreshnessPredictor()
