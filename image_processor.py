"""
TraceTrust AI - Computer Vision & Food Science Image Processor
Xử lý ảnh nâng cao trước và song song với mạng nơ-ron:
1. Cân bằng trắng tự động (Gray-World Color Constancy) khử lệch màu ánh đèn.
2. Kiểm tra chất lượng ảnh đầu vào (Độ nét Laplacian, Độ sáng, Độ tương phản).
3. Phân tích quang phổ sinh học trong không gian màu CIE LAB & HSV có trọng số vùng trung tâm (Center-ROI).
4. Phân tích kết cấu vi mô (Muscle Fiber Texture & Marbling) để phân biệt thớ thịt thật với đồ vật/da người/môi trường.
"""
from typing import Dict, Any, Tuple
import numpy as np
from PIL import Image, ImageOps


class MeatImageProcessor:
    def __init__(self, analysis_size: int = 160):
        self.analysis_size = analysis_size
        # Tạo mặt nạ trọng số Gaussian ưu tiên vùng trung tâm bức ảnh (nơi đặt mẫu thịt)
        y, x = np.ogrid[:analysis_size, :analysis_size]
        cy, cx = analysis_size / 2.0, analysis_size / 2.0
        dist_sq = ((x - cx) / (0.48 * analysis_size)) ** 2 + ((y - cy) / (0.48 * analysis_size)) ** 2
        self.center_weight_mask = np.clip(np.exp(-0.5 * dist_sq), 0.25, 1.0).astype(np.float32)
        self.total_weight = float(np.sum(self.center_weight_mask))

    @staticmethod
    def apply_color_constancy(image: Image.Image, alpha: float = 0.35) -> Image.Image:
        """
        Thuật toán Gray-World Color Constancy kết hợp Auto-Contrast nhẹ:
        Giúp khử lệch màu khi người dùng chụp thịt dưới ánh đèn vàng nhà bếp hoặc đèn huỳnh quang siêu thị,
        nhưng vẫn giữ nguyên sắc thái tự nhiên của thịt (nhờ hệ số pha trộn alpha).
        """
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            return image

        # Tính trung bình kênh R, G, B (bỏ qua các pixel quá tối hoặc cháy sáng)
        valid_mask = (arr.max(axis=2) < 245) & (arr.min(axis=2) > 15)
        if np.sum(valid_mask) < 200:
            return image

        mean_rgb = arr[valid_mask].mean(axis=0) + 1e-5
        gray_val = float(np.mean(mean_rgb))

        # Giới hạn hệ số cân bằng trong khoảng [0.85, 1.15] để không làm biến dạng màu đỏ của thịt
        scale = np.clip(gray_val / mean_rgb, 0.85, 1.15)
        blended_scale = 1.0 + alpha * (scale - 1.0)

        balanced = np.clip(arr * blended_scale.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        return Image.fromarray(balanced, mode="RGB")

    @staticmethod
    def get_center_crop(image: Image.Image, crop_ratio: float = 0.82) -> Image.Image:
        """Cắt vùng trung tâm bức ảnh để loại bỏ viền đĩa, bàn thớt khi chạy Multi-Crop TTA."""
        w, h = image.size
        new_w, new_h = int(w * crop_ratio), int(h * crop_ratio)
        left = max(0, (w - new_w) // 2)
        top = max(0, (h - new_h) // 2)
        return image.crop((left, top, left + new_w, top + new_h))

    @staticmethod
    def _rgb_to_cielab(rgb_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Chuyển đổi chuẩn từ sRGB [0..255] sang không gian màu CIE LAB:
        - L*: Độ sáng [0..100]
        - a*: Trục Đỏ (+127) <-> Xanh lá (-128) -> Chỉ số chuẩn đo hàm lượng Myoglobin trong thịt
        - b*: Trục Vàng (+127) <-> Xanh dương (-128)
        """
        rgb = rgb_arr / 255.0
        mask = rgb > 0.04045
        rgb_linear = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

        r, g, b = rgb_linear[:, :, 0], rgb_linear[:, :, 1], rgb_linear[:, :, 2]
        # Hệ quy chiếu chuẩn D65
        x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
        y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
        z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

        eps = 0.008856
        kappa = 903.3
        fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
        fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
        fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)

        L = (116.0 * fy) - 16.0
        a = 500.0 * (fx - fy)
        b_lab = 200.0 * (fy - fz)
        return L, a, b_lab

    def analyze_image_properties(self, image: Image.Image) -> Dict[str, Any]:
        """
        Phân tích toàn diện đặc tính quang học, kết cấu sợi cơ và chất lượng ảnh chụp.
        """
        img_small = image.resize((self.analysis_size, self.analysis_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img_small, dtype=np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # 1. Đánh giá chất lượng ảnh đầu vào (Độ sáng, Độ tương phản, Độ sắc nét Laplacian)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))

        # Xấp xỉ toán tử Laplacian trên ma trận 2D bằng NumPy
        laplacian = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness_var = float(np.var(laplacian))

        if mean_brightness < 22:
            image_quality = "LOW_LIGHT"
        elif mean_brightness > 242 and contrast_std < 12:
            image_quality = "OVEREXPOSED"
        elif sharpness_var < 18.0 or contrast_std < 8.0:
            image_quality = "BLURRY"
        else:
            image_quality = "GOOD"

        # 2. Phân tích không gian màu HSV & CIE LAB
        hsv = np.asarray(img_small.convert("HSV"), dtype=np.float32)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        L_star, a_star, b_star = self._rgb_to_cielab(arr)

        # Nhận diện các vùng mô thịt theo quang phổ sinh học:
        # (a) Mô thịt đỏ hồng tươi (Oxymyoglobin: a* cao >= 12, sắc đỏ/hồng rõ nét)
        is_fresh_myoglobin = (
            (((h <= 22) | (h >= 228)) & (s >= 32) & (v >= 35))
            | ((a_star >= 14.0) & (L_star >= 20.0) & (L_star <= 82.0) & (r > g + 15))
        )

        # (b) Mô thịt giảm độ tươi / oxy hóa Metmyoglobin (màu nâu đỏ nhạt, tím tái, hoặc thịt gia cầm/heo nhạt màu)
        is_oxidized_metmyoglobin = (
            ((h > 18) & (h <= 38) & (s >= 24) & (v >= 32) & (r > g) & (r > b))
            | ((a_star >= 7.5) & (a_star < 14.0) & (b_star >= 4.0) & (L_star >= 22.0) & (L_star <= 78.0) & (r > b + 10))
        )

        # (c) Mô thịt biến chất / mốc xanh lục / thâm xám hoại tử (Sulfmyoglobin & Bacterial Decay)
        is_putrefied_mold = (
            ((h >= 45) & (h <= 105) & (s >= 28) & (v >= 30) & (v <= 165))
            | ((a_star < -5.0) & (L_star >= 18.0) & (L_star <= 70.0) & (g > r + 8))
        )

        # (d) Vân mỡ trắng ngà nằm xen kẽ trong vùng thịt (Intramuscular Marbling Fat)
        is_marbling_fat = (L_star >= 68.0) & (s <= 45) & (np.abs(r - g) <= 20)

        meat_tissue_mask = is_fresh_myoglobin | is_oxidized_metmyoglobin | is_putrefied_mold

        # Tính tỷ lệ mô thịt có trọng số ưu tiên vùng trung tâm (Center-Weighted ROI)
        weighted_meat_ratio = float(np.sum(meat_tissue_mask * self.center_weight_mask) / self.total_weight)
        raw_meat_ratio = float(np.mean(meat_tissue_mask))

        # Tỷ lệ từng thành phần trong vùng mô thịt
        tissue_pixel_count = max(1, int(np.sum(meat_tissue_mask)))
        fresh_pigment_ratio = float(np.sum(is_fresh_myoglobin) / tissue_pixel_count)
        oxidized_pigment_ratio = float(np.sum(is_oxidized_metmyoglobin) / tissue_pixel_count)
        putrefied_pigment_ratio = float(np.sum(is_putrefied_mold) / tissue_pixel_count)

        # 3. Phân tích kết cấu sợi cơ & vân mỡ (Micro-Texture & Skin/Plastic Rejection)
        # Da mặt người trong ảnh selfie hoặc đồ vật bằng nhựa/vải trơn có gradient vi mô rất mượt,
        # trong khi thớ thịt thật có các bó sợi cơ và vân mỡ đan xen tạo độ biến thiên cục bộ.
        grad_x = np.abs(gray[:, 1:] - gray[:, :-1])
        grad_y = np.abs(gray[1:, :] - gray[:-1, :])
        edge_map = (grad_x[:-1, :] + grad_y[:, :-1]) * 0.5
        meat_mask_cropped = meat_tissue_mask[:-1, :-1]

        if np.sum(meat_mask_cropped) > 100:
            tissue_texture_score = float(np.mean(edge_map[meat_mask_cropped]))
            mean_a_star = float(np.mean(a_star[meat_tissue_mask]))
            mean_L_star = float(np.mean(L_star[meat_tissue_mask]))
        else:
            tissue_texture_score = float(np.mean(edge_map))
            mean_a_star = float(np.mean(a_star))
            mean_L_star = float(np.mean(L_star))

        # Kiểm tra đặc trưng da người (Human Skin Tone Rejection):
        # Da người Châu Á/Châu Âu thường có H trong khoảng [8..24], S trung bình thấp [25..95], V cao,
        # tỷ lệ b* (vàng) cao hơn hoặc ngang ngửa a* (đỏ), và bề mặt mịn (texture_score thấp).
        is_skin_like = (
            (h >= 7) & (h <= 25)
            & (s >= 25) & (s <= 115)
            & (v >= 95)
            & (b_star >= a_star * 0.88)
            & (a_star < 18.5)
        )
        skin_ratio = float(np.sum(is_skin_like * self.center_weight_mask) / self.total_weight)

        return {
            "image_quality": image_quality,
            "mean_brightness": round(mean_brightness, 2),
            "sharpness_score": round(sharpness_var, 2),
            "contrast_score": round(contrast_std, 2),
            "weighted_meat_ratio": round(weighted_meat_ratio, 4),
            "raw_meat_ratio": round(raw_meat_ratio, 4),
            "fresh_pigment_ratio": round(fresh_pigment_ratio, 4),
            "oxidized_pigment_ratio": round(oxidized_pigment_ratio, 4),
            "putrefied_pigment_ratio": round(putrefied_pigment_ratio, 4),
            "marbling_ratio": round(float(np.mean(is_marbling_fat)), 4),
            "tissue_texture_score": round(tissue_texture_score, 2),
            "cielab_a_star": round(mean_a_star, 2),
            "cielab_l_star": round(mean_L_star, 2),
            "skin_like_ratio": round(skin_ratio, 4),
        }


image_processor = MeatImageProcessor()

