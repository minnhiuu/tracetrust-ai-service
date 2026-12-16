"""
TraceTrust AI - Deep Neural Network Architecture (TraceTrustMeatNet v2.0)
Kiến trúc mạng nơ-ron chuyên biệt cho đánh giá chất lượng thịt & phát hiện ảnh ngoại lai (OOD / NOT_MEAT):
1. Backbone: MobileNetV2 Pretrained ImageNet-1K trích xuất đặc trưng đa tỷ lệ.
2. CBAM (Convolutional Block Attention Module):
   - Channel Attention: Tập trung vào các kênh đặc trưng sắc tố Myoglobin, độ ẩm và sợi cơ.
   - Spatial Attention: Tự động định vị vùng miếng thịt và triệt tiêu nhiễu từ nền (đĩa, thớt, bao nilon).
3. Dual-Pooling Aggregation (AdaptiveAvgPool + AdaptiveMaxPool):
   - AvgPool nắm bắt màu sắc & cấu trúc tổng thể của miếng thịt.
   - MaxPool nhạy bén với các chi tiết bất thường cục bộ (đốm mốc, vết nhớt, mảng thâm).
4. Deep Feature Embedding (512-dim):
   - Tạo vector biểu diễn chuẩn hóa L2 phục vụ cả phân loại (Classification) lẫn đối chiếu Tâm cụm (Prototype OOD Detection).
"""
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class ChannelAttention(nn.Module):
    """Cơ chế chú ý theo kênh (Channel Attention) giúp nhấn mạnh đặc trưng sắc tố và kết cấu thớ thịt."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(16, in_channels // reduction)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid_channels, in_channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
        attn = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool)).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """Cơ chế chú ý không gian (Spatial Attention) giúp mô hình tập trung vào miếng thịt, bỏ qua nền."""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial = torch.cat([avg_out, max_out], dim=1)
        attn = torch.sigmoid(self.bn(self.conv(spatial)))
        return x * attn


class CBAMBlock(nn.Module):
    """Khối kết hợp Channel Attention & Spatial Attention với kết nối tắt (Residual)."""
    def __init__(self, channels: int):
        super().__init__()
        self.channel_attn = ChannelAttention(channels)
        self.spatial_attn = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.channel_attn(x)
        out = self.spatial_attn(out)
        return x + 0.5 * out


class TraceTrustMeatNet(nn.Module):
    """
    Kiến trúc mạng chính thức của TraceTrust AI v2.0:
    - Trả về cả logits phân loại và vector đặc trưng 512 chiều (L2-normalized embedding)
      để vừa phân loại 4 nhãn (FRESH, HALF_FRESH, SPOILED, NOT_MEAT) vừa kiểm tra khoảng cách OOD.
    """
    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        base_model = mobilenet_v2(weights=weights)

        self.features = base_model.features
        in_features = base_model.classifier[1].in_features  # 1280

        # Khối Attention định vị vùng thịt và lọc nhiễu nền
        self.cbam = CBAMBlock(in_features)

        # Kết hợp AvgPool (toàn cục) + MaxPool (cục bộ: đốm mốc, vết ôi) -> 1280 * 2 = 2560
        self.embedding_head = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(in_features * 2, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
        )

        self.classifier_head = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(512, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trích xuất vector đặc trưng 512 chiều và logits."""
        feat_map = self.features(x)
        feat_map = self.cbam(feat_map)

        avg_feat = F.adaptive_avg_pool2d(feat_map, (1, 1)).flatten(1)
        max_feat = F.adaptive_max_pool2d(feat_map, (1, 1)).flatten(1)
        combined = torch.cat([avg_feat, max_feat], dim=1)

        embedding = self.embedding_head(combined)
        logits = self.classifier_head(embedding)
        norm_embedding = F.normalize(embedding, p=2, dim=1)
        return logits, norm_embedding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_features(x)
        return logits


def build_legacy_mobilenet_v2(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    """Kiến trúc v1 tương thích ngược với file weights cũ trước khi train lại."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features=in_features, out_features=512),
        nn.BatchNorm1d(512),
        nn.SiLU(),
        nn.Dropout(p=0.30),
        nn.Linear(in_features=512, out_features=num_classes),
    )
    return model


def build_mobilenet_v2(num_classes: int = 4, pretrained: bool = True, arch_version: str = "v2") -> nn.Module:
    """Factory khởi tạo mô hình TraceTrust AI."""
    if arch_version == "v1":
        return build_legacy_mobilenet_v2(num_classes=num_classes, pretrained=pretrained)
    return TraceTrustMeatNet(num_classes=num_classes, pretrained=pretrained)
