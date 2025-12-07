# models/backbones/internvideo2.py
import os
import torch
import torch.nn as nn
from typing import Tuple

class _InternVideo2Wrapper(nn.Module):
    """
    入力:  x [B, C, T, H, W]
    出力:  feat [B, D]
    """
    def __init__(self, img_size=224, num_frames=16, pretrained_path:str="", global_pool:str="avg"):
        super().__init__()
        self.global_pool = global_pool
        self.out_dim = 768
        self.backend = None

        self.core = None
        # 1) 推奨: internvideo2 の公式実装（インポートパスは環境依存）
        try:
            # 例: builder がある場合
            from internvideo2.build import build_model  # ←ご環境の実装に合わせて調整
            self.core = build_model(img_size=img_size, num_frames=num_frames, drop_cls=True)
            if pretrained_path and os.path.exists(pretrained_path):
                sd = torch.load(pretrained_path, map_location="cpu")
                self.core.load_state_dict(sd, strict=False)
            # 代表的な hidden dim
            self.out_dim = getattr(self.core, "embed_dim", getattr(self.core, "num_features", 768))
            self.backend = "official"
        except Exception:
            pass

        # 2) 代替: timm 互換の ViT 実装に近い API を想定
        if self.core is None:
            try:
                from internvideo2.models.vit import VisionTransformer  # 仮のパス
                self.core = VisionTransformer(img_size=img_size, num_frames=num_frames)
                if hasattr(self.core, "head"): self.core.head = nn.Identity()
                if pretrained_path and os.path.exists(pretrained_path):
                    sd = torch.load(pretrained_path, map_location="cpu")
                    self.core.load_state_dict(sd, strict=False)
                self.out_dim = getattr(self.core, "embed_dim", getattr(self.core, "num_features", 768))
                self.backend = "vit"
            except Exception:
                raise ImportError(
                    "InternVideo2 のロードに失敗しました。"
                    "公式実装（internvideo2）をインストールし、'build_model' などのビルダに合わせて "
                    "import 行を調整してください。"
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, H, W]
        if hasattr(self.core, "forward_features"):
            y = self.core.forward_features(x)   # [B, D] or [B, T, D]
        else:
            y = self.core(x)

        if isinstance(y, dict):
            y = y.get("x", y.get("features", y))

        if y.dim() == 3:  # [B, T, D] → 時間平均
            y = y.mean(1)
        return y

def build_internvideo2_backbone(
    img_size: int = 224,
    num_frames: int = 16,
    pretrained_path: str = "",
    global_pool: str = "avg",
    **_
) -> Tuple[nn.Module, int]:
    m = _InternVideo2Wrapper(
        img_size=img_size, num_frames=num_frames,
        pretrained_path=pretrained_path, global_pool=global_pool
    )
    return m, m.out_dim
