# models/hiera.py
import sys
import torch
import torch.nn as nn
from pathlib import Path

# --- 1. キャッシュされたソースコードのパスを通す ---
hub_path = Path("/users/s3f102500025/.cache/torch/hub/facebookresearch_hiera_main")

if not hub_path.exists():
    try:
        torch.hub.load('facebookresearch/hiera', 'hiera_small_224', pretrained=False)
    except:
        pass

if str(hub_path) not in sys.path:
    sys.path.insert(0, str(hub_path))

try:
    from hiera import Hiera, hiera_small_16x224
except ImportError:
    from hiera import Hiera
    hiera_small_16x224 = None

class HieraWrapper(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        
        # --- 2. モデル構築 (動画用設定を完全指定) ---
        if hiera_small_16x224 is not None:
            print("Initializing using official function: hiera_small_16x224")
            self.model = hiera_small_16x224(pretrained=False)
        else:
            print("Initializing Hiera manually with FULL video settings...")
            self.model = Hiera(
                embed_dim=96,
                num_heads=1,
                stages=(1, 2, 7, 2),
                q_pool=3,
                q_stride=(1, 2, 2, 1),
                # ★★★ ここが重要: 動画用の3次元カーネル設定 ★★★
                input_size=(16, 224, 224),
                patch_kernel=(3, 7, 7),  # 時間x高さx幅
                patch_stride=(2, 4, 4),
                patch_padding=(1, 3, 3),
                mask_unit_size=(1, 8, 8),
                # -----------------------------------------------
                in_chans=3,
                num_classes=400
            )

        # --- 3. 重みロード (Hugging Face HubのURLを使用) ---
        if pretrained:
            print("Downloading/Loading VideoMAE Kinetics-400 checkpoint...")
            # URLを更新 (Meta公式のHFレポ)
            checkpoint_url = "https://huggingface.co/facebook/hiera_small_16x224/resolve/main/hiera_small_16x224.pth"
            try:
                state_dict = torch.hub.load_state_dict_from_url(
                    checkpoint_url, 
                    map_location='cpu', 
                    progress=True,
                    check_hash=False # ハッシュチェック無効化 (エラー回避のため)
                )
                
                # キー調整
                if 'model_state' in state_dict: state_dict = state_dict['model_state']
                elif 'model' in state_dict: state_dict = state_dict['model']
                
                # headの除外
                state_dict = {k: v for k, v in state_dict.items() if 'head' not in k}
                
                missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
                print(f"✅ Hiera weights loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
            except Exception as e:
                print(f"⚠️ Failed to load weights (URL error): {e}")
                print("Continuing with random initialization...")

        # Head無効化
        self.model.head = nn.Identity()

    def forward(self, x):
        # x: (B, C, T, H, W) -> Recognizer3Dからの入力
        
        # 1. 特徴抽出 (B, T, H, W, C)
        if hasattr(self.model, 'forward_features'):
            x = self.model.forward_features(x)
        else:
            x = self.model(x)

        # 2. 形状修正
        # Poolingされてしまった場合 (B, C) -> (B, C, 1, 1, 1)
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        
        # Channel Last (B, T, H, W, C) -> Channel First (B, C, T, H, W)
        elif x.dim() == 5 and x.shape[-1] == 768: 
            x = x.permute(0, 4, 1, 2, 3)

        return x

def hiera_small(pretrained=True, **kwargs):
    return HieraWrapper(pretrained=pretrained)