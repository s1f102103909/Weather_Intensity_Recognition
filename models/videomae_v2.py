# models/videomae_v2.py

import torch
import torch.nn as nn
from transformers import VideoMAEForVideoClassification, VideoMAEConfig

class VideoMAEV2(nn.Module):
    """
    Hugging Faceの'MCG-NJU/videomae-small-finetuned-kinetics'モデルのラッパークラス。
    出力形式をプロジェクト内の他のバックボーン(B, C, T, H, W)に適合させる。
    """
    def __init__(self, pretrained=True):
        super().__init__()
        # Hugging Face Hubから事前学習済みのVideoMAEモデルを一時的にロード
        if pretrained:
            # ----------------- 修正点 -----------------
            # model全体をselfに保持せず、一時変数にロードする
            temp_model = VideoMAEForVideoClassification.from_pretrained(
                "MCG-NJU/videomae-small-finetuned-kinetics"
            )
            # 必要な特徴抽出器(.videomae)のみをselfの属性として保持する
            self.videomae = temp_model.videomae
            # これにより、不要な .classifier はこのクラスのパラメータとして登録されなくなる
            # ------------------------------------------
        else:
            # 事前学習なしで初期化する場合
            config = VideoMAEConfig.from_pretrained("MCG-NJU/videomae-small-finetuned-kinetics")
            self.videomae = VideoMAEForVideoClassification(config).videomae

    def forward(self, x):
        """
        入力形式: (B, C, T, H, W)
        出力形式: (B, C_out, T_out, H_out, W_out) 
        """
        # transformersのVideoMAEモデルの入力形式 (B, T, C, H, W) に変換
        x = x.permute(0, 2, 1, 3, 4)

        # 特徴抽出
        outputs = self.videomae(x, output_hidden_states=False)
        features = outputs.last_hidden_state
        
        # 出力形式をRecognizer3Dが期待する3D CNNの出力形式に変換
        B, N, C = features.shape
        
        # Kineticsでファインチューンされたモデルのパッチ分割数を設定
        T_patch, H_patch, W_patch = 8, 14, 14
        
        # reshapeして3Dの特徴マップに戻す
        features = features.reshape(B, T_patch, H_patch, W_patch, C)
        features = features.permute(0, 4, 1, 2, 3)  # (B, C, T, H, W)

        return features

def create_videomae_v2():
    """
    VideoMAE V2モデルを作成する関数
    """
    model = VideoMAEV2(pretrained=True)
    # このモデルのEmbed dimは 'small' なので 384
    return model, 384