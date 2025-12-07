# models/eva.py (ラッパー対応版)

import torch
import torch.nn as nn
import timm

class EvaWrapper(nn.Module):
    """
    timmのEVA-02モデルをラップし、出力形式をRecognizer2Dが期待する
    4D特徴マップ形式 (B*T, C, 1, 1) に変換するクラス。
    """
    def __init__(self):
        super().__init__()
        # 特徴抽出器としてEVA-02をロード
        self.backbone = timm.create_model(
            'eva02_small_patch14_224.mim_in22k',
            pretrained=True,
            num_classes=0 
        )

    def forward(self, x):
        """
        入力: (B*T, C, H, W) の画像バッチ
        出力: (B*T, embed_dim, 1, 1) の4Dテンソル
        """
        # 1. EVA-02で特徴抽出 (出力は (B*T, embed_dim) の2Dベクトル)
        features = self.backbone(x)
        
        # 2. ダミーの空間次元を追加して4Dテンソルに変換
        # (B*T, C) -> (B*T, C, 1, 1)
        features_4d = features.unsqueeze(-1).unsqueeze(-1)
        
        return features_4d

def create_eva():
    """
    ラッパーを含むEVA-02モデルを作成し、特徴量の次元を返す関数
    """
    model = EvaWrapper()
    
    # EVA-02 Smallのembed_dim (特徴量の次元) は384
    embed_dim = 384
    
    return model, embed_dim