# test.py (改善版)　本当のテスト
import os
import argparse
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import models
import utils

# ===== 評価対象モデルの設定 =====
# バックボーン名 -> (Recognizerクラス名, モデルが期待するデータ形式)
BACKBONES_TO_TEST = {
    "tsm": ("Recognizer2D", "TCHW"),
    "x3d": ("Recognizer3D", "CTHW"),
    "i3d": ("Recognizer3D", "CTHW"),
    "mvit": ("Recognizer3D", "CTHW"),
    "swin": ("Recognizer3D", "CTHW"),
    "videomae_v2": ("Recognizer3D", "CTHW"),
    "univ2": ("Recognizer3D", "CTHW"),
    "eva02": ("Recognizer2D", "TCHW"),
    "hiera": ("Recognizer3D", "CTHW"),
}

# ヘッド名 -> (出力ラベル数, データセット種別)
HEAD_CONFIG = {
    "mlh":   (7, "multi_label"),
    "mcsh":  (9, "multi_class"),
    "mcmh":  (3, "multi_class"),
    "mcmha": (3, "multi_class"),
}

# ===============================

def load_model(backbone_name: str, head_name: str, device: torch.device):
    """モデルを生成し、指定されたデバイスに配置します。"""
    recognizer_type, _ = BACKBONES_TO_TEST[backbone_name]
    num_labels, _ = HEAD_CONFIG[head_name]

    model_class = getattr(models, recognizer_type)
    
    # --- ★★★ 重要な修正点 ★★★ ---
    # Recognizer2Dと3Dの両方とも、最終的に5次元の特徴量マップを出力するため、
    # その後の分類ヘッド(ClassificationHead)は常に3Dプーリングが有効なモード (`is_3d=True`) である必要があります。
    model = model_class(
        backbone=backbone_name,
        cls_head=head_name,
        num_labels=num_labels,
        dropout_rate=0.0, # 評価時はドロップアウトを無効化
        is_3d=True,       # 常にTrueに設定
    )
    return model.to(device).eval()

def load_checkpoint_if_exists(model, ckpt_path: Path, device: torch.device) -> bool:
    """チェックポイントが存在すればロードします。"""
    if not ckpt_path.is_file():
        print(f"⚠️  Checkpoint not found at {ckpt_path}, skipping.")
        return False

    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = ckpt.get("state_dict", ckpt)
        new_state_dict = OrderedDict((k.replace("module.", ""), v) for k, v in state_dict.items())
        model.load_state_dict(new_state_dict, strict=True)
        print(f"✅ Checkpoint loaded from {ckpt_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to load checkpoint from {ckpt_path}. Error: {e}")
        return False

def evaluate_model(backbone_name, head_name, args, device):
    """指定されたモデルとヘッドの組み合わせで評価を実行します。"""
    if backbone_name not in BACKBONES_TO_TEST or head_name not in HEAD_CONFIG:
        print(f"❌ Invalid combination skipped: {backbone_name} + {head_name}")
        return None, None

    _, expected_format = BACKBONES_TO_TEST[backbone_name]
    _, data_type = HEAD_CONFIG[head_name]

    print(f"\n--- 🔍 Evaluating {backbone_name.upper()} + {head_name.upper()} ---")

    # 1) モデル作成 & 重みロード
    model = load_model(backbone_name, head_name, device)
    ckpt_path = Path(args.project_root) / f"{backbone_name}_{head_name}_{args.optimizer}" / "ckpt" / "best_val.pth"
    if not load_checkpoint_if_exists(model, ckpt_path, device):
        return None, None

    # 2) データローダ作成
    test_loader = utils.create_video_dataloader(
        root_path=args.data_root,
        data_list=f"{data_type}_{args.split}.txt",
        batch_size=args.batch_size,
        is_train=False,
        num_worker=args.num_workers,
        format=expected_format, # モデルが期待する形式を直接指定
    )

    # 3) 推論ループ
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Evaluating", leave=False):
            inputs, targets = batch
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)

            # 4) 出力形式の整形と後処理
            if data_type == "multi_class":
                if isinstance(outputs, (tuple, list)):
                    preds_each = [torch.argmax(o, dim=1, keepdim=True) for o in outputs]
                    pred = torch.cat(preds_each, dim=1)
                else:
                    pred = torch.argmax(outputs.view(outputs.size(0), 3, 3), dim=2)
            else: # multi_label
                pred = (torch.sigmoid(outputs) >= args.threshold).long()

            all_preds.append(pred.cpu().numpy())
            all_labels.append(targets.cpu().numpy())

    # 5) メトリクス計算
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    hamming_score = (all_preds == all_labels).mean() * 100.0
    exact_score = np.all(all_preds == all_labels, axis=1).mean() * 100.0 if all_preds.ndim > 1 else hamming_score

    print(f"    ▶ Hamming Match: {hamming_score:.2f}% | Exact Match: {exact_score:.2f}%")
    return hamming_score, exact_score

def main(args):
    """メイン処理"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    results = []
    backbones_to_run = BACKBONES_TO_TEST.keys() if args.backbone == "all" else [args.backbone]
    heads_to_run = HEAD_CONFIG.keys() if args.head == "all" else [args.head]

    for backbone in backbones_to_run:
        for head in heads_to_run:
            hamming, exact = evaluate_model(backbone, head, args, device)
            if hamming is not None:
                results.append({
                    "Backbone": backbone,
                    "Head": head,
                    "Hamming Match (%)": round(hamming, 2),
                    "Exact Match (%)": round(exact, 2),
                })

    if results:
        df = pd.DataFrame(results)
        print("\n--- 📊 Final Results ---")
        print(df.to_string(index=False))

        output_path = Path(args.output_dir) / f"{args.backbone}" / f"evaluation_results_{args.backbone}_{args.head}_{args.split}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\n✅ Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified evaluation script for weather recognition models.")
    parser.add_argument("--backbone", type=str, default="all", choices=["all"] + list(BACKBONES_TO_TEST.keys()),
                        help="Backbone to evaluate.")
    parser.add_argument("--head", type=str, default="all", choices=["all"] + list(HEAD_CONFIG.keys()),
                        help="Classification head to evaluate.")
    parser.add_argument("--data_root", type=str, default="dataset", help="Path to the dataset root directory.")
    parser.add_argument("--project_root", type=str, default="runs/randaug", help="Root directory of training runs and checkpoints.")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save evaluation results.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "train"], help="Dataset split to evaluate on.")
    parser.add_argument("--optimizer", type=str, default="SGD", help="Optimizer used during training (for checkpoint path).")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for evaluation.")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of data loading workers.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for multi-label classification.")
    
    args = parser.parse_args()
    main(args)