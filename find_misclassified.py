# find_misclassified.py
import os
import argparse
from pathlib import Path
from collections import OrderedDict, defaultdict # defaultdictを追加
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
# sklearnは不要なので削除 or コメントアウト
# from sklearn.metrics import accuracy_score

import models
import utils # utils.VideoRecordも使うのでインポートを確認
from utils.dataloaders import get_test_transform

# ===== 設定 (test.pyと同じ) =====
BACKBONES_TO_TEST = {
    "tsm": ("Recognizer2D", "TCHW"),
    "x3d": ("Recognizer3D", "CTHW"),
    "i3d": ("Recognizer3D", "CTHW"),
    "mvit": ("Recognizer3D", "CTHW"),
    "swin": ("Recognizer3D", "CTHW"),
    "videomae_v2": ("Recognizer3D", "CTHW"),
    "eva02": ("Recognizer2D", "TCHW"),
}
HEAD_CONFIG = {
    "mlh":   (7, "multi_label"),
    "mcsh":  (9, "multi_class"),
    "mcmh":  (3, "multi_class"),
    "mcmha": (3, "multi_class"),
}
WEATHER_TYPES = ["Rain", "Fog", "Snow"]
# ===============================

# --- モデルロード関数 (test.pyと同じ) ---
def load_model(backbone_name: str, head_name: str, device: torch.device):
    # (test.pyからそのままコピー)
    recognizer_type, _ = BACKBONES_TO_TEST[backbone_name]
    num_labels, _ = HEAD_CONFIG[head_name]
    model_class = getattr(models, recognizer_type)
    model = model_class(
        backbone=backbone_name,
        cls_head=head_name,
        num_labels=num_labels,
        dropout_rate=0.0,
        is_3d=True,
    )
    return model.to(device).eval()

def load_checkpoint_if_exists(model, ckpt_path: Path, device: torch.device) -> bool:
    # (test.pyからそのままコピー)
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

# --- ★★★ 誤分類サンプルを記録する関数 ★★★ ---
def find_misclassified_samples(model, backbone_name, head_name, args, device):
    """指定されたモデルでテストデータ全体を推論し、誤分類されたサンプルを記録します。"""
    _, expected_format = BACKBONES_TO_TEST[backbone_name]
    num_labels, data_type = HEAD_CONFIG[head_name]

    misclassified_list = [] # 誤分類サンプルを格納するリスト

    # --- データローダ作成 (test.pyと同様だが、ファイルパスも取得できるように改造) ---
    list_file_path = Path(args.data_root) / "labels" / f"{data_type}_{args.split}.txt"
    if not list_file_path.exists():
        print(f"⚠️ List file not found: {list_file_path}, skipping.")
        return []

    # utils.dataset.VideoDataSet を直接使う（ファイルパス取得のため）
    dataset = utils.VideoDataSet(
        root_path=args.data_root,
        list_file=f"{data_type}_{args.split}.txt",
        num_frames=16, # フレーム数はモデルに合わせて調整が必要な場合あり
        image_tmpl='img_{:03d}.jpg', # プロジェクトの仕様に合わせる
        transform=get_test_transform(format=expected_format), # test.pyのローダ設定に合わせる
        train_mode=False,
        remove_missing=False # テスト時は欠損を除かない方が良いかも
    )
    # ヘッダー行をスキップする修正が utils/dataset.py に適用されているか確認
    if dataset.video_list and dataset.video_list[0].path == 'filename':
         print("⚠️ Header row detected in dataset list, please ensure dataset.py skips it.")
         # 必要であれば dataset.video_list = dataset.video_list[1:] のような処理を追加

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False, # テスト時はシャッフルしない
        num_workers=args.num_workers,
        pin_memory=True
    )
    # --------------------------------------------------------------------

    print(f"\n--- 🔍 Finding misclassified samples for {backbone_name.upper()} + {head_name.upper()} ---")
    file_index = 0 # データローダーのインデックスとファイルリストのインデックスを合わせる
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f"Inferring", leave=False):
            inputs, targets = batch
            inputs = inputs.to(device, non_blocking=True)
            targets_cpu = targets.cpu().numpy() # 正解ラベル (CPU上)

            outputs = model(inputs)

            # --- 予測と正解を比較し、間違っていたら記録 ---
            if data_type == "multi_class":
                if isinstance(outputs, (tuple, list)): # MCMH, MCMHA
                    preds_each = [torch.argmax(o, dim=1) for o in outputs]
                    preds_gpu = torch.stack(preds_each, dim=1) # (B, 3)
                else: # MCSH ([B, 9] or [B, 3, 3])
                    preds_gpu = torch.argmax(outputs.view(outputs.size(0), 3, 3), dim=2) # (B, 3)
                
                preds_cpu = preds_gpu.cpu().numpy()
                
                # バッチ内の各サンプルについてチェック
                for i in range(inputs.size(0)):
                    # Exact Matchで比較
                    if not np.array_equal(preds_cpu[i], targets_cpu[i]):
                        video_record = dataset.video_list[file_index + i]
                        misclassified_list.append({
                            "Backbone": backbone_name,
                            "Head": head_name,
                            "Filename": video_record.path,
                            "Prediction": list(preds_cpu[i]), # numpy arrayをリストに変換
                            "GroundTruth": list(targets_cpu[i]), # numpy arrayをリストに変換
                        })

            elif data_type == "multi_label":
                preds_gpu = (torch.sigmoid(outputs) >= args.threshold).long()
                preds_cpu = preds_gpu.cpu().numpy()

                # バッチ内の各サンプルについてチェック
                for i in range(inputs.size(0)):
                    # Exact Matchで比較
                    if not np.array_equal(preds_cpu[i], targets_cpu[i]):
                        video_record = dataset.video_list[file_index + i]
                        misclassified_list.append({
                            "Backbone": backbone_name,
                            "Head": head_name,
                            "Filename": video_record.path,
                            "Prediction": list(preds_cpu[i]),
                            "GroundTruth": list(targets_cpu[i]),
                        })
            # -------------------------------------------
            file_index += inputs.size(0) # ファイルインデックスを更新

    print(f"    ▶ Found {len(misclassified_list)} misclassified samples.")
    return misclassified_list

# --- ★★★ メイン処理を誤分類サンプル特定用に変更 ★★★ ---
def main(args):
    """メイン処理"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_misclassified = [] # 全モデルの誤分類結果を格納
    backbones_to_run = BACKBONES_TO_TEST.keys() if args.backbone == "all" else [args.backbone]
    heads_to_run = HEAD_CONFIG.keys() if args.head == "all" else [args.head]

    for backbone in backbones_to_run:
        for head in heads_to_run:
            # モデル作成 & 重みロード
            model = load_model(backbone, head, device)
            ckpt_path = Path(args.project_root) / f"{backbone}_{head}_{args.optimizer}" / "ckpt" / "best_val.pth"
            if not load_checkpoint_if_exists(model, ckpt_path, device):
                continue

            # 誤分類サンプルを特定
            misclassified = find_misclassified_samples(model, backbone, head, args, device)
            all_misclassified.extend(misclassified)

            del model # メモリ解放
            torch.cuda.empty_cache()

    if all_misclassified:
        df_misclassified = pd.DataFrame(all_misclassified)
        print("\n--- 📊 Misclassified Samples Summary ---")

        # ファイル名ごとに誤分類回数を集計
        misclassification_counts = df_misclassified['Filename'].value_counts()
        print("\nTop 10 most frequently misclassified files:")
        print(misclassification_counts.head(10).to_string())

        # 結果をCSVに保存
        output_path = Path(args.output_dir) / f"{args.backbone}" / f"misclassified_{args.backbone}_{args.head}_{args.split}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_misclassified.to_csv(output_path, index=False)
        print(f"\n✅ Detailed misclassification list saved to {output_path}")

        # 集計結果も保存（オプション）
        counts_output_path = Path(args.output_dir) / f"{args.backbone}" / f"misclassified_counts_{args.backbone}_{args.head}_{args.split}.csv"
        misclassification_counts.to_csv(counts_output_path, header=['misclassification_count'])
        print(f"✅ Misclassification counts saved to {counts_output_path}")

    else:
        print("\nNo misclassified samples found or no models evaluated.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find misclassified samples for weather recognition models.")
    # (引数の定義はtest.pyと同じ)
    parser.add_argument("--backbone", type=str, default="all", choices=["all"] + list(BACKBONES_TO_TEST.keys()),
                        help="Backbone to evaluate.")
    parser.add_argument("--head", type=str, default="all", choices=["all"] + list(HEAD_CONFIG.keys()),
                        help="Classification head to evaluate.")
    parser.add_argument("--data_root", type=str, default="dataset", help="Path to the dataset root directory.")
    parser.add_argument("--project_root", type=str, default="runs/randaug", help="Root directory of training runs and checkpoints.")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save misclassification results.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "train"], help="Dataset split to analyze.")
    parser.add_argument("--optimizer", type=str, default="SGD", help="Optimizer used during training (for checkpoint path).")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for inference.")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of data loading workers.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for multi-label classification.")

    args = parser.parse_args()
    main(args)