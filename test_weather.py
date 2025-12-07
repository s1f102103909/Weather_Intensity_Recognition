# test.py (天候タイプ別分析対応版) 天候分析のため
import os
import argparse
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score # 正解率計算のため追加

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
    "eva02": ("Recognizer2D", "TCHW"), # eva -> eva02 に変更する場合
}

# ヘッド名 -> (出力ラベル数, データセット種別)
HEAD_CONFIG = {
    "mlh":   (7, "multi_label"),
    "mcsh":  (9, "multi_class"),
    "mcmh":  (3, "multi_class"),
    "mcmha": (3, "multi_class"),
}

# 天候タイプの定義 (multi_classの出力順に合わせる)
WEATHER_TYPES = ["Rain", "Fog", "Snow"]

# ===============================

def load_model(backbone_name: str, head_name: str, device: torch.device):
    """モデルを生成し、指定されたデバイスに配置します。"""
    recognizer_type, _ = BACKBONES_TO_TEST[backbone_name]
    num_labels, _ = HEAD_CONFIG[head_name]

    model_class = getattr(models, recognizer_type)
    model = model_class(
        backbone=backbone_name,
        cls_head=head_name,
        num_labels=num_labels,
        dropout_rate=0.0,
        is_3d=True, # 分類ヘッドは常に3Dプーリングモード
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

# --- ★★★ 天候タイプ別の評価関数を新設 ★★★ ---
def evaluate_model_per_weather(model, backbone_name, head_name, weather_type, args, device):
    """指定されたモデルと天候タイプで評価を実行します。"""
    _, expected_format = BACKBONES_TO_TEST[backbone_name]
    num_labels, data_type = HEAD_CONFIG[head_name]

    # --- データローダを天候タイプ別に変更 ---
    weather_list_file = f"{weather_type.lower()}_{args.split}.txt"
    weather_data_path = Path(args.data_root) / "labels" / weather_list_file
    if not weather_data_path.exists():
        print(f"⚠️ Weather specific list file not found: {weather_data_path}, skipping {weather_type}.")
        return None

    # Multi-labelモデルは天候別ファイルでは評価できないためスキップ
    if data_type == "multi_label":
        print(f"⚠️ Multi-label model ({head_name}) cannot be evaluated with weather-specific file, skipping {weather_type}.")
        return None

    print(f"    ▶ Evaluating for {weather_type}...")
    test_loader = utils.create_video_dataloader(
        root_path=args.data_root,
        data_list=weather_list_file, # 天候別ファイルを指定
        batch_size=args.batch_size,
        is_train=False,
        num_worker=args.num_workers,
        format=expected_format,
    )
    # ------------------------------------

    all_preds_weather, all_labels_weather = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"  {weather_type}", leave=False):
            inputs, targets = batch # targetsはこの天候の強度(0,1,2)のみを持つ
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True) # (B,) の形状

            outputs = model(inputs) # モデルは通常通り Rain/Fog/Snow 全ての強度を出力

            # --- 予測結果から該当天候の強度を抽出 ---
            weather_idx = WEATHER_TYPES.index(weather_type) # Rain=0, Fog=1, Snow=2

            if data_type == "multi_class":
                if isinstance(outputs, (tuple, list)): # MCMH, MCMHA
                    # 対応するヘッドの出力を取得
                    pred_weather = torch.argmax(outputs[weather_idx], dim=1)
                else: # MCSH ([B, 9] or [B, 3, 3])
                    # 9次元出力を(B, 3, 3)に変形し、該当天候の予測を取得
                    outputs_reshaped = outputs.view(outputs.size(0), 3, 3)
                    pred_weather = torch.argmax(outputs_reshaped[:, weather_idx, :], dim=1)

            # multi_labelの場合は上でスキップされるので考慮不要
            # else:
            #     # Multi-labelモデルの出力をどう天候別評価に使うかは別途定義が必要
            #     pred_weather = torch.tensor([-1] * targets.size(0)) # 仮

            all_preds_weather.append(pred_weather.cpu().numpy())
            all_labels_weather.append(targets.cpu().numpy())
            # ---------------------------------------

    # --- 正解率を計算 ---
    if not all_preds_weather:
        return None

    all_preds_weather = np.concatenate(all_preds_weather, axis=0)
    all_labels_weather = np.concatenate(all_labels_weather, axis=0)

    accuracy = accuracy_score(all_labels_weather, all_preds_weather) * 100.0
    print(f"      Accuracy for {weather_type}: {accuracy:.2f}%")
    return accuracy
    # ------------------

def main(args):
    """メイン処理"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    results_per_weather = [] # 天候別の結果を格納するリスト
    backbones_to_run = BACKBONES_TO_TEST.keys() if args.backbone == "all" else [args.backbone]
    heads_to_run = HEAD_CONFIG.keys() if args.head == "all" else [args.head]

    for backbone in backbones_to_run:
        for head in heads_to_run:
            # Multi-labelヘッドは天候別評価ができないためスキップ
            if HEAD_CONFIG[head][1] == "multi_label":
                print(f"\n--- Skipping {backbone.upper()} + {head.upper()} (Multi-label model) ---")
                continue

            print(f"\n--- 🔍 Evaluating {backbone.upper()} + {head.upper()} ---")

            # モデル作成 & 重みロード (ループの外で一度だけ行う)
            model = load_model(backbone, head, device)
            ckpt_path = Path(args.project_root) / f"{backbone}_{head}_{args.optimizer}" / "ckpt" / "best_val.pth"
            if not load_checkpoint_if_exists(model, ckpt_path, device):
                continue # チェックポイントがなければ次のモデルへ

            # --- 天候タイプごとに評価を実行 ---
            weather_accuracies = {"Backbone": backbone, "Head": head}
            valid_evaluation = False
            for weather_type in WEATHER_TYPES:
                accuracy = evaluate_model_per_weather(model, backbone, head, weather_type, args, device)
                if accuracy is not None:
                    weather_accuracies[f"{weather_type} Acc (%)"] = round(accuracy, 2)
                    valid_evaluation = True
                else:
                    weather_accuracies[f"{weather_type} Acc (%)"] = float('nan') # 評価できなかった場合はNaN

            if valid_evaluation:
                results_per_weather.append(weather_accuracies)
            # ---------------------------------
            del model # メモリ解放
            torch.cuda.empty_cache()

    if results_per_weather:
        df_weather = pd.DataFrame(results_per_weather)
        print("\n--- 📊 Final Results per Weather Type ---")
        print(df_weather.to_string(index=False))

        # 結果をCSVに保存
        output_path = Path(args.output_dir) / f"{args.backbone}" / f"weather_specific_results_{args.backbone}_{args.head}_{args.split}.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_weather.to_csv(output_path, index=False)
        print(f"\n✅ Weather-specific results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weather-specific evaluation script.")
    # (引数の定義は変更なし)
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
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for multi-label classification (unused in this script).")

    args = parser.parse_args()
    main(args)