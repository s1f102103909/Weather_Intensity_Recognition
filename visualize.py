# visualize.py
import os
import argparse
from pathlib import Path
from collections import OrderedDict
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
import cv2 # OpenCV for visualization
import matplotlib.pyplot as plt
from PIL import Image

import models
import utils
from utils.dataloaders import get_test_transform # Transformation function

# --- 設定 (test.py/find_misclassified.py と同様) ---
BACKBONES_TO_TEST = {
    "tsm": ("Recognizer2D", "TCHW"),
    "x3d": ("Recognizer3D", "CTHW"),
    "i3d": ("Recognizer3D", "CTHW"),
    "mvit": ("Recognizer3D", "CTHW"),
    "swin": ("Recognizer3D", "CTHW"),
    "videomae_v2": ("Recognizer3D", "CTHW"),
    "eva02": ("Recognizer2D", "TCHW"),   # eva02 -> eva に合わせる場合
}
HEAD_CONFIG = {
    "mlh":   (7, "multi_label"),
    "mcsh":  (9, "multi_class"),
    "mcmh":  (3, "multi_class"),
    "mcmha": (3, "multi_class"),
}
# ----------------------------------------------------

# --- グローバル変数 ---
intermediate_outputs = {} # フックで取得した出力を格納する辞書
hook_handles = []         # 登録したフックのハンドル
# --------------------

def get_hook(name):
    """指定された名前のレイヤー出力をキャプチャするフック関数を生成"""
    def hook(model, input, output):
        # --- ★★★ ここから修正 ★★★ ---
        # MViTのように出力がタプルの場合に対応
        if isinstance(output, tuple):
            # 最初の要素が目的のテンソルであると仮定
            tensor_to_save = output[0]
        else:
            # 通常のテンソル出力の場合
            tensor_to_save = output

        # detach().cpu() でGPUメモリから切り離し、CPUに移す
        intermediate_outputs[name] = tensor_to_save.detach().cpu()
        # --- ★★★ ここまで修正 ★★★ ---
    return hook

def register_hooks(model, layer_name):
    """指定された名前のレイヤーにフックを登録"""
    global hook_handles
    # 既存のフックがあれば削除
    for handle in hook_handles:
        handle.remove()
    hook_handles.clear()
    intermediate_outputs.clear()

    target_layer = None
    # ドット(.)区切りでネストされたモジュールを探す
    current_module = model
    try:
        for part in layer_name.split('.'):
            current_module = getattr(current_module, part)
        target_layer = current_module
    except AttributeError:
        print(f"❌ Error: Layer '{layer_name}' not found in the model.")
        print("Available top-level layers:", [name for name, _ in model.named_children()])
        return False

    if target_layer:
        handle = target_layer.register_forward_hook(get_hook(layer_name))
        hook_handles.append(handle)
        print(f"✅ Hook registered for layer: {layer_name}")
        return True
    return False

def load_model_and_checkpoint(backbone_name: str, head_name: str, args, device: torch.device):
    """モデル生成、チェックポイントロード、フック登録を行う"""
    recognizer_type, _ = BACKBONES_TO_TEST[backbone_name]
    num_labels, data_type = HEAD_CONFIG[head_name]

    model_class = getattr(models, recognizer_type)
    model = model_class(
        backbone=backbone_name,
        cls_head=head_name,
        num_labels=num_labels,
        dropout_rate=0.0,
        is_3d=True, # 分類ヘッドは常に3Dプーリングモード
    ).to(device).eval()

    ckpt_path = Path(args.project_root) / f"{backbone_name}_{head_name}_{args.optimizer}" / "ckpt" / "best_val.pth"
    if not ckpt_path.is_file():
        print(f"⚠️ Checkpoint not found at {ckpt_path}. Cannot proceed.")
        return None

    try:
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = ckpt.get("state_dict", ckpt)
        new_state_dict = OrderedDict((k.replace("module.", ""), v) for k, v in state_dict.items())
        model.load_state_dict(new_state_dict, strict=True)
        print(f"✅ Checkpoint loaded from {ckpt_path}")
    except Exception as e:
        print(f"❌ Failed to load checkpoint from {ckpt_path}. Error: {e}")
        return None

    # --- デフォルトの可視化対象レイヤーを設定 ---
    default_layers = {
        "eva02": "backbone.backbone.blocks.11", # EVA-02 Small の最終ブロック
        "mvit": "backbone.blocks.15", # MViTv2-S の最終ブロック
        "videomae_v2": "backbone.videomae.encoder.layer.11", # VideoMAE-Small の最終ブロック
        # 他のモデルも同様に追加可能 (例: Swin -> backbone.layers.3.blocks.1)
    }
    target_layer_name = args.layer_name if args.layer_name else default_layers.get(backbone_name)
    if not target_layer_name:
         print(f"❌ Error: Default layer for '{backbone_name}' not defined. Please specify --layer_name.")
         return None
    # -------------------------------------------

    if not register_hooks(model, target_layer_name):
        return None

    return model

def load_and_preprocess_video(filename: str, data_root: str, expected_format: str, num_frames: int = 16):
    """指定されたファイル名の動画クリップをロードし、前処理を行う"""
    video_path = Path(data_root) / "images" / filename
    if not video_path.is_dir():
         print(f"❌ Error: Directory with frames not found: {video_path}")
         print("This script currently requires frames to be pre-extracted.")
         return None, None

    image_tmpl = 'img_{:03d}.jpg'
    frames = []
    frame_indices = list(range(1, num_frames + 1)) 

    actual_frames_found = 0
    for i in frame_indices:
        img_path = video_path / image_tmpl.format(i)
        if img_path.is_file():
            img = Image.open(img_path).convert('RGB')
            frames.append(img)
            actual_frames_found += 1
        else:
            if frames:
                frames.append(frames[-1].copy())
            else:
                 print(f"❌ Error: No frames found in {video_path}")
                 return None, None

    if actual_frames_found == 0 : return None, None
    print(f"🎞️ Loaded {actual_frames_found} frames from {video_path}")

    original_frames_pil = [f.copy() for f in frames]

    # --- ★★★ ここから修正 ★★★ ---
    transform = get_test_transform(format="CTHW") # TransformはCTHWで実行

    # PILリスト -> (T, H, W, C) NumPy配列
    frames_np = [np.array(f) for f in frames]
    # NumPy配列 -> (C, T, H, W) Tensor (Transform適用のため)
    frames_tensor_cthw = torch.from_numpy(np.stack(frames_np)).permute(3, 0, 1, 2) 

    # Transformを適用 (入力はCTHW)
    inputs_cthw = transform(frames_tensor_cthw) 

    # バッチ次元を追加
    inputs_cthw = inputs_cthw.unsqueeze(0) # (1, C, T, H, W)

    # モデルが期待する形式に最終調整
    if expected_format == "TCHW":
        inputs = inputs_cthw.permute(0, 2, 1, 3, 4) # (1, T, C, H, W)
    else: # CTHW
        inputs = inputs_cthw # そのまま
    # --- ★★★ ここまで修正 ★★★ ---

    return inputs, original_frames_pil

def visualize_feature_map(feature_map_tensor: torch.Tensor, original_frames_pil: list, output_dir: Path, filename_prefix: str, backbone_name: str):
    """特徴マップをヒートマップとして可視化し、元のフレームに重ねて保存"""
    if not feature_map_tensor.is_cuda:
        feature_map_tensor = feature_map_tensor
    else:
        warnings.warn("Feature map tensor is unexpectedly on CUDA, moving to CPU.")
        feature_map_tensor = feature_map_tensor.cpu()

    B = 1 # Assuming batch size is always 1 for visualization
    T_input = len(original_frames_pil)
    feature_map_tensor_reshaped = None # Initialize

    # --- ★★★ モデル別の形状処理を完全に分離 ★★★ ---
    if feature_map_tensor.dim() == 3: # Transformer block output (B or B*T, N_tokens [+1], C)

        if backbone_name == "mvit":
            # MViT block 15 output: (B, N_tokens + 1, C)
            # N_tokens = T_feat * H_patch * W_patch = 8 * 7 * 7 = 392
            B_out, N_with_cls, C = feature_map_tensor.shape
            T_feat, H_patch, W_patch = 8, 7, 7
            expected_N_with_cls = T_feat * H_patch * W_patch + 1
            if B_out != B or N_with_cls != expected_N_with_cls:
                 print(f"❌ Error: Unexpected shape for MViT: {feature_map_tensor.shape}")
                 return
            image_tokens = feature_map_tensor[:, 1:, :] # (B, N_tokens, C)
            feature_map_tensor_reshaped = image_tokens.reshape(B, T_feat, H_patch, W_patch, C)

        elif backbone_name == "eva02":
             # EVA-02 block 11 output: (B*T, N_patch + 1, C)
             BT, N_with_cls, C = feature_map_tensor.shape
             T_feat = T_input
             patch_size = 14
             H_patch = W_patch = 224 // patch_size # -> 16
             expected_N_with_cls = H_patch * W_patch + 1
             if BT != B * T_input or N_with_cls != expected_N_with_cls:
                  print(f"❌ Error: Unexpected shape for EVA-02: {feature_map_tensor.shape}")
                  return
             image_tokens = feature_map_tensor[:, 1:, :] # (B*T, N_patch, C)
             # (B*T, N_patch, C) -> (B*T, H, W, C) -> (B, T, H, W, C)
             feature_map_spatial = image_tokens.reshape(BT, H_patch, W_patch, C)
             feature_map_tensor_reshaped = feature_map_spatial.view(B, T_feat, H_patch, W_patch, C)

        elif backbone_name == "videomae_v2":
             # VideoMAE encoder layer 11 output: (B, T*H*W, C) - NO CLS
             B_out, N, C = feature_map_tensor.shape
             T_feat, H_patch, W_patch = 8, 14, 14
             expected_N = T_feat * H_patch * W_patch
             if B_out != B or N != expected_N:
                  print(f"❌ Error: Unexpected shape for VideoMAE: {feature_map_tensor.shape}")
                  return
             image_tokens = feature_map_tensor # (B, N, C)
             feature_map_tensor_reshaped = image_tokens.reshape(B, T_feat, H_patch, W_patch, C)

        # Add more backbone-specific shapes here if needed

        else:
            print(f"❌ Error: Visualization logic for backbone '{backbone_name}' not defined for 3D tensor.")
            return

    elif feature_map_tensor.dim() == 5: # CNN output (B, C, T, H, W)
        B_out, C, T_feat, H_patch, W_patch = feature_map_tensor.shape
        if B_out != B:
             print(f"❌ Error: Unexpected batch size for 5D tensor: {feature_map_tensor.shape}")
             return
        feature_map_tensor_reshaped = feature_map_tensor.permute(0, 2, 3, 4, 1) # -> (B, T, H, W, C)

    else:
        print(f"❌ Error: Unsupported feature map dimension: {feature_map_tensor.dim()}")
        return
    # --- ★★★ モデル別処理ここまで ★★★ ---

    # --- Visualization loop (common logic) ---
    if feature_map_tensor_reshaped is None: return # Error occurred in reshaping

    _, T_feat, H_patch, W_patch, _ = feature_map_tensor_reshaped.shape # Get dimensions after reshaping

    if T_feat != T_input:
        feature_map_temporal_upscaled = F.interpolate(
            feature_map_tensor_reshaped.permute(0, 4, 1, 2, 3), # (B, C, T_feat, H, W)
            size=(T_input, H_patch, W_patch),
            mode='trilinear',
            align_corners=False
        ).permute(0, 2, 3, 4, 1) # (B, T_input, H, W, C)
    else:
        feature_map_temporal_upscaled = feature_map_tensor_reshaped

    for t in range(T_input):
        frame_feature = feature_map_temporal_upscaled[0, t, :, :, :] # (H, W, C)
        heatmap = frame_feature.mean(dim=-1).numpy() # (H, W)

        original_frame_pil = original_frames_pil[t]
        original_frame_cv = cv2.cvtColor(np.array(original_frame_pil), cv2.COLOR_RGB2BGR)
        h, w, _ = original_frame_cv.shape
        heatmap_resized = cv2.resize(heatmap, (w, h))

        heatmap_normalized = cv2.normalize(heatmap_resized, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        heatmap_colored = cv2.applyColorMap(heatmap_normalized, cv2.COLORMAP_JET)

        alpha = 0.5
        overlay = cv2.addWeighted(original_frame_cv, 1 - alpha, heatmap_colored, alpha, 0)

        output_filename = output_dir / f"{filename_prefix}_frame{t:03d}_heatmap.jpg"
        cv2.imwrite(str(output_filename), overlay)

    print(f"✅ Heatmaps saved to {output_dir}")

# --- main function (no changes needed from previous version) ---
def main(args):
    """メイン処理"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.backbone not in BACKBONES_TO_TEST or args.head not in HEAD_CONFIG:
        print(f"❌ Error: Invalid backbone or head specified.")
        return
    if not args.filename:
        print(f"❌ Error: Please specify the video clip filename using --filename.")
        return

    model = load_model_and_checkpoint(args.backbone, args.head, args, device)
    if model is None:
        return

    _, expected_format = BACKBONES_TO_TEST[args.backbone]
    inputs, original_frames_pil = load_and_preprocess_video(
        args.filename, args.data_root, expected_format
    )
    if inputs is None:
        return

    print(f"🧠 Performing inference for {args.filename}...")
    with torch.no_grad():
        outputs = model(inputs.to(device))

    print(f"🔍 Intermediate outputs captured: {list(intermediate_outputs.keys())}")

    default_layers = {
        "eva02": "backbone.backbone.blocks.11",
        "mvit": "backbone.blocks.15",
        "videomae_v2": "backbone.videomae.encoder.layer.11",
    }
    target_layer_name = args.layer_name if args.layer_name else default_layers.get(args.backbone)

    if not target_layer_name:
         print(f"❌ Error: Default layer for '{args.backbone}' not defined. Please specify --layer_name.")
         return

    if target_layer_name in intermediate_outputs:
        feature_map = intermediate_outputs[target_layer_name]
        print(f"🖼️ Visualizing feature map from layer '{target_layer_name}' (shape: {feature_map.shape})...")

        output_dir = Path(args.output_dir) / args.backbone / args.head / args.filename
        output_dir.mkdir(parents=True, exist_ok=True)

        visualize_feature_map(feature_map, original_frames_pil, output_dir, f"{args.backbone}_{args.head}", args.backbone) # Pass args.backbone
    else:
        print(f"❌ Error: Could not find captured output for layer '{target_layer_name}'.")

# (Keep __main__ block the same)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize intermediate features of video models.")
    parser.add_argument("--backbone", type=str, required=True, choices=list(BACKBONES_TO_TEST.keys()),
                        help="Backbone model name.")
    parser.add_argument("--head", type=str, required=True, choices=list(HEAD_CONFIG.keys()),
                        help="Classification head name.")
    parser.add_argument("--filename", type=str, required=True,
                        help="Filename of the video clip directory (e.g., '0a8f3b2e_0hr_00min_02sec_0')")
    parser.add_argument("--data_root", type=str, default="dataset",
                        help="Path to the dataset root directory.")
    parser.add_argument("--project_root", type=str, default="runs/randaug",
                        help="Root directory of training runs and checkpoints.")
    parser.add_argument("--optimizer", type=str, default="SGD",
                        help="Optimizer used during training (for checkpoint path).")
    parser.add_argument("--output_dir", type=str, default="visualizations",
                        help="Directory to save visualization results.")
    parser.add_argument("--layer_name", type=str, default=None,
                        help="Specific layer name to visualize (e.g., 'backbone.blocks.11'). Defaults vary by model.")

    args = parser.parse_args()
    main(args)