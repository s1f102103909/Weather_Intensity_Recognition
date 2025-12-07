#!/usr/bin/env bash
set -euo pipefail

# tsm
#( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone tsm --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format TCHW --epochs 50 \
#  && python test.py --backbone tsm --head mlh ) &&

#( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone tsm --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format TCHW --epochs 50 \
#  && python test.py --backbone tsm --head mcsh ) &&

#( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone tsm --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format TCHW --epochs 50 \
#  && python test.py --backbone tsm --head mcmh ) &&

# --- ここを修正しました ---
( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone tsm --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format TCHW --epochs 50 \
  && python test.py --backbone tsm --head mcmha ) &&

# i3d
( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone i3d --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone i3d --head mlh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone i3d --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone i3d --head mcsh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone i3d --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone i3d --head mcmh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone i3d --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone i3d --head mcmha ) &&

# x3d
( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone x3d --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone x3d --head mlh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone x3d --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone x3d --head mcsh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone x3d --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone x3d --head mcmh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone x3d --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone x3d --head mcmha ) &&

# mvit
( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone mvit --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone mvit --head mlh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone mvit --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone mvit --head mcsh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone mvit --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone mvit --head mcmh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone mvit --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone mvit --head mcmha ) &&

# swin
( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone swin --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone swin --head mlh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone swin --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone swin --head mcsh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone swin --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone swin --head mcmh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone swin --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone swin --head mcmha ) &&

# VideoMAE v2
( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone videomae_v2 --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone videomae_v2 --head mlh ) &&
  
( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone videomae_v2 --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone videomae_v2 --head mcsh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone videomae_v2 --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone videomae_v2 --head mcmh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer3D --backbone videomae_v2 --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format CTHW --epochs 50 \
  && python test.py --backbone videomae_v2 --head mcmha )