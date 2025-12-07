#!/usr/bin/env bash
set -euo pipefail

# eva02
#( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone eva02 --head mlh --num_labels 7 --data_root=dataset --data_type multi_label --bs 4 --nw 16 --format TCHW --epochs 50 \
#  && python test.py --backbone eva02 --head mlh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone eva02 --head mcsh --num_labels 9 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format TCHW --epochs 50 \
  && python test.py --backbone eva02 --head mcsh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone eva02 --head mcmh --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format TCHW --epochs 50 \
  && python test.py --backbone eva02 --head mcmh ) &&

( accelerate launch --num_processes 4 train.py --recognizer Recognizer2D --backbone eva02 --head mcmha --num_labels 3 --data_root=dataset --data_type multi_class --bs 4 --nw 16 --format TCHW --epochs 50 \
  && python test.py --backbone eva02 --head mcmha )