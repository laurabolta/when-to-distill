#!/bin/bash
# Run it from inside the project folder:
#     nohup bash run_all.sh > run_all.log 2>&1 &
#follow progress with:  tail -f run_all.log

set -e

echo "===== GPU check ====="
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

# remove old distillation checkpoints, so pipeline A and B are really trained again
# (otherwise the scripts would load them and skip that step)
rm -f outputs/pipelineA_resnet50_kd.pt outputs/teacher_resnet50_frac1.0.pt

echo "===== 1. Scratch baseline, 100% labels ====="
python run_scratch.py 1.0

echo "===== 2. Scratch baseline, 10% labels ====="
python run_scratch.py 0.1

echo "===== 3. Pretext teacher (ResNet-50, rotation) ====="
python run_pretext.py resnet50 30000 30

echo "===== 4. Pipeline A (feature KD, then fine-tuning) ====="
python run_pipeline_a.py 1.0

echo "===== 5. Pipeline B, T = 4 (also fine-tunes the teacher) ====="
python run_pipeline_b.py 1.0 4

echo "===== 6. Pipeline B, T = 1 ====="
python run_pipeline_b.py 1.0 1

echo "===== 7. Pipeline B, T = 20 ====="
python run_pipeline_b.py 1.0 20

echo "===== 8. Adversarial attacks on all models ====="
python evaluate_attacks.py

echo "===== ALL DONE ====="
