#!/bin/bash
# Run it from inside the project folder:
#     nohup bash run_new.sh > run_new.log 2>&1 &

set -e

echo "===== GPU check ====="
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

echo "===== STL-10 1. Control C (feature KD from the FINE-TUNED teacher) ====="
python run_pipeline_a.py 1.0 finetuned

echo "===== STL-10 2. Control B-unl (logit KD on unlabelled + labelled images) ====="
python run_pipeline_b.py 1.0 4 unl

echo "===== STL-10 3. Attacks on all models (now with C and B-unl) ====="
python evaluate_attacks.py

export DATASET=imagenette

echo "===== Imagenette 1. Scratch, 15% labels (also downloads Imagenette the first time) ====="
python run_scratch.py 0.15

echo "===== Imagenette 2. Pretext teacher (ResNet-50, rotation) ====="
python run_pretext.py resnet50 30000 30

echo "===== Imagenette 3. Pipeline A ====="
python run_pipeline_a.py 0.15

echo "===== Imagenette 4. Pipeline B, T = 4 (also fine-tunes the teacher) ====="
python run_pipeline_b.py 0.15 4

echo "===== Imagenette 5. Control C ====="
python run_pipeline_a.py 0.15 finetuned

echo "===== Imagenette 6. Control B-unl ====="
python run_pipeline_b.py 0.15 4 unl

echo "===== Imagenette 7. Attacks ====="
python evaluate_attacks.py

echo "===== Figures: Imagenette (figures/imagenette/) ====="
python make_figures.py

unset DATASET
echo "===== Figures: STL-10 + the table comparing both datasets (figures/) ====="
python make_figures.py

echo "===== ALL DONE ====="
