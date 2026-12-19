#!/bin/bash
# Run it from inside the project folder:
#     nohup bash run_imagenette_v2.sh > run_imagenette_v2.log 2>&1 &

set -e
export DATASET=imagenette

echo "===== Moving the old Imagenette results to outputs/imagenette_pretext30/ ====="
mkdir -p outputs/imagenette_pretext30
for f in outputs/imagenette/*; do
    case "$(basename "$f")" in
        scratch_*) ;;
        *) mv "$f" outputs/imagenette_pretext30/ ;;
    esac
done

echo "===== 1. Pretext teacher, 120 epochs ====="
python run_pretext.py resnet50 30000 120

echo "===== 2. Pipeline A ====="
python run_pipeline_a.py 0.15

echo "===== 3. Pipeline B, T = 4 (also fine-tunes the teacher) ====="
python run_pipeline_b.py 0.15 4

echo "===== 4. Control C ====="
python run_pipeline_a.py 0.15 finetuned

echo "===== 5. Control B-unl ====="
python run_pipeline_b.py 0.15 4 unl

echo "===== 6. Attacks ====="
python evaluate_attacks.py

echo "===== 7. Figures: Imagenette, then STL-10 (for the table comparing both) ====="
python make_figures.py
unset DATASET
python make_figures.py

echo "===== ALL DONE ====="
