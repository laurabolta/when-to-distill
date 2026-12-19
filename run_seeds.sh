#!/bin/bash
# Run it from inside the project folder, one dataset at a time:
#     nohup bash run_seeds.sh stl10 > run_seeds_stl10.log 2>&1 &
#     nohup bash run_seeds.sh imagenette > run_seeds_imagenette.log 2>&1 &   (optional, if there is time)

set -e

DATASET_ARG=${1:-stl10}
export DATASET=$DATASET_ARG

if [ "$DATASET" = "stl10" ]; then
    FRAC=1.0
    PRETEXT_EPOCHS=30
elif [ "$DATASET" = "imagenette" ]; then
    FRAC=0.15
    PRETEXT_EPOCHS=120
else
    echo "Unknown dataset: $DATASET (use stl10 or imagenette)"; exit 1
fi

echo "===== GPU check ====="
python -c "import torch; print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

for SEED in 1 2; do
    export TRAIN_SEED=$SEED
    echo "################ $DATASET, seed $SEED ################"

    echo "===== seed $SEED: 1. Scratch ====="
    python run_scratch.py $FRAC

    echo "===== seed $SEED: 2. Pretext teacher ($PRETEXT_EPOCHS epochs) ====="
    python run_pretext.py resnet50 30000 $PRETEXT_EPOCHS

    echo "===== seed $SEED: 3. Pipeline A ====="
    python run_pipeline_a.py $FRAC

    echo "===== seed $SEED: 4. Pipeline B, T = 4 (also fine-tunes the teacher) ====="
    python run_pipeline_b.py $FRAC 4

    echo "===== seed $SEED: 5. Control C ====="
    python run_pipeline_a.py $FRAC finetuned

    echo "===== seed $SEED: 6. Control B-unl ====="
    python run_pipeline_b.py $FRAC 4 unl
done

echo "===== ALL SEEDS DONE. Now run: DATASET=$DATASET python make_stats.py ====="
