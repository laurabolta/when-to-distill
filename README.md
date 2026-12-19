# When to Distill?

Group project for the subject **Advanced Machine Learning** (Universitat Autònoma de Barcelona, 2026-27).

Authors: **Laura Boltà** and **Agustina Lazzati**

## What is this project about?

We want a **small** model that works well when we have **few labels**, and that is **hard to fool** with adversarial attacks.

To do this we use three things that we saw in class:

- **Self-supervised learning**: we train a big model without labels. The model has to guess how much an image was rotated (0°, 90°, 180° or 270°). This is called a pretext task.
- **Knowledge distillation** : a small model (the student) learns from the big model (the teacher).
- **Adversarial attacks**: we attack every model with FGSM and PGD to see how easy it is to fool.

Our question is: **should the student learn from the teacher before or after the teacher is fine-tuned on the labels?**

## The models

The teacher is a **ResNet-50** (23.5 M parameters) and the student is a **ResNet-18** (11.2 M parameters). All models start from random weights.

| Model | What it does |
|---|---|
| Scratch | ResNet-18 trained only with the labels. No teacher. |
| Pipeline A | The student copies the **features** of the rotation teacher on unlabelled images, and then it is fine-tuned on the labels. |
| Pipeline B | The teacher is fine-tuned first. Then the student copies its **predictions** on the labelled images (like in P5). We try T = 1, 4 and 20. |
| Control C | Like A, but the student copies the features of the **fine-tuned** teacher. |
| Control B-unl | Like B, but the student also learns from the teacher on the **unlabelled** images first. |
| Teacher | The ResNet-50 after the rotation task and the fine-tuning. |

A and B change more than one thing at the same time, so we added C and B-unl. Each pair changes only one thing:

- A vs C: the teacher (rotation teacher or fine-tuned teacher)
- C vs B-unl: what the student copies (features or predictions)
- B-unl vs B: using the unlabelled images or not

<img width="731" height="932" alt="image" src="https://github.com/user-attachments/assets/56a174f8-c3e2-4e5f-9b79-5373a6289497" />


## Datasets

- **STL-10**: 96×96 images, 10 classes. We use 4,500 labelled images, 30,000 unlabelled images and 8,000 test images.
- **Imagenette**: 160×160 images, 10 classes from ImageNet. We use 15% of the labels, so the ratio of labelled and unlabelled images is similar to STL-10.

You do not need to download the data yourself. The code downloads it the first time it runs.

## Main results

We trained the main models with **3 different seeds** (0, 1 and 2). The tables show the **mean ± standard deviation** over the 3 seeds. Robustness is the accuracy under a PGD attack with ε = 2/255 (1,000 test images).

**STL-10**

| Model | Test accuracy | Accuracy under PGD |
|---|---|---|
| Scratch | 73.2 ± 0.6 | 25.4 ± 2.3 |
| Pipeline A | 78.3 ± 1.2 | 19.8 ± 2.1 |
| Pipeline B (T = 4) | 75.6 ± 0.2 | 25.8 ± 1.7 |
| Control C | **79.5 ± 0.8** | 24.3 ± 0.9 |
| Control B-unl | **79.4 ± 1.0** | **26.8 ± 0.9** |
| Teacher | 77.9 ± 1.3 | 14.6 ± 2.2 |

**Imagenette**

| Model | Test accuracy | Accuracy under PGD |
|---|---|---|
| Scratch | 71.4 ± 1.1 | 26.3 ± 0.3 |
| Pipeline A | 72.6 ± 0.8 | 29.8 ± 1.3 |
| Pipeline B (T = 4) | 72.6 ± 0.5 | 24.2 ± 2.2 |
| Control C | 75.0 ± 0.7 | 28.3 ± 1.3 |
| Control B-unl | **75.6 ± 0.2** | **30.3 ± 1.5** |
| Teacher | 74.0 ± 0.5 | 17.9 ± 1.9 |

We also used the **McNemar test** to check if the differences between two models are real or just noise. What we found:

1. **The unlabelled images are what makes the student more accurate.** B-unl is better than B in all 3 seeds on both datasets. This is why A was more accurate than B, not the order of distillation.
2. **The teacher is the easiest model to fool.** It is less robust than Scratch in all 3 seeds on both datasets.
3. **On STL-10, copying the features of the rotation teacher makes the student easier to fool** (A is less robust than C, B and Scratch in all 3 seeds). On Imagenette this does not happen, so it depends on the dataset.
4. A higher temperature does not give fake robustness (no gradient masking).
5. The best student is **B-unl**: fine-tune the teacher first, then distill its predictions on the unlabelled and the labelled images.

![Accuracy vs robustness](figures/fig_tradeoff.png)

## Files

| File | What it does |
|---|---|
| `config.py` | All the settings (dataset, learning rate, epochs, seed...). |
| `data.py` | Loads the datasets and makes the splits (always the same split). |
| `networks.py` | The ResNet models. The normalisation is the first layer of the model. |
| `train.py` | The normal training loop. |
| `run_scratch.py` | Trains the Scratch baseline. |
| `run_pretext.py` | Trains the rotation teacher. |
| `run_pipeline_a.py` | Pipeline A, and Control C with the argument `finetuned`. |
| `run_pipeline_b.py` | Fine-tunes the teacher and runs pipeline B, and Control B-unl with the argument `unl`. |
| `evaluate_attacks.py` | FGSM and PGD attacks, and the gradient masking check. |
| `make_figures.py` | Makes the figures and tables in `figures/`. |
| `make_confusion.py` | Makes the confusion matrices. |
| `make_stats.py` | Confidence intervals, McNemar tests, and mean ± std over the seeds. |
| `run_all.sh` | Runs the first experiments in order. |
| `run_new.sh` | Runs the control students and Imagenette. |
| `run_imagenette_v2.sh` | Runs Imagenette again with a longer rotation training (120 epochs). |
| `run_seeds.sh` | Trains the main models again with 2 more seeds. |

## How to run it

You need Python with `torch`, `torchvision`, `numpy` and `matplotlib`. A GPU is very recommended (we used an NVIDIA L40S).

Run the scripts from the project folder, in this order:

```bash
bash run_all.sh                       # STL-10: scratch, teacher, pipeline A and B, attacks
bash run_new.sh                       # control students, Imagenette, figures
bash run_imagenette_v2.sh             # Imagenette with 120 rotation epochs
bash run_seeds.sh stl10               # seeds 1 and 2 (optional)
bash run_seeds.sh imagenette          # seeds 1 and 2 (optional)
python make_confusion.py              # confusion matrices
python make_stats.py                  # statistics
```

For Imagenette, put `DATASET=imagenette` before the Python commands, for example `DATASET=imagenette python make_stats.py`.

The runs take some hours, so we used `nohup` to keep them running on the server:

```bash
nohup bash run_all.sh > run_all.log 2>&1 &
```

The trained models are saved in `outputs/` and the figures in `figures/`. The `outputs/` folder is not in this repository because the files are too big.
