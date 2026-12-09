# PDTime

**PDTime** is a multimodal framework for three-class classification on the Parkinson's Disease Smartwatch (PADS) dataset. It combines wearable movement signals and 30 binary non-motor symptom responses. The movement branch uses a LoRA-adapted MOMENT encoder and signal-amplitude features. A sparse mixture-of-experts module fuses movement and questionnaire features. A masked questionnaire reconstruction objective provides additional supervision during training.

## Setup

Install Python 3.10 or later and [Git LFS](https://git-lfs.com/). The model weights are stored through Git LFS.

```bash
git lfs install
git clone https://github.com/wangyize1129/PDTime.git
cd PDTime
git lfs pull
python -m pip install -r requirements.txt
```

The repository includes preprocessed inputs under `dataset/preprocessed/`. The original [Parkinson's Disease Smartwatch dataset, version 1.0.0](https://doi.org/10.13026/m0w9-zx22), is available through PhysioNet. Each movement input has 132 channels and 976 samples per segment at 100 Hz. The class IDs are `0` for healthy controls (HC), `1` for Parkinson's disease (PD), and `2` for differential diagnoses (DD).

## Run inference

Create an answers file for the example participant using the repository's questionnaire preprocessing function. Run this Python snippet from the repository root.

```python
import json
from pathlib import Path

from reconstruction.prepare_text import prepare

subjects, answers, _, _ = prepare("questionnaire_statements.json")
index = next(i for i, subject in enumerate(subjects) if subject["subject_id"] == "001")
Path("answers.json").write_text(json.dumps(answers[index].tolist()), encoding="utf-8")
```

```bash
python predict.py --checkpoint outputs/seed-42/model_trainable.pt --moment-dir . --movement dataset/preprocessed/movement/001_ml.bin --answers answers.json
```

The command prints the predicted class ID and three class probabilities in HC, PD, DD order. For a different participant, use the matching movement file and JSON array of 30 binary responses in the training question order. Add `--device cpu` to select CPU inference explicitly.

## Train and inspect the saved runs

```bash
python train.py --run-dir outputs/pdtime-new-run
```

Set the seed and other training parameters in `CONFIG` in [`train.py`](train.py). Use a new output directory for each run. The training script prepares the questionnaire text cache with the local BioLORD weights on the first run and selects the checkpoint by validation macro-F1.

The [`outputs/`](outputs/) directory contains checkpoints, subject splits, configuration files, per-subject test predictions, and metrics for seeds 42, 100, 985, and 2026. See [`reconstruction/README.md`](reconstruction/README.md) for implementation details on the fusion and reconstruction branches.

## License

See [LICENSE](LICENSE) for the code license. The dataset and pretrained models are subject to their respective terms.
