"""Local paths for the emotion classifier; override them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = os.environ.get("STAGE1_MODEL", "hfl/chinese-roberta-wwm-ext")
MODEL_WEIGHT = os.environ.get("STAGE1_WEIGHT", str(ROOT / "checkpoints" / "best_cls_1.pt"))
TRAIN_PATH = os.environ.get("STAGE1_TRAIN", str(ROOT.parent / "data" / "smp2020" / "usual_train.txt"))
VAL_PATH = os.environ.get("STAGE1_EVAL", str(ROOT.parent / "data" / "smp2020" / "usual_eval_labeled.txt"))
