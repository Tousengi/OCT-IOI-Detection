from ultralytics import YOLO
import torch
import ultralytics.nn.tasks as tasks
from cpm_module import CPMSigmoid

tasks.CPMSigmoid = CPMSigmoid

SEED = 42
N_FOLDS = 10


def train(data, name):
    model = YOLO("configs/yolo11_proposed.yaml")
    model.train(
        data=data,
        epochs=500,
        imgsz=1280,
        batch=24,
        patience=0,
        amp=False,
        device=[0, 1, 2],
        seed=SEED,
        deterministic=True,
        project="runs",
        name=name,
        exist_ok=True,
    )
    del model
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


for i in range(N_FOLDS):
    train(f"dataset{i}.yaml", f"fold{i}")

train("configs/dataset_final.yaml", "final")
