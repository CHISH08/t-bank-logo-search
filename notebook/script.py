from ultralytics import YOLO
model = YOLO("./checkpoints/yolov8n.pt")
# Force-disable Ultralytics ClearML integration callbacks
try:
    from ultralytics.utils import SETTINGS, callbacks
    # Turn off ClearML in Ultralytics settings
    if isinstance(SETTINGS, dict):
        SETTINGS.update({'clearml': False})
    else:
        try:
            # SETTINGS may be a SimpleNamespace-like object
            setattr(SETTINGS, 'clearml', False)
        except Exception:
            pass
    # Remove clearml callbacks if present
    if hasattr(callbacks, 'clearml'):
        callbacks.clearml = None
    print('Ultralytics ClearML integration disabled')
except Exception as e:
    print('Could not fully disable ClearML integration:', e)
layers = list(model.model.children())
freeze_layers = len(layers) - 2

model.train(
    data="./data/data.yaml",
    cfg="./data/augmentations.yaml",
    epochs=50,
    imgsz=512,
    batch=8,
    device=0,
    lr0=1e-3,
    freeze=freeze_layers,
    verbose=False,
)
