# models/ - where your local model weights go

EYES OF THE DEVIL does **not** ship with a trained model and **never downloads one**.

| File | Purpose |
|---|---|
| `models/best.pt` | Your custom three-class detector. Required classes: `{0: Drone, 1: Bird, 2: Helicopter}` |
| `models/base/yolo11n.pt` (any name) | Optional pretrained *starting* weights used only for training. Copy them here yourself (one-time, from a trusted source). |

Rules
* A general COCO model (80 classes) is **rejected** by the app. It is not a Drone/Bird/Helicopter detector.
* Only use `.pt` files you trust: PyTorch files can contain executable code.
* After placing `best.pt`, open **Model Management** and press **Load model** (or restart the app).
