# Deepfake Detection

This project classifies still face images with an EfficientNet-B0 backbone and a binary Real/Fake classifier. The FastAPI server hosts the upload page and runs inference on any supported uploaded image; images do not need to be part of the training dataset. Inference does not need the training dataset or an internet connection.

The bundled checkpoint records **zero training images** in its metadata, and the `data/` folder contains only two examples per class. It is an untrained demo checkpoint and currently predicts `Fake` for every supplied image, so its predictions are not meaningful. The app labels it as untrained. Train a checkpoint on a substantially larger, representative dataset and evaluate it on independent images before relying on its results.

## Run the web app

From the project directory, with Python 3.11 or newer and a compatible PyTorch and torchvision pair:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python api.py
```

Open **http://127.0.0.1:8000**. Select or drop a face image, then click **Check this image**. The bundled model is for verifying the upload and inference pipeline only. Prepare images in the same way as the training data, for example by cropping to the face if the model was trained on face crops.

```bash
curl -F "image=@/path/to/photo.jpg" http://127.0.0.1:8000/analyze/image
curl http://127.0.0.1:8000/health
```

The upload field is `image`. Accepted formats are JPEG, PNG, and WebP, up to 10 MB and 25 megapixels. The response includes `prediction` (`Real` or `Fake`) and `demoCheckpoint`. With unavailable model weights, `/health` reports `modelLoaded: false`, analysis returns HTTP 503, and the server logs the loading error.

Use `python api.py --model-path ./checkpoints-trained/best_model.pth` to serve your own model. You can also set `DEEPFAKE_MODEL_PATH` and run `uvicorn api:app`. A legacy state-only checkpoint can use sidecar files in the same directory. Explicit overrides are available through `--preproc-path` and `--class-mapping-path` or the equivalent `DEEPFAKE_PREPROC_PATH` and `DEEPFAKE_CLASS_MAPPING_PATH` environment variables.

## Train a checkpoint

Create a labeled dataset with supported image files directly under `real/` and `fake/`.

```text
training-data/
├── real/
│   └── original.jpg
└── fake/
    └── manipulated.jpg
```

```bash
python train.py --data-dir /path/to/training-data \
  --checkpoint-dir ./checkpoints-trained --epochs 20 --batch-size 32
```

The first training run downloads ImageNet backbone weights if they are absent from the PyTorch cache. Training uses CUDA when available and CPU otherwise. It fine-tunes the last two EfficientNet feature blocks and the classifier while keeping earlier feature blocks and their batch-normalization statistics fixed. The script selects the checkpoint by validation balanced accuracy and reports held-out test metrics, including a warning if all test predictions share one label. The saved checkpoint contains weights, class mapping, preprocessing settings, and training configuration.

By default, the script makes a seeded, per-class image split, with 15% each for validation and test before rounding. Each class needs at least three images so train, validation, and test can each contain examples; this is only a structural minimum and is far too little data for a useful detector. Every split needs both labels. When images share identities, source videos, or original/manipulated pairs, pass `--groups-csv /path/to/groups.csv` to keep related images together. Use a common group ID for each related set and include every image using its dataset-relative path:

```csv
path,group
real/original.jpg,source-001
fake/manipulated.jpg,source-001
```

Group-based proportions are approximate. Supply enough independent groups for every split to contain both labels. Without group metadata, remove related images and duplicates across splits before relying on the metrics.

## Evaluate on independent images

Prepare a separate `real/` and `fake/` collection from sources that were absent during training and validation. Keep previously used smoke-test photos outside training.

```bash
python eval.py --model-path ./checkpoints-trained/best_model.pth \
  --data-dir /path/to/independent-evaluation-data
```

The command reports balanced accuracy, a confusion matrix, per-class precision, recall and F1, and the prediction counts. To measure performance on new sources, include labeled examples of the manipulation methods and image conditions you expect to encounter. A successful upload only verifies that the inference pipeline runs.

## License

This project is for research and educational purposes. See the respective datasets for their licenses.
