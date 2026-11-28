#!/usr/bin/env python3
"""Serve the detector and its browser UI from the same FastAPI app."""

import argparse
from contextlib import asynccontextmanager
import io
import logging
import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from detector import Detector, IMAGE_FORMATS

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "checkpoints" / "best_model.pth"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
logger = logging.getLogger(__name__)


def create_app(model_path=None, preproc_path=None, class_mapping_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.detector = None
        path = model_path or os.environ.get("DEEPFAKE_MODEL_PATH") or DEFAULT_MODEL
        try:
            app.state.detector = Detector(
                path,
                preproc_path or os.environ.get("DEEPFAKE_PREPROC_PATH"),
                class_mapping_path or os.environ.get("DEEPFAKE_CLASS_MAPPING_PATH"),
            )
        except Exception:
            logger.exception("Could not load detector checkpoint %s", path)
        yield

    app = FastAPI(title="Deepfake Detection API", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        detector = request.app.state.detector
        return {
            "status": "ok" if detector is not None else "model_unavailable",
            "service": "deepfake-detector",
            "modelLoaded": detector is not None,
            "demoCheckpoint": detector is not None and detector.demo_checkpoint,
        }

    @app.post("/analyze/image", response_model=ImageUploadResponse)
    def analyze_image(request: Request, image: UploadFile = File(...)):
        detector = request.app.state.detector
        if detector is None:
            raise HTTPException(503, "Model unavailable. Check the server checkpoint configuration.")
        data = image.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(400, "Image exceeds the 10 MB limit.")
        try:
            with Image.open(io.BytesIO(data)) as uploaded:
                if uploaded.format not in IMAGE_FORMATS:
                    raise HTTPException(400, "Use a JPEG, PNG, or WebP image.")
                if uploaded.width * uploaded.height > MAX_PIXELS:
                    raise HTTPException(400, "Image exceeds the 25 megapixel limit.")
                uploaded.load()
                prediction = detector.predict(uploaded)
        except Image.DecompressionBombError as exc:
            raise HTTPException(400, "Image exceeds the 25 megapixel limit.") from exc
        except (OSError, ValueError) as exc:
            raise HTTPException(400, "Image could not be decoded.") from exc
        return ImageUploadResponse(prediction=prediction, demoCheckpoint=detector.demo_checkpoint)

    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
    return app


class ImageUploadResponse(BaseModel):
    prediction: Literal["Real", "Fake"]
    demoCheckpoint: bool


app = create_app()


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path")
    parser.add_argument("--preproc-path")
    parser.add_argument("--class-mapping-path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.model_path, args.preproc_path, args.class_mapping_path),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
