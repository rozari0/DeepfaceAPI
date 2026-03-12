from typing import Annotated

import numpy as np
from deepface import DeepFace
from deepface.modules.exceptions import SpoofDetected
from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import HTTPException
from fastapi.responses import RedirectResponse

app = FastAPI(
    title="DeepFace API",
    description="A Simple Wrapper for DeepFace to serve as an API using FastAPI",
)


def convert_to_python(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    elif isinstance(obj, dict):
        return {k: convert_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_python(v) for v in obj]
    elif isinstance(obj, tuple):
        return [convert_to_python(v) for v in obj]
    else:
        return obj


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.post("/verify/")
def verify(
    img_1: Annotated[UploadFile, File()],
    img_2: Annotated[UploadFile, File()],
    anti_spoofing: bool = False,
):
    try:
        result = DeepFace.verify(img_1.file, img_2.file, anti_spoofing=anti_spoofing)
        return result
    except SpoofDetected:
        return HTTPException(status_code=400, detail="Spoofing detected")


@app.post("/analyze/")
def analyze(
    img: Annotated[UploadFile, File()],
    anti_spoofing: bool = False,
):
    try:
        result = DeepFace.analyze(
            img.file, anti_spoofing=anti_spoofing, actions=["emotion"]
        )
    except SpoofDetected:
        return HTTPException(status_code=400, detail="Spoofing detected")
    result = convert_to_python(result)
    return result
