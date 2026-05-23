from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
import uuid
import os
from utils import predict_and_draw, predict_and_draw_video

app = FastAPI()

@app.get("/")
async def hello():
    return "hello"

# ---------------- معالجة صورة ----------------
@app.post("/predict_image")
async def predict_image(file: UploadFile = File(...)):
    input_path = f"temp_{uuid.uuid4()}_{file.filename}"
    output_path = f"output_{file.filename}"

    with open(input_path, "wb") as f:
        f.write(await file.read())

    predict_and_draw(input_path, output_path)

    os.remove(input_path)  # نمسح الصورة الأصلية بعد الاستخدام

    return FileResponse(output_path, media_type="image/jpeg", filename="result.jpg")


# ---------------- معالجة فيديو ----------------
@app.post("/predict_video")
async def predict_video(file: UploadFile = File(...)):
    input_path = f"temp_{uuid.uuid4()}_{file.filename}"
    output_path = f"output_{file.filename}"

    with open(input_path, "wb") as f:
        f.write(await file.read())

    predict_and_draw_video(input_path, output_path)

    os.remove(input_path)  # نمسح الفيديو الأصلي بعد الاستخدام

    return FileResponse(output_path, media_type="video/mp4", filename="result.mp4")
