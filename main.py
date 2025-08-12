from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from statistics import median


import os, shutil, cv2, glob
from transformers import pipeline

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("uploaded_videos", exist_ok=True)
os.makedirs("frames", exist_ok=True)

app.mount("/static", StaticFiles(directory="frames"), name="static")

model = pipeline("image-classification", model="prithivMLmods/Deep-Fake-Detector-v2-Model")

def extract_frames(video_path, interval=1):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    count, saved = 0, 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if count % (fps * interval) == 0:
            filename = f"frames/frame_{saved:03d}.jpg"
            cv2.imwrite(filename, frame)
            saved += 1
        count += 1

    cap.release()
    return saved

def limpiar_archivos():
    for f in glob.glob("frames/*.jpg"):
        os.remove(f)
    for v in glob.glob("uploaded_videos/*"):
        os.remove(v)
    
@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    # Guardar el video temporalmente
    video_path = f"uploaded_videos/{file.filename}"
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Extraer fotogramas clave
    total_frames = extract_frames(video_path, interval=1)

    results = []
    scores = []
    for i in range(total_frames):
        frame_path = f"frames/frame_{i:03d}.jpg"
        prediction = model(frame_path)[0]
        score = prediction["score"] * 100
        results.append({
            "frame": f"frame_{i:03d}.jpg",
            "label": prediction["label"],
            "score": round(score, 2)
        })
        scores.append(score)

    # Mediana de scores
    average_score = median(scores) if scores else 0

    # Nuevo umbral: 83%
    label = "FAKE" if average_score > 83 else "REAL"

    # Limpiar archivos temporales
    limpiar_archivos()
    
    print({
        "average_score": round(average_score, 2),
        "label": label
    })

    return JSONResponse(content={
        "average_score": round(average_score, 2),
        "label": label
    })

