from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from ultralytics import YOLO  # 假设你使用的是 Ultralytics YOLO（v8/v9等）
import numpy as np

# 初始化 FastAPI 应用
app = FastAPI(title="YOLO Inference API", version="1.0")

# 加载模型（请替换为你的 YOLOv11 模型路径）
MODEL_PATH = "./yolo26x.pt"  # ←←← 替换为你自己的模型文件路径
try:
    model = YOLO(MODEL_PATH)  # 支持 .pt, .onnx 等格式
except Exception as e:
    print(f"⚠️ 模型加载失败: {e}")
    model = None

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # 检查文件类型
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        # 读取图像
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 推理
        results = model(image,save=False, save_conf=True, save_crop=False)  # 返回 Results 对象列表

        # 解析结果False
        detections = []
        for result in results:
            boxes = result.boxes  # Boxes object
            if boxes is not None:
                for box in boxes:
                    xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                    conf = float(box.conf[0])     # confidence
                    cls_id = int(box.cls[0])      # class id
                    cls_name = model.names[cls_id]  # class name

                    detections.append({
                        "bbox": [round(x, 2) for x in xyxy],
                        "confidence": round(conf, 4),
                        "class_id": cls_id,
                        "class_name": cls_name
                    })

        return JSONResponse(content={"detections": detections})

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@app.get("/")
def root():
    return {"message": "YOLO Inference API is running. POST to /predict with an image."}