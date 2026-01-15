# fast api application for x-ray image classification

import os
import logging
import torch
from xray.ml.model.arch import Net  # Ensure this path is correct
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Globals to be set on startup
model = None
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Prediction label mapping
label_map = {
    0: "Normal",
    1: "Pneumonia"
}


@app.on_event("startup")
def load_model_on_startup():
    global model
    model_path = "xray_model.pth"
    try:
        if os.path.exists(model_path):
            m = Net().to(device)
            m.load_state_dict(torch.load(model_path, map_location=device))
            m.eval()
            model = m
            logging.info(f"Loaded model from {model_path}")
        else:
            logging.warning(f"Model weights not found at {model_path}; prediction endpoint will return 503")
    except Exception as e:
        logging.exception("Failed to load model on startup: %s", e)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image = Image.open(file.file).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prediction_index = torch.argmax(output, dim=1).item()
        prediction_label = label_map.get(prediction_index, "Unknown")

    return {"prediction_index": prediction_index, "prediction_label": prediction_label}
