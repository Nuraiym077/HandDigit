import uvicorn
import torch
import torch.nn as nn
import io
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from torchvision import transforms

class_name = {
    0: "0",
    1: "1",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9"
}

class HandDigits(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 16 * 16, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 10)
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

hand_app = FastAPI()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = HandDigits().to(device)
model.load_state_dict(torch.load('model (6).pth', map_location=device))
model.eval()


@hand_app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = await file.read()
        img_tensor = transform(Image.open(io.BytesIO(image)))

        img_tensor.unsqueeze_(0)
        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = torch.argmax(y_pred, dim=1).item()

            return {"Answer": class_name[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(hand_app, host="127.0.0.1", port=8000)