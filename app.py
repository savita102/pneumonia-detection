import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np

IMG_SIZE = 150
device = torch.device("cpu")

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self._to_linear = None
        self.convs(torch.randn(1,3,150,150))

        self.fc = nn.Sequential(
            nn.Linear(self._to_linear,128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128,1)
        )

    def convs(self,x):

        x = self.conv(x)

        if self._to_linear is None:
            self._to_linear = x.view(x.size(0), -1).shape[1]

        return x

    def forward(self,x):

        x = self.convs(x)

        x = x.view(x.size(0), -1)

        x = self.fc(x)

        return x

model = CNN()
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

st.title("🩺 Pneumonia Detection (CNN)")

file = st.file_uploader("Upload X-ray", type=["jpg","png","jpeg"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = torch.sigmoid(model(img))
        prediction = output.item()

    if prediction > 0.5:
        st.error("🔴 Pneumonia Detected")
    else:
        st.success("🟢 Normal")