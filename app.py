import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

# =========================
# MODEL ARCHITECTURE
# (doit être IDENTIQUE à l'entraînement)
# =========================
class MiniGoogLeNet(nn.Module):
    def __init__(self):
        super(MiniGoogLeNet, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(64, 160, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(160, 240, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(240, 352, kernel_size=3, padding=1)

        self.fc = nn.Linear(352, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))

        x = F.adaptive_avg_pool2d(x, (1,1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

# =========================
# DEVICE
# =========================
device = torch.device("cpu")

# =========================
# LOAD MODEL
# =========================
model = MiniGoogLeNet()
model.load_state_dict(torch.load("inception_model.pth", map_location=device))
model.eval()

# =========================
# TRANSFORM IMAGE
# =========================
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

classes = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]

# =========================
# STREAMLIT UI
# =========================
st.title("🧠 Inception CIFAR-10 Classifier")
st.write("Upload an image and the model will predict the class.")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        probs = F.softmax(output, dim=1)
        confidence, pred = torch.max(probs, 1)

    st.subheader("Prediction:")
    st.write(f"**Class:** {classes[pred.item()]}")
    st.write(f"**Confidence:** {confidence.item()*100:.2f}%")