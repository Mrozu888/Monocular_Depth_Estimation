import ssl
import torch
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from io import BytesIO
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# 1. Naprawienie problemów z certyfikatami SSL
ssl._create_default_https_context = ssl._create_unverified_context

# 2. Pobranie obrazka testowego
url, filename = ("https://github.com/pytorch/hub/raw/master/images/dog.jpg", "dog.jpg")
urllib.request.urlretrieve(url, filename)

# Wczytanie obrazu za pomocą PIL (standard dla transformers)
img_pil = Image.open(filename).convert("RGB")

# 3. Definicja modelu DPT (MiDaS v3)
# Użyjemy DPT-Hybrid, który jest dobrym kompromisem między szybkością a dokładnością
model_name = "Intel/dpt-hybrid-midas" 
# Alternatywnie dla najlepszej dokładności: "Intel/dpt-large"

# 4. Inicjalizacja procesora i modelu
print(f"Wczytywanie modelu DPT: {model_name}...")
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForDepthEstimation.from_pretrained(model_name)

# --- Definicja urządzenia z obsługą MPS ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Używane urządzenie: {device}")
# ------------------------------------------
model.to(device)
model.eval()

# 5. Przetwarzanie obrazu
# Procesor automatycznie konwertuje obraz PIL/NumPy na tensor
inputs = processor(images=img_pil, return_tensors="pt").to(device)

# 6. Estymacja głębi
with torch.no_grad():
    outputs = model(**inputs)
    # Wyjście z DPT to 'predicted_depth'
    predicted_depth = outputs.predicted_depth

# 7. Dopasowanie rozmiaru i konwersja do NumPy
prediction = torch.nn.functional.interpolate(
    predicted_depth.unsqueeze(1),
    size=img_pil.size[::-1], # (wysokość, szerokość)
    mode="bicubic",
    align_corners=False,
).squeeze()

output = prediction.cpu().numpy()

# 8. Normalizacja do wyświetlenia (opcjonalna, ale poprawia wizualizację)
# Mapy głębi najlepiej wizualizować, normalizując je
output_normalized = (output - output.min()) / (output.max() - output.min())

# 9. Wizualizacja
print("Generowanie wizualizacji...")
plt.imshow(output_normalized, cmap='plasma') # Użycie kolorowej mapy 'plasma'
plt.title(f"Głębia - {model_name.split('/')[-1]}")
plt.axis('off')
plt.show()