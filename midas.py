import ssl

ssl._create_default_https_context = ssl._create_unverified_context

import cv2
import torch
import urllib.request
import numpy as np

# --- NAPRAWA PROBLEMU Z PyCharm/ginput ---
import matplotlib

matplotlib.use('MacOSX')  # Lub 'TkAgg'
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects  # Do ładnego tekstu

# ---------------------------------------------

# --- Definicja urządzenia z obsługą MPS ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Używane urządzenie: {device}")
# ------------------------------------------

url, filename = ("https://github.com/pytorch/hub/raw/master/images/dog.jpg", "dog.jpg")
urllib.request.urlretrieve(url, filename)

model_type = "MiDaS_small"
# model_type = "DPT_Large"
print(f"Ładowanie modelu {model_type} na {device}...")

midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
midas.to(device)
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

if model_type in ["DPT_Large", "DPT_Hybrid"]:
    transform = midas_transforms.dpt_transform
else:
    transform = midas_transforms.small_transform

# img_bgr = cv2.imread(filename)
img_bgr = cv2.imread("pokoj1.jpeg")
img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

input_batch = transform(img).to(device)

with torch.no_grad():
    prediction = midas(input_batch)

    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=img.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

# To jest nasza mapa ROZBIEŻNOŚCI (duża wartość = blisko)
output = prediction.cpu().numpy()

# ==========================================================
# === KALIBRACJA NA ORYGINALE                             ===
# ==========================================================

print("\n--- Kalibracja Dystansu ---")
print("1. Na wyświetlonym ORYGINALNYM obrazku kliknij punkt, do którego znasz RZECZYWISTĄ odległość.")
print("2. Zamknij okno z obrazkiem, aby kontynuować.")

plt.imshow(img)
plt.title("ORYGINALNY OBRAZ\nKliknij punkt do kalibracji, a następnie zamknij to okno")
plt.axis('off')

try:
    click_point = plt.ginput(1, timeout=0)
    plt.close()
except Exception as e:
    print(f"Wystąpił błąd podczas używania ginput: {e}")
    click_point = None

if not click_point:
    print("Nie wykryto kliknięcia lub wystąpił błąd. Zakończono.")
else:
    x_click, y_click = click_point[0]
    y_idx, x_idx = int(round(y_click)), int(round(x_click))

    if 0 <= y_idx < output.shape[0] and 0 <= x_idx < output.shape[1]:

        # Pobierz wartość WZGLĘDNEJ ROZBIEŻNOŚCI (duża = blisko)
        relative_depth_value = output[y_idx, x_idx]

        print(f"Kliknięto w punkt na oryginale (x={x_idx}, y={y_idx}).")
        print(f"Względna wartość rozbieżności w tym punkcie: {relative_depth_value:.2f}")

        try:
            real_distance_str = input("Podaj RZECZYWISTĄ odległość do tego punktu (w metrach): ")
            real_distance_m = float(real_distance_str)

            if real_distance_m <= 0:
                raise ValueError("Odległość musi być dodatnia.")

            # ==========================================================
            # === POPRAWIONA MATEMATYKA: (Głębokość = Stała / Rozbieżność) ===
            # ==========================================================

            # KROK 1: Oblicz stałą skalującą (Stała = Głębokość * Rozbieżność)
            scale_constant = real_distance_m * relative_depth_value
            print(f"Obliczono stałą proporcjonalności (S = Z*D): {scale_constant:.4f}")

            # KROK 2: Oblicz mapę głębi (Głębokość = Stała / Rozbieżność)
            # Dodajemy małą wartość (epsilon), aby uniknąć dzielenia przez zero
            epsilon = 1e-6
            absolute_depth_map = scale_constant / (output + epsilon)

            # ==========================================================

            print("Wyświetlanie obu obrazów obok siebie...")

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))

            # --- Wykres 1: Oryginalny obraz ---
            ax1.imshow(img)
            ax1.set_title("Oryginalny Obraz")
            ax1.axis('off')

            ax1.plot(x_idx, y_idx, 'g+', markersize=12, label="Punkt kalibracji")
            txt_label = f"{real_distance_m:.2f} m"
            txt = ax1.text(x_idx + 15, y_idx, txt_label,
                           color='lime',
                           fontsize=14,
                           fontweight='bold')
            txt.set_path_effects([PathEffects.Stroke(linewidth=3, foreground='black'),
                                  PathEffects.Normal()])
            ax1.legend()


            # Teraz dane są poprawne (mała wartość = blisko, duża = daleko)
            # Używamy `_r` (reversed), aby JASNY = BLISKO (mała wartość)
            im2 = ax2.imshow(absolute_depth_map, cmap='magma_r')

            ax2.set_title("Mapa głębi (w metrach)")
            ax2.axis('off')
            ax2.plot(x_idx, y_idx, 'g+', markersize=12)

            # Teraz skala będzie poprawna: jasne kolory będą miały małe wartości (np. 0.1m)
            fig.colorbar(im2, ax=ax2, label="Odległość (metry)", fraction=0.046, pad=0.04)

            fig.suptitle(f"Analiza głębi MiDaS (Kalibracja: {real_distance_m:.2f} m)", fontsize=16)
            fig.savefig("wynik_analizy_glebi_droga.jpg")
            plt.tight_layout()
            plt.show()

        except ValueError as e:
            print(f"Błąd: Nieprawidłowa wartość. {e}")
        except Exception as e:
            print(f"Wystąpił nieoczekiwania błąd: {e}")
    else:
        print(f"Kliknięto poza granicami obrazu (x={x_idx}, y={y_idx}). Spróbuj ponownie.")