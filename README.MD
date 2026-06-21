# UAS Pengolahan Citra Digital — Klasifikasi 45 Spesies Mamalia

**Mata Kuliah:** Pengolahan Citra / 3 SKS (CS20-3403)
**Program Studi:** Ilmu Komputer
**Topik:** Klasifikasi citra digital mamalia menggunakan Convolutional Neural Network (CNN) dengan pendekatan Transfer Learning (ResNet-18)

---

## Dataset

Dataset yang digunakan: **Mammals Image Classification Dataset - 45 Animals**

- **Sumber:** Kaggle — dipublikasikan oleh [asaniczka](https://www.kaggle.com/datasets/asaniczka/mammals-image-classification-dataset-45-animals)
- **Jumlah:** 13.751 gambar JPG, 45 spesies mamalia
- **Link download:** [https://www.kaggle.com/datasets/asaniczka/mammals-image-classification-dataset-45-animals](https://www.kaggle.com/datasets/asaniczka/mammals-image-classification-dataset-45-animals)
- **Catatan:** Folder dataset `mammals/` tidak disertakan di repo ini karena ukurannya besar. Download langsung dari Kaggle, extract, dan letakkan folder `mammals/` di direktori yang sama dengan notebook.

---

## Struktur Folder

```
├── UAS_Klasifikasi_Mamalia.ipynb   # Notebook utama: training + jawaban UAS
├── test.ipynb                       # Notebook inference gambar baru
├── index.html                       # Dokumentasi lengkap + panduan video YouTube
├── best_mammal_model.pth            # Model terlatih (akurasi 87.98%)
├── class_names.json                 # Daftar 45 nama spesies mamalia
├── soal.md                          # Soal UAS
├── mammals/                         # Folder dataset (download dari Kaggle, tidak di-upload)
├── test_images/                     # Letakkan gambar baru di sini untuk diuji
└── test_results/                    # Hasil prediksi disimpan di sini (format PNG)
```

---

## Prasyarat

### 1. Software yang Perlu Diinstal

| Software | Keterangan |
|----------|------------|
| **Python 3.8 – 3.11** | Python versi 3.8, 3.9, 3.10, atau 3.11 (3.12 mungkin ada masalah kompatibilitas PyTorch) |
| **VS Code** | Code editor (atau bisa pakai Jupyter Notebook langsung) |
| **Git** | Untuk clone repo (opsional, bisa download ZIP) |

### 2. Install Python

- **Download:** [https://www.python.org/downloads/](https://www.python.org/downloads/)
- **Penting:** Centang **"Add Python to PATH"** saat instalasi
- **Verifikasi:** buka Command Prompt / Terminal, ketik:
  ```bash
  python --version
  pip --version
  ```

### 3. Install VS Code (Opsional, Rekomendasi)

- **Download:** [https://code.visualstudio.com/download](https://code.visualstudio.com/download)
- **Ekstensi yang perlu diinstal di VS Code:**
  - `Python` (Microsoft) — untuk Python intellisense
  - `Jupyter` (Microsoft) — untuk membuka file `.ipynb`

---

## Instalasi Dependency Python

Jalankan perintah berikut di **terminal/command prompt** satu per satu:

```bash
# Upgrade pip dulu
python -m pip install --upgrade pip

# PyTorch (CPU version — untuk laptop tanpa GPU NVIDIA)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Library utama untuk pengolahan citra, ML, dan visualisasi
pip install numpy
pip install matplotlib
pip install opencv-python
pip install pillow
pip install scikit-learn
pip install scikit-image
pip install pandas
pip install seaborn
pip install tqdm

# Jupyter support untuk VS Code
pip install jupyter
pip install ipywidgets
```

Atau install sekaligus dengan satu perintah:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install numpy matplotlib opencv-python pillow scikit-learn scikit-image pandas seaborn tqdm jupyter ipywidgets
```

**Catatan:** Jika kamu punya GPU NVIDIA dan ingin training lebih cepat, instal [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) lalu ganti perintah install PyTorch dengan:

```bash
pip install torch torchvision torchaudio
```

(PyTorch akan otomatis mendeteksi CUDA)

---

## Cara Menjalankan

### Opsi 1: VS Code + Jupyter Extension

1. Buka folder project di VS Code
2. Klik file `UAS_Klasifikasi_Mamalia.ipynb`
3. VS Code akan otomatis membuka notebook
4. Pilih kernel Python (biasanya muncul di kanan atas)
5. Jalankan cell satu per satu (Shift + Enter)

### Opsi 2: Jupyter Notebook (Browser)

```bash
# Install Jupyter (jika belum)
pip install jupyter

# Jalankan
jupyter notebook
```

Lalu buka `UAS_Klasifikasi_Mamalia.ipynb` di browser.

### Opsi 3: Google Colab (Online, Gratis)

1. Upload notebook ke Google Drive
2. Buka dengan Google Colab
3. Upload folder `mammals/` ke Google Drive juga, lalu mount di Colab

---

## Cara Menguji Gambar Baru

1. Letakkan gambar (`.jpg` / `.jpeg` / `.png`) di folder `test_images/`
2. Buka `test.ipynb`
3. Jalankan semua cell
4. Hasil prediksi akan muncul di notebook dan tersimpan di folder `test_results/`

Atau tanpa notebook, menggunakan Python langsung:

```python
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import json

# Load model
DEVICE = "cpu"
ckpt = torch.load("best_mammal_model.pth", map_location=DEVICE, weights_only=False)
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(ckpt["class_names"]))
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

with open("class_names.json") as f:
    class_names = json.load(f)

transform = transforms.Compose([
    transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(ckpt["mean"], ckpt["std"]),
])

# Prediksi
img = Image.open("test_images/images.jpg").convert("RGB")
tensor = transform(img).unsqueeze(0)
with torch.no_grad():
    output = model(tensor)
    prob = torch.softmax(output, dim=1)[0]
    pred_idx = output.argmax(dim=1).item()

print(f"Prediksi: {class_names[pred_idx]} ({prob[pred_idx]*100:.1f}%)")
```

---

## Hasil

| Metrik | Nilai |
|--------|-------|
| Akurasi Test | **87.98%** |
| Akurasi Validasi Terbaik | 89.19% |
| Arsitektur | ResNet-18 (Transfer Learning) |
| Jumlah Kelas | 45 spesies mamalia |
| Total Parameter | 11.199.597 |
| Parameter yang Dilatih | 8.416.813 (75.2%) |
| Epoch | 15 |
| Optimizer | Adam (lr=0.001) |
| Waktu Training (CPU) | ~182 menit |

---

## Informasi Tambahan

- Dokumentasi lengkap + panduan video YouTube tersedia di `index.html`
- Buka `index.html` di browser untuk melihat penjelasan per cell kode, jawaban soal, dan skrip narasi video
- File `soal.md` berisi teks soal UAS
