# 🧾 Catatan Proyek Klasifikasi Sampah (YOLOv8 + ResNet, CUDA)

## 🎯 Tujuan Akhir
Aplikasi real-time yang bisa:
1. Deteksi objek sampah lewat kamera (YOLOv8)
2. Klasifikasikan jenis sampah (ResNet)
3. Jalan lancar di GPU (CUDA aktif)
4. Bisa dikembangkan ke UI (Streamlit / Tkinter)

---

## 🚧 Tahap 1 — Persiapan Lingkungan
**Langkah:**
1. Buat folder project  
   ```bash
   mkdir klasifikasi_sampah && cd klasifikasi_sampah
   python -m venv .venv && source .venv/bin/activate
   ```
2. Buat `requirements.txt` minimal:
   ```
   torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ultralytics
   opencv-python
   numpy
   matplotlib
   scikit-learn
   ```
3. Install semua:
   ```bash
   pip install -r requirements.txt
   ```
4. Cek CUDA aktif:
   ```python
   import torch; print(torch.cuda.is_available())
   ```

---

## 📦 Tahap 2 — Dataset Setup
**Langkah:**
1. Siapkan dua dataset:
   - Dataset Kaggle (12 kelas)
   - Dataset ResNet (6 kelas)
2. Buat struktur:
   ```
   dataset/
   ├── raw/kaggle/
   ├── raw/resnet/
   ├── merged/
   └── split/train,val,test/
   ```
3. Buat script `scripts/merge_and_split.py` untuk:
   - Gabungkan dua dataset
   - Mapping nama kelas agar konsisten
   - Split: train (70%), val (20%), test (10%)

---

## 🧠 Tahap 3 — Training ResNet
**Langkah:**
1. Buat file `train_resnet.py`
2. Gunakan:
   - `torchvision.models.resnet50(pretrained=True)`
   - Ganti `fc` layer terakhir dengan jumlah kelas dataset kamu
   - Optimizer: Adam, lr=0.001
   - Loss: CrossEntropyLoss
3. Jalankan training di GPU:
   ```bash
   python train_resnet.py
   ```
4. Simpan model ke `models/resnet_trash.pt`

---

## 🔍 Tahap 4 — Deteksi (YOLOv8)
**Langkah:**
1. Download YOLOv8 pretrained:
   ```python
   from ultralytics import YOLO
   model = YOLO("yolov8n.pt")
   ```
2. Jalankan deteksi video real-time:
   ```python
   model.predict(source=0, show=True)
   ```
3. (Opsional) Fine-tune YOLOv8 pakai dataset sampah kamu jika hasil deteksi kurang bagus.

---

## 🔗 Tahap 5 — Integrasi Dua Tahap
**Langkah:**
1. Buat file `realtime_detect_classify.py`
2. Alur kerja:
   ```
   Kamera → YOLOv8 deteksi objek → crop hasil deteksi → 
   kirim ke model ResNet → tampilkan label kelas sampah di frame
   ```
3. Gunakan `cv2.VideoCapture(0)` untuk input kamera
4. Gunakan warna / bounding box berbeda untuk tiap kelas

---

## 🎨 Tahap 6 — (Opsional) Buat GUI
**Pilih salah satu:**
- Streamlit → web UI (lebih gampang)
- Tkinter / PyQt → desktop app

---

## 📈 Tahap 7 — Evaluasi & Optimalisasi
**Cek:**
- FPS real-time (harus stabil > 20)
- Akurasi klasifikasi (gunakan confusion matrix)
- Coba pruning / quantization kalau model terlalu berat

---

## 💾 Tahap 8 — Deployment (Opsional)
- Simpan model `.pt` (ResNet) dan `.pt` (YOLO)
- Bisa dijalankan dengan satu command:
  ```bash
  python app.py
  ```

---

## ⚙️ Ringkasan Tools Utama
| Komponen | Library | Fungsi |
|-----------|----------|--------|
| YOLOv8 | Ultralytics | Deteksi objek sampah |
| ResNet50 | PyTorch | Klasifikasi sampah |
| OpenCV | cv2 | Kamera & visualisasi |
| CUDA | Torch GPU | Akselerasi |
| Streamlit | (opsional) | UI web interaktif |

---

> 🔥 “YOLO mendeteksi, ResNet mengklasifikasi, CUDA mempercepat, Qullah menguasai.”
