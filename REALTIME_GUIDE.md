# 🎥 Real-Time Waste Classification Guide

## 🚀 Menjalankan Sistem Real-Time

### 1. **Sistem Optimized (Direkomendasikan)**
```bash
python optimized_realtime_detection.py
```

**Fitur Utama:**
- ⏱️ **Jeda Pemrosesan**: 2 detik default (dapat diatur)
- 🧵 **Background Processing**: AI berjalan di thread terpisah
- 📊 **Real-time Statistics**: Statistik deteksi langsung
- 🎮 **Kontrol Interaktif**: Kontrol keyboard lengkap

### 2. **Sistem Standard**
```bash
python realtime_detect_classify.py
```

## 🎮 Kontrol Keyboard

| Tombol | Fungsi |
|--------|--------|
| `Q` atau `ESC` | Keluar dari aplikasi |
| `R` | Reset statistik deteksi |
| `SPACE` | Paksa pemrosesan langsung |
| `+` atau `=` | Tingkatkan interval pemrosesan |
| `-` | Kurangi interval pemrosesan |

## ⚙️ Pengaturan Sistem

### **Interval Pemrosesan**
- **Minimum**: 0.5 detik (untuk sistem powerful)
- **Default**: 2.0 detik (optimal untuk RTX 4050)
- **Maximum**: 10.0 detik (untuk sistem low-end)

### **Confidence Threshold**
- **YOLO Detection**: 0.25 (default)
- **ResNet Classification**: 0.3 (minimum untuk hasil yang akurat)

## 📊 Output dan Statistik

### **Real-time Display**
- 🔍 **Bounding Box**: Kotak deteksi dengan warna per kategori
- 🏷️ **Label**: Nama kategori + confidence score
- 📈 **FPS Counter**: Monitor performa real-time
- ⏱️ **Processing Status**: Status dan countdown timer

### **Statistik Deteksi**
- 📊 **Total Detections**: Jumlah total objek terdeteksi
- 📋 **Per-Category Count**: Jumlah per jenis sampah
- 💾 **Session History**: Riwayat deteksi tersimpan otomatis

### **File Output**
- `outputs/session_stats/detection_session_YYYYMMDD_HHMMSS.json`
- Berisi statistik lengkap sesi deteksi

## 🎯 Tips Penggunaan

### **Untuk Akurasi Terbaik:**
1. 📸 **Jarak optimal**: 30-100 cm dari kamera
2. 💡 **Pencahayaan**: Cahaya yang cukup dan merata
3. 🎭 **Background**: Latar belakang yang tidak terlalu ramai
4. 📐 **Posisi objek**: Objek terlihat jelas dan tidak terpotong

### **Untuk Performa Optimal:**
1. ⏱️ **Interval 2-3 detik**: Untuk sistem RTX 4050
2. 🔄 **Reset stats berkala**: Tekan `R` jika perlu
3. 💻 **Close aplikasi lain**: Untuk performa GPU maksimal
4. 🌡️ **Monitor suhu**: Jaga GPU tidak overheat

## 🚨 Troubleshooting

### **Kamera Tidak Terdeteksi**
```bash
# Coba camera ID berbeda
python optimized_realtime_detection.py
# Edit camera_id di main() function: 0, 1, 2, dst.
```

### **FPS Rendah**
- Tingkatkan interval pemrosesan dengan tombol `+`
- Tutup aplikasi lain yang menggunakan GPU
- Kurangi resolusi kamera (edit di script)

### **Akurasi Rendah**
- Perbaiki pencahayaan
- Posisikan objek lebih dekat ke kamera
- Pastikan objek tidak terpotong frame

### **Error CUDA**
```bash
# Test CUDA support
python test_cuda.py

# Jika CUDA bermasalah, system akan fallback ke CPU
```

## 🎨 Kustomisasi Warna

Warna kategori sampah dalam sistem:

| Kategori | Warna | RGB |
|----------|--------|-----|
| 🗄️ Cardboard | Brown | (139, 69, 19) |
| 🥃 Glass | Cyan | (0, 255, 255) |
| 🥫 Metal | Silver | (192, 192, 192) |
| 📰 Paper | White | (255, 255, 255) |
| 🍶 Plastic | Red | (255, 0, 0) |
| 🥬 Organic | Green | (0, 255, 0) |
| 👕 Textile | Magenta | (255, 0, 255) |
| 🔋 Hazardous | Blue | (0, 0, 255) |
| 🗑️ General Waste | Gray | (128, 128, 128) |

## 📈 Monitoring Performa

### **Metrik Utama**
- **FPS**: Target 15-30 FPS untuk pengalaman smooth
- **Processing Time**: Harus < interval yang diset
- **Memory Usage**: Monitor penggunaan RAM
- **GPU Temperature**: Jaga < 80°C

### **Log Files**
- Session statistics tersimpan otomatis
- Check folder `outputs/session_stats/`
- Format JSON untuk analisis lebih lanjut
