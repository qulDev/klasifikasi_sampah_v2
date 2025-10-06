# 🎥 Real-Time Waste Classification Guide

## 🚀 Menjalankan Sistem Real-Time

### 1. **🎯 Sistem Waste-Focused (TERBARU - DIREKOMENDASIKAN)**
```bash
python waste_focused_detection.py
```

**Fitur Utama:**
- 🚫 **Tidak memindai wajah**: Hanya fokus pada objek sampah
- 🎯 **Detection Zone**: Zona hijau untuk area deteksi optimal
- ⏱️ **Jeda Pemrosesan**: 1.5 detik default (lebih responsif)
- 📏 **Filter Ukuran**: Hanya objek yang wajar untuk dipegang
- 🔍 **Confidence Tinggi**: Threshold 0.4 untuk akurasi maksimal

### 2. **Sistem Optimized (Umum)**
```bash
python optimized_realtime_detection.py
```

### 3. **Sistem Standard**
```bash
python realtime_detect_classify.py
```

## 🎯 Panduan Penggunaan Waste-Focused Mode

### **📋 Instruksi Utama:**
1. **🗑️ Pegang objek sampah** di dalam zona hijau (DETECTION ZONE)
2. **📏 Jarak optimal**: 30-100 cm dari kamera
3. **💡 Pencahayaan**: Pastikan objek terlihat jelas
4. **⏱️ Tunggu interval**: Sistem memproses setiap 1.5 detik

### **✅ Objek yang Dideteksi:**
- 🍶 **Botol dan wadah**: bottle, cup, bowl
- 🍴 **Peralatan makan**: fork, knife, spoon
- 🍎 **Makanan organik**: banana, apple, sandwich, dll
- 📱 **Elektronik**: cell phone, laptop, mouse
- 👜 **Tekstil**: backpack, handbag, tie
- 📰 **Kertas**: book, newspaper
- ⚽ **Lainnya**: sports ball, umbrella, clock

### **🚫 Yang TIDAK Dideteksi:**
- 👤 **Wajah dan orang** (person class dikecualikan)
- 🚗 **Kendaraan** (car, truck, dll)
- 🏠 **Furniture besar** (chair, table, dll)
- 🐕 **Hewan** (dog, cat, dll)

## 🎮 Kontrol Keyboard

| Tombol | Fungsi |
|--------|--------|
| `Q` atau `ESC` | Keluar dari aplikasi |
| `R` | Reset statistik deteksi |
| `SPACE` | Paksa pemrosesan langsung |
| `+` atau `=` | Tingkatkan interval pemrosesan |
| `-` | Kurangi interval pemrosesan |

## ⚙️ Pengaturan Sistem

### **Interval Pemrosesan (Waste-Focused)**
- **Minimum**: 0.5 detik
- **Default**: 1.5 detik (optimal untuk objek dipegang)
- **Maximum**: 5.0 detik

### **Confidence Threshold**
- **YOLO Detection**: 0.4 (lebih selektif)
- **ResNet Classification**: 0.5 (akurasi tinggi)

### **Detection Zone**
- **Lebar**: 60% dari frame
- **Tinggi**: 70% dari frame  
- **Posisi**: Center-bottom (area pegangan optimal)

## 📊 Output dan Statistik

### **Real-time Display**
- 🎯 **Detection Zone**: Kotak hijau sebagai area fokus
- 🔍 **Bounding Box**: Kotak deteksi dengan warna per kategori
- 🏷️ **Label**: 🗑️ untuk klasifikasi sampah, 📦 untuk deteksi YOLO
- 📈 **FPS Counter**: Monitor performa real-time
- ⏱️ **Processing Status**: "Ready" atau countdown timer

### **Statistik Deteksi**
- 📊 **Total Detections**: Jumlah total objek sampah terdeteksi
- 📋 **Recent Waste**: 4 kategori sampah terakhir yang terdeteksi
- 💾 **Session History**: Riwayat tersimpan sebagai `waste_focused_session_*.json`

## 🎯 Tips Penggunaan Optimal

### **Untuk Akurasi Terbaik:**
1. 🎯 **Posisi objek**: Pastikan objek berada di dalam zona hijau
2. 📸 **Jarak**: 30-100 cm dari kamera (tidak terlalu dekat/jauh)
3. 💡 **Pencahayaan**: Cahaya yang cukup pada objek
4. 🤲 **Cara pegang**: Pegang objek dengan stabil, tidak bergerak terlalu cepat
5. 🔄 **Background**: Latar belakang yang tidak terlalu ramai

### **Untuk Performa Optimal:**
1. ⏱️ **Interval 1.5-2 detik**: Optimal untuk RTX 4050
2. 🔄 **Reset stats**: Tekan `R` jika diperlukan
3. 💻 **Close aplikasi lain**: Untuk performa GPU maksimal
4. 🌡️ **Monitor suhu**: Jaga GPU tidak overheat

## 🚨 Troubleshooting

### **Objek Tidak Terdeteksi**
- ✅ **Pastikan objek di zona hijau**: Pindahkan ke dalam kotak hijau
- ✅ **Cek ukuran objek**: Tidak terlalu kecil atau besar
- ✅ **Tingkatkan pencahayaan**: Objek harus terlihat jelas
- ✅ **Tunggu interval**: Biarkan sistem memproses (1.5 detik)

### **Terlalu Banyak False Detection**
- ⬆️ **Naikkan confidence**: Edit `confidence_threshold` di script
- 📏 **Objek dalam ukuran wajar**: Pastikan ukuran masuk akal untuk dipegang
- 🎯 **Posisi dalam zona**: Jangan di luar zona hijau

### **Deteksi Wajah Masih Muncul**
- ✅ **Gunakan script yang benar**: `waste_focused_detection.py`
- ✅ **Periksa kelas deteksi**: "person" sudah dikecualikan
- ✅ **Restart aplikasi**: Tutup dan buka ulang

## 🔧 Kustomisasi Lanjutan

### **Mengubah Detection Zone**
Edit di fungsi `set_detection_zone()`:
```python
zone_width = int(w * 0.6)  # Ubah 0.6 untuk lebar zona
zone_height = int(h * 0.7)  # Ubah 0.7 untuk tinggi zona
```

### **Menambah/Mengurangi Kelas Objek**
Edit `waste_related_classes` set di konstruktor:
```python
self.waste_related_classes = {
    'bottle', 'cup',  # Tambah/hapus kelas di sini
    # ... dll
}
```

### **Mengubah Ukuran Filter**
Edit di `filter_objects_by_size()`:
```python
min_area = frame_area * 0.005  # Minimum 0.5% frame
max_area = frame_area * 0.25   # Maximum 25% frame
```

## 🎨 Kustomisasi Warna

Warna kategori sampah dalam sistem:

| Kategori | Warna | RGB | Label |
|----------|--------|-----|-------|
| 🗄️ Cardboard | Brown | (139, 69, 19) | 🗑️ cardboard |
| 🥃 Glass | Cyan | (0, 255, 255) | 🗑️ glass |
| 🥫 Metal | Silver | (192, 192, 192) | 🗑️ metal |
| 📰 Paper | White | (255, 255, 255) | 🗑️ paper |
| 🍶 Plastic | Red | (255, 0, 0) | 🗑️ plastic |
| 🥬 Organic | Green | (0, 255, 0) | 🗑️ organic |
| 👕 Textile | Magenta | (255, 0, 255) | 🗑️ textile |
| 🔋 Hazardous | Blue | (0, 0, 255) | 🗑️ hazardous |
| 🗑️ General Waste | Gray | (128, 128, 128) | 🗑️ general_waste |
| 📦 YOLO Detection | Yellow | (0, 255, 255) | 📦 [object_name] |

## 📈 Monitoring Performa

### **Metrik Utama (Waste-Focused)**
- **FPS**: Target 20-30 FPS untuk smooth experience
- **Processing Time**: Harus < 1.5 detik
- **Detection Accuracy**: Hanya objek dalam zona hijau
- **Memory Usage**: Monitor penggunaan RAM/GPU

### **Log Files**
- Session statistics: `outputs/session_stats/waste_focused_session_YYYYMMDD_HHMMSS.json`
- Mode: `waste_focused`
- Detection zone coordinates tersimpan
- Filter statistics tersedia
