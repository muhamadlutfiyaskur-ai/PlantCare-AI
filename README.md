# PlantCare AI

PlantCare AI adalah aplikasi Streamlit untuk membantu mengklasifikasikan foto
daun padi ke dalam tiga kategori: Bacterial Leaf Blight, Brown Spot, dan Leaf
Smut. Hasilnya merupakan alat bantu skrining, bukan diagnosis lapangan.

## Status saat ini

- Dataset asli tetap berada di `rice_leaf_diseases/` dan tidak diubah.
- Salinan pembagian dataset berada di `rice_leaf_diseases_split/`.
- Pembagian per kelas: 28 training, 6 validation, dan 6 testing.
- Model MobileNetV2 terlatih dan metadata preprocessing tersedia di `model/`.
- Evaluasi testing aktual: 17 dari 18 gambar benar (akurasi 94,4%); satu gambar
  Brown Spot diprediksi sebagai Bacterial Leaf Blight. Rincian per kelas dan
  confusion matrix tersedia di `model/evaluation.json`.
- Jumlah testing yang kecil (6 gambar per kelas) membatasi kesimpulan tentang
  kinerja pada foto dan kondisi lapangan yang berbeda.
- `train_model.py` hanya menampilkan laporan jumlah gambar secara default;
  training ulang memerlukan flag persetujuan eksplisit.

## Menyiapkan environment

Gunakan Python 3.12.10. Di Windows PowerShell, environment workspace berada di
`.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

TensorFlow akan mengunduh bobot MobileNetV2 ImageNet ketika training benar-benar
dimulai. Bobot tersebut adalah fitur visual umum, bukan pengganti dataset
penyakit padi.

## Memeriksa dataset

Jalankan audit saja untuk menampilkan jumlah gambar tiap kelas dan memeriksa
duplikat identik lintas split:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

Perintah tersebut tidak melatih model. Training hanya boleh dimulai setelah
dataset dan rencana training disetujui:

```powershell
.\.venv\Scripts\python.exe train_model.py --approve-dataset
```

Training menggunakan MobileNetV2 dengan backbone dibekukan, augmentasi hanya
pada training, early stopping berdasarkan validation, lalu evaluasi pada split
testing yang terpisah. Hasil evaluasi nyata disimpan di `model/evaluation.json`.
Dengan hanya 6 gambar per kelas pada testing, metrik perlu ditafsirkan dengan
hati-hati.

## Menjalankan aplikasi

Setelah model terlatih dan file di folder `model/` tersedia:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Aplikasi menerima JPG, JPEG, dan PNG. Gambar diproses di memori dan tidak
disimpan oleh aplikasi.

## Deployment ke Streamlit Community Cloud

1. Pastikan repository memuat `app.py`, `prediction.py`, `requirements.txt`,
   `README.md`, konfigurasi `.streamlit/`, serta model terlatih dan
   `model/metadata.json`.
2. Dataset asli dan folder `rice_leaf_diseases_split/` dikecualikan melalui
   `.gitignore`; keduanya tidak diperlukan saat aplikasi berjalan.
3. Buat repository GitHub dan unggah file aplikasi serta model. Jangan unggah
   dataset mentah.
4. Di Streamlit Community Cloud, pilih repository, branch, dan `app.py` sebagai
   entry point. Untuk runtime Python 3.14, `requirements.txt` menggunakan
   TensorFlow 2.22.x; pemuatan model dan inferensi telah diuji dengan versi ini.
5. Setelah deployment, uji URL publik dari perangkat dan jaringan internet
   yang berbeda.

Belum ada URL publik sampai repository dibuat dan deployment selesai.
