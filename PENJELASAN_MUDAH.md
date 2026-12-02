# Penjelasan Mudah Proyek: Klasifikasi & Peta Kualitas Udara Indonesia

Panduan ini menjelaskan **apa tujuan proyek ini**, **fungsi masing-masing teknologi** (Docker, Hadoop HDFS, Spark, MongoDB, Website), dan **cara kerja semuanya dari awal sampai akhir** dengan bahasa yang santai dan mudah dipahami.

---

## 1. Proyek Ini Sebenarnya Membahas Apa?

Bayangkan Anda punya **10.000 laporan sensor kualitas udara** dari **23 provinsi di Indonesia** (tersimpan di file [indonesia_kualitas_udara_ispu_enriched.csv](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/data/indonesia_kualitas_udara_ispu_enriched.csv)).

Dari ribuan data itu, proyek ini ingin menjawab dua hal:
1. **Analisis & Klasifikasi**: Bagaimana kondisi udara di tiap daerah—apakah **Aman** (`PM2.5 ≤ 35.0 µg/m³`) atau **Tidak Sehat** (`PM2.5 > 35.0 µg/m³`)—dan bisakah AI menebaknya?
2. **Tampilan Visual (Website)**: Bagaimana supaya hasilnya bisa dilihat dengan mudah oleh siapa saja lewat **Peta Indonesia interaktif** (lengkap dengan data *real-time* hari ini dan prakiraan 3 hari ke depan)?

---

## 2. Alur Besar Cara Kerjanya

```mermaid
flowchart LR
    A["1. File CSV\n(10.000 Data Udara)"] --> B["2. Hadoop HDFS\n(Gudang Penyimpanan)"]
    B --> C["3. Apache Spark\n(Olah Data & Latih AI)"]
    C --> D["4. MongoDB\n(Simpan Hasil Jadi)"]
    D --> E["5. Website Peta\n(http://localhost:8050)"]
    D --> F["MongoDB Compass\n(Lihat Isi Database)"]
```

Semua komponen **2, 3, dan 4** dibungkus dan dijalankan bersama di dalam **Docker**.

---

## 3. Fungsi Masing-Masing Teknologi (Untuk Apa Saja?)

### 🐳 1. Docker (`docker-compose.yml`) — *"Wadah Satu Paket"*
- **Untuk apa?**
  Menginstal Hadoop, Spark, dan MongoDB secara manual di Windows itu rumit dan sering bentrok. **Docker** berfungsi seperti "kotak kontainer" yang membungkus ketiganya agar langsung siap pakai di laptop Anda.
- **Di proyek ini isinya ada 4 kontainer** (lihat [docker-compose.yml](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/docker-compose.yml)):
  - `namenode` & `datanode` → menjalankan **Hadoop HDFS**.
  - `spark` → menjalankan **Apache Spark 3.5.1**.
  - `mongodb` → menjalankan database **MongoDB 6.0**.
- **Cara kerjanya:** Cukup ketik `docker compose up -d`, maka 4 layanan tersebut langsung menyala bersama dalam satu jaringan khusus bernama `bigdata-net` sehingga mereka bisa saling bertukar data.

---

### 📦 2. Hadoop HDFS (`namenode` & `datanode`) — *"Gudang Penyimpanan Raksasa"*
- **Untuk apa?**
  HDFS adalah tempat menyimpan file data mentah sebelum diolah. Di dunia nyata (Big Data), file bisa berukuran puluhan hingga ratusan gigabyte, sehingga harus disimpan secara terpecah/terdistribusi.
- **Cara kerjanya:**
  - `namenode` bertugas seperti **satpam/daftar isi** yang mencatat di mana lokasi file disimpan.
  - `datanode` bertugas sebagai **rak gudang** yang benar-benar menyimpan isi datanya.
  - File CSV Anda diunggah ke HDFS di alamat `hdfs://namenode:9000/data/kualitas_udara/` agar bisa dibaca oleh Spark.

---

### ⚡ 3. Apache Spark & PySpark ([app/pipeline.py](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/app/pipeline.py)) — *"Mesin Pengolah & Otak AI"*
- **Untuk apa?**
  Ini adalah inti pemrosesan data dan kecerdasan buatan (Machine Learning). Spark bertugas membaca data dari gudang HDFS, membersihkannya, membuat analisis statistik, lalu melatih model AI bernama **`LinearSVC`**.
- **Bagaimana cara kerja `pipeline.py` langkah demi langkah?**
  1. **Baca Data**: Mengambil 10.000 baris data mentah dari HDFS.
  2. **Bersih-bersih (Preprocessing)**: Menghapus data duplikat/kosong, mengubah angka teks menjadi angka desimal, dan membuat label target:
     - `PM2.5 > 35.0` → **`Tidak Sehat`** (6.923 data / 69,23%)
     - `PM2.5 ≤ 35.0` → **`Aman`** (3.077 data / 30,77%)
  3. **Analisis Data**: Menghitung top stasiun paling berpolusi, sebaran status per provinsi, dan rata-rata gas polutan.
  4. **Latih AI (`LinearSVC`)**:
     - *Catatan penting*: Kolom `PM2.5` dan `ISPU` **sengaja tidak dimasukkan** ke input AI agar AI tidak "menyontek" kunci jawaban (*anti data leakage*).
     - AI belajar mengenali udara `Aman` atau `Tidak Sehat` murni dari polutan lain (`PM10`, `SO₂`, `NO₂`, `CO`, `O₃`).
     - Data dibagi 80% untuk belajar dan 20% untuk ujian → hasilnya akurasi AI mencapai **90,84%**.
  5. **Uji Kecepatan Skala**: Menguji waktu & akurasi AI pada ukuran data 25%, 50%, dan 100%.

---

### 🍃 4. MongoDB (`db_kualitas_udara`) — *"Lemari Etalase Hasil Jadi"*
- **Untuk apa?**
  Menyimpan hasil akhir dari Spark dalam bentuk dokumen JSON agar **cepat dibaca** oleh aplikasi lain (seperti website). Tanpa MongoDB, website harus menyuruh Spark menghitung ulang 10.000 data setiap kali halaman dibuka—itu akan sangat lambat.
- **Apa saja yang disimpan di MongoDB?**
  Di dalam database **`db_kualitas_udara`** ada 2 koleksi (*collection*):
  1. **`ringkasan_analisis`** (`2` dokumen): Rata-rata polutan untuk kategori *Aman* vs *Tidak Sehat*.
  2. **`hasil_prediksi`** (`50` dokumen): Contoh hasil tebakan AI `LinearSVC` lengkap dengan nama stasiun, provinsi, nilai polutan, label asli, dan hasil prediksi AI.
- **Hubungannya dengan MongoDB Compass:**
  Karena port MongoDB (`27017`) dibuka ke Windows, Anda bisa memakai aplikasi **MongoDB Compass** (`mongodb://localhost:27017`) untuk mengintip isi 2 koleksi tersebut secara visual.

---

### 🌐 5. Website Portal ([web/server.py](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/server.py) & `web/static/`) — *"Layar Display Interaktif"*
- **Untuk apa?**
  Menampilkan seluruh hasil proyek Big Data ini dalam bentuk visual yang mudah dipahami pengguna di browser (`http://localhost:8050`).
- **Bagaimana cara kerjanya?**
  - **Backend (`web/server.py`)** memakai **FastAPI**:
    - Mengambil data 23 provinsi dari dataset CSV dan membaca status/sampel dari **MongoDB** (jika Docker menyala).
    - Menghubungi **Open-Meteo Air Quality API** untuk mengambil kondisi udara **real-time hari ini** dan **prakiraan 3 hari ke depan** (`H+1`, `H+2`, `H+3`), lalu mengklasifikasikannya menggunakan model `LinearSVC`.
  - **Frontend (`index.html`, `styles.css`, `app.js`)**:
    - Menampilkan **Peta Indonesia 34 provinsi** (hijau = baik, kuning/oranye = sedang/waspada, merah = tidak sehat, abu-abu = belum ada data di dataset).
    - Menyediakan tombol switch **`Data CSV`** vs **`Real-Time Hari Ini`**, tampilan **`Tampilan Peta`** vs **`Histogram`**, **Prakiraan 3 Hari Ke Depan**, serta **Simulator LinearSVC** untuk mengetes angka polutan sendiri.

---

## 4. Cara Menjalankan & Mematikan (Ringkas)

### Menjalankan Semuanya:
1. **Nyalakan Docker** (pastikan Docker Desktop sudah buka):
   ```powershell
   docker compose up -d
   ```
2. **Jalankan Pipeline Spark (HDFS → AI → MongoDB)**:
   ```powershell
   docker exec -it spark spark-submit --master local[*] --conf spark.jars.ivy=/tmp/.ivy2 --packages org.mongodb.spark:mongo-spark-connector_2.12:10.3.0 /app/pipeline.py
   ```
3. **Nyalakan Website**:
   ```powershell
   uvicorn web.server:app --host 127.0.0.1 --port 8050
   ```
   Buka browser: **[http://localhost:8050](http://localhost:8050)**

### Mematikan:
- **Matikan Website**: Tekan **`Ctrl + C`** di terminal `uvicorn`.
- **Matikan Docker**: Jalankan `docker compose down`.
