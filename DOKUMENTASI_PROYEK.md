# Dokumentasi Lengkap Proyek Big Data: Klasifikasi & Pemantauan Kualitas Udara Indonesia

Dokumen ini menjelaskan **apa tujuan proyek ini**, **teknologi apa saja yang dipakai**, dan **bagaimana alur kerja sistem dari awal hingga akhir** (mulai dari Docker, Hadoop HDFS, PySpark MLlib, MongoDB, hingga Website Peta Interaktif Indonesia).

---

## 1. Proyek Ini Membahas Tentang Apa?

Proyek ini adalah sistem **Big Data & Machine Learning End-to-End** bertema **"Klasifikasi Kualitas Udara Indonesia"**.

Inti masalah yang diselesaikan:
1. Mengolah data pemantauan polusi udara Indonesia ([indonesia_kualitas_udara_ispu_enriched.csv](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/data/indonesia_kualitas_udara_ispu_enriched.csv)) sebanyak **10.000 baris observasi** (26 kolom) yang tersebar di **23 provinsi** di Indonesia.
2. Menentukan apakah kondisi udara di suatu wilayah termasuk **Aman** (`PM2.5 ≤ 35.0 µg/m³`) atau **Tidak Sehat** (`PM2.5 > 35.0 µg/m³`) sesuai ambang batas baku mutu udara.
3. Melatih model Machine Learning (**Linear Support Vector Classifier / LinearSVC**) di atas **Apache Spark MLlib** untuk memprediksi status kualitas udara **hanya dari polutan pendamping** (`PM10`, `SO₂`, `NO₂`, `CO`, `O₃`) tanpa melihat nilai `PM2.5` ataupun `ISPU` secara langsung (untuk mencegah *data leakage*).
4. Menyimpan hasil analisis dan prediksi ke database NoSQL **MongoDB**, lalu menampilkannya ke dalam **Portal Web Interaktif** dengan peta Indonesia, mode **Real-Time Hari Ini**, serta **Prakiraan 3 Hari Ke Depan (H+1, H+2, H+3)**.

---

## 2. Arsitektur Sistem & Alur Kerja (End-to-End)

```mermaid
flowchart LR
    CSV["Dataset CSV Lokal\n(./data/indonesia_kualitas_udara_ispu_enriched.csv)"] -->|hdfs dfs -put| HDFS["Hadoop HDFS\n(namenode + datanode)\nhdfs://namenode:9000/data/kualitas_udara/"]
    HDFS -->|spark.read.csv| SPARK["Apache Spark 3.5.1 + MLlib\n(/app/pipeline.py)"]
    SPARK -->|Write Analisis & 50 Sampel Prediksi| MONGO["MongoDB 6.0\n(db_kualitas_udara)\nPort 27017"]
    MONGO -->|Visualisasi & Query| COMPASS["MongoDB Compass\n(mongodb://localhost:27017)"]
    MONGO -->|PyMongo Read| WEB["Backend FastAPI\n(web/server.py)\nPort 8050"]
    CSV -->|Fallback & Statistik 23 Provinsi| WEB
    OPENMETEO["Open-Meteo Air Quality API\n(Real-Time & Prakiraan 96 Jam)"] -->|Live JSON| WEB
    WEB -->|REST API| UI["Website Peta Indonesia\n(http://localhost:8050)"]
```

---

## 3. Penjelasan Cara Kerja Setiap Komponen

### A. Docker Compose ([docker-compose.yml](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/docker-compose.yml))
Docker Compose berfungsi sebagai "wadah virtual" agar 4 layanan Big Data berjalan bersamaan di laptop Anda dalam satu jaringan internal bernama `bigdata-net`, tanpa perlu menginstal Hadoop, Spark, dan MongoDB satu per satu di Windows:

1. **`namenode` (`bde2020/hadoop-namenode:2.0.0-hadoop3.2.1-java8`)**
   - Berperan sebagai "otak/direktori indeks" pada sistem file terdistribusi **Hadoop HDFS**.
   - Membuka port **`9870`** (untuk melihat isi HDFS lewat browser di `http://localhost:9870`) dan port **`9000`** (jalur komunikasi data antar container).
   - Folder `./data` di laptop Anda di-mount ke `/data` di dalam kontainer ini.
2. **`datanode` (`bde2020/hadoop-datanode:2.0.0-hadoop3.2.1-java8`)**
   - Berperan sebagai tempat penyimpanan fisik blok-blok data HDFS yang dikelola oleh `namenode`.
3. **`spark` (`apache/spark:3.5.1-python3`)**
   - Mesin komputasi terdistribusi tempat skrip PySpark ([app/pipeline.py](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/app/pipeline.py)) dieksekusi.
   - Folder `./app` di laptop Anda di-mount ke `/app` di dalam kontainer.
4. **`mongodb` (`mongo:6.0`)**
   - Database NoSQL berbasis dokumen JSON/BSON yang membuka port **`27017`** ke laptop Anda, sehingga bisa diakses oleh Spark, Website FastAPI, maupun **MongoDB Compass**.

---

### B. Skrip Utama Big Data PySpark ([app/pipeline.py](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/app/pipeline.py))
Ketika Anda menjalankan perintah `spark-submit` di dalam kontainer `spark`, skrip ini bekerja dalam **5 tahap berurutan**:

1. **Tahap 1 — Ingestion dari HDFS**
   - Spark membaca file CSV langsung dari kluster HDFS (`hdfs://namenode:9000/data/kualitas_udara/indonesia_kualitas_udara_ispu_enriched.csv`).
   - Menampilkan struktur kolom (*schema*), tipe data, jumlah baris awal (**10.000 baris**, **26 kolom**), dan 5 baris sampel.
2. **Tahap 2 — Preprocessing & Pembuatan Label Biner**
   - Menghapus duplikasi (`dropDuplicates()`), mengonversi seluruh kolom polutan & cuaca ke tipe numerik (`DoubleType`), dan membuang baris yang kosong (*missing values*) pada polutan utama.
   - Membuat kolom target klasifikasi biner:
     - `label = 1.0` (**Tidak Sehat**) jika `pm25_concentration_ugm3 > 35.0` → **6.923 baris (69,23%)**
     - `label = 0.0` (**Aman**) jika `pm25_concentration_ugm3 <= 35.0` → **3.077 baris (30,77%)**
3. **Tahap 3 — Tiga Analisis Eksploratif (Spark SQL / DataFrame API)**
   - **Analisis 1**: Rata-rata dan nilai maksimum polutan per stasiun pemantau (Top 10 PM2.5 tertinggi).
   - **Analisis 2**: Distribusi jumlah observasi `Aman` vs `Tidak Sehat` per provinsi.
   - **Analisis 3**: Perbandingan rata-rata polutan lain (`PM10`, `SO₂`, `NO₂`, `CO`, `O₃`) pada udara `Aman` vs `Tidak Sehat`.
4. **Tahap 4 — Machine Learning dengan Spark MLlib (`LinearSVC`)**
   - **Pencegahan Data Leakage**: Kolom `pm25_concentration_ugm3` dan `ISPU` **tidak dimasukkan ke fitur** karena keduanya adalah sumber pembuat label. Model hanya belajar dari 5 polutan lain: `pm10_concentration_ugm3`, `sulfur_dioxide_so2_ugm3`, `nitrogen_dioxide_no2_ugm3`, `carbon_monoxide_co_ugm3`, dan `ozone_o3_ugm3`.
   - Fitur digabungkan dengan `VectorAssembler` lalu dinormalisasi skalanya dengan `StandardScaler`.
   - Data dibagi **80% Latih (8.079 sampel)** dan **20% Uji (1.921 sampel)**, kemudian dilatih dengan algoritma **`LinearSVC`**.
   - **Hasil Evaluasi (Dataset Penuh)**:
     - **Accuracy**: `90.84 %`
     - **Precision**: `90.96 %`
     - **Recall**: `90.84 %`
     - **F1-Score**: `90.88 %`
   - **Eksperimen Skala Data (25%, 50%, 100%)**:
     - `25%` (`2.040` train / `493` test) → Accuracy `91.48%`, F1 `91.49%`, Waktu `4.417 s`
     - `50%` (`4.108` train / `965` test) → Accuracy `90.98%`, F1 `91.09%`, Waktu `2.424 s`
     - `100%` (`8.079` train / `1.921` test) → Accuracy `90.84%`, F1 `90.88%`, Waktu `3.331 s`
5. **Tahap 5 — Penyimpanan & Verifikasi MongoDB**
   - Menggunakan konektor `org.mongodb.spark:mongo-spark-connector_2.12:10.3.0`, Spark membuang kolom bertipe `VectorUDT` agar kompatibel dengan BSON MongoDB, lalu menyimpan:
     - Agregasi kategori ke koleksi **`ringkasan_analisis`** (`2` dokumen).
     - `50` sampel prediksi lengkap (`lokasi_stasiun`, `provinsi`, nilai polutan, `label_aktual`, `kategori_prediksi`, `model="Linear SVC"`, `sumber="Spark MLlib"`) ke koleksi **`hasil_prediksi`**.
   - Terakhir, Spark membaca kembali (`read`) 5 dokumen pertama dari koleksi `hasil_prediksi` di MongoDB dan menampilkannya di terminal sebagai bukti integrasi berhasil.

---

### C. MongoDB & MongoDB Compass
- **MongoDB 6.0** berjalan di kontainer `mongodb` dengan database bernama **`db_kualitas_udara`**.
- Karena port `27017` dibuka ke host Windows, Anda bisa membuka aplikasi **MongoDB Compass**, menyambungkan ke `mongodb://localhost:27017`, dan melihat langsung isi dokumen pada koleksi `hasil_prediksi` serta `ringkasan_analisis`.

---

### D. Website Portal Kualitas Udara ([web/server.py](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/server.py) & `web/static/`)
Agar hasil proyek Big Data ini mudah dipresentasikan secara visual kepada pengguna umum maupun dosen penguji, dibangun sebuah aplikasi web berbasis **FastAPI**:

1. **Backend ([web/server.py](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/server.py))**
   - Memuat dataset CSV (`10.000` observasi, `23` provinsi) dan melatih model `LinearSVC` lokal yang selaras dengan logika Spark MLlib.
   - Menghubungi **MongoDB** (`localhost:27017`) lewat `pymongo` untuk menampilkan status `MONGODB AKTIF (50 DOK)` beserta sampel dokumen `hasil_prediksi` (otomatis beralih ke mode CSV jika Docker/MongoDB sedang dimatikan).
   - Menyediakan endpoint **`/api/provinces/realtime`** dan **`/api/provinces/{province_name}/forecast3d`** yang terhubung ke **Open-Meteo Air Quality API** untuk mengambil data kualitas udara *real-time* hari ini dan prakiraan per jam 3 hari ke depan, lalu mengklasifikasikannya menggunakan model `LinearSVC`.
2. **Frontend ([index.html](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/static/index.html), [styles.css](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/static/styles.css), [app.js](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/static/app.js))**
   - **Peta Choropleth Indonesia (34 Provinsi)** menggunakan file [indonesia-prov.geojson](file:///c:/Users/prati/Desktop/proyek-kualitas-udara/web/static/indonesia-prov.geojson) dengan latar belakang transparan menyatu dengan desain halaman, pewarnaan hijau→kuning→oranye→merah sesuai tingkat `PM2.5` (dan abu-abu untuk provinsi yang belum ada di dataset).
   - **Switch Mode Data**: Bisa berpindah antara **`Data CSV`** (historis & model dataset Anda) dan **`Real-Time Hari Ini`** (kondisi live dari Open-Meteo), serta switch tampilan **`Tampilan Peta`** vs **`Histogram`**.
   - **Detail & Perkiraan Wilayah**: Menampilkan rata-rata 6 polutan, cuaca (suhu, kelembapan, angin, stagnasi), grafik tren 12 observasi terakhir, dan stasiun pemantau utama.
   - **Prakiraan 3 Hari Ke Depan (H+1, H+2, H+3)**: Menampilkan perbandingan prakiraan **Besok**, **Lusa**, dan **H+3** dari dua sumber sekaligus (**API Live Open-Meteo + LinearSVC** dan **Proyeksi Tren Dataset CSV + LinearSVC**).
   - **Simulator `LinearSVC`**: Form interaktif untuk memasukkan nilai `PM10`, `SO₂`, `NO₂`, `CO`, dan `O₃` secara manual guna menguji hasil prediksi `Aman` vs `Tidak Sehat`.

---

## 4. Ringkasan Perintah Menjalankan Semuanya

1. **Menyalakan Ekosistem Big Data (Docker)**:
   ```powershell
   docker compose up -d
   ```
2. **Menjalankan Pipeline Spark MLlib -> MongoDB**:
   ```powershell
   docker exec -it spark spark-submit --master local[*] --conf spark.jars.ivy=/tmp/.ivy2 --packages org.mongodb.spark:mongo-spark-connector_2.12:10.3.0 /app/pipeline.py
   ```
3. **Menyalakan Website Portal (FastAPI)**:
   ```powershell
   uvicorn web.server:app --host 127.0.0.1 --port 8050
   ```
   Lalu buka **[http://localhost:8050](http://localhost:8050)** di browser.

---

## 5. Poin Penting untuk Presentasi / Tanya-Jawab (Sidang)

- **Kenapa pakai Hadoop HDFS + Spark + MongoDB?**
  - **HDFS** digunakan untuk menyimpan dataset mentah secara terdistribusi. **Spark** memproses data dan melatih model `LinearSVC` secara paralel. **MongoDB** menyimpan hasil akhir yang terstruktur dalam format dokumen JSON agar cepat dibaca oleh aplikasi web/API tanpa harus menjalankan ulang pemrosesan Spark setiap kali ada pengguna membuka website.
- **Kenapa `PM2.5` tidak dimasukkan sebagai fitur pelatihan `LinearSVC`?**
  - Karena label target (`Aman` / `Tidak Sehat`) dibuat langsung dari aturan `PM2.5 > 35.0`. Jika `PM2.5` ikut menjadi fitur input model, maka akurasi akan menjadi 100% semu (*data leakage*). Dengan mengeluarkan `PM2.5`, model `LinearSVC` benar-benar diuji memprediksi bahaya udara dari polutan lain (`PM10`, `SO₂`, `NO₂`, `CO`, `O₃`) dan berhasil mencapai akurasi **90,84%**.
- **Apa bedanya mode `Data CSV` dan `Real-Time Hari Ini` di website?**
  - Mode `Data CSV` menampilkan pola historis dan hasil pemodelan dataset proyek (`10.000` baris), sedangkan mode `Real-Time Hari Ini` menarik kondisi udara jam berjalan dari Open-Meteo API lalu mengklasifikasikannya menggunakan model `LinearSVC` yang sama.
