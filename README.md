
# EAS Sistem Pengolahan Sinyal (SPS)

## Physics-Informed Neural Network untuk Sinyal Larik Sensor Gas

Departemen Teknik Instrumentasi  
Fakultas Vokasi  
Institut Teknologi Sepuluh Nopember  
Semester Ganjil 2026/2027

Dosen: Ahmad Radhy, S.Si., M.Si.

KELOMPOK 7 :
- Mochamad Baihaqi Faiz Sandia (2042251001)
- Muhammad Raihan Alfaridzi (2042251007)
- M. Rohim Tri Anggara (2042251082)

## 1. Deskripsi Proyek

Proyek ini mengintegrasikan metode pengolahan sinyal digital,
pemodelan fisika sensor gas, dan Physics-Informed Neural Network
(PINN) menggunakan PyTorch.

Proyek terdiri atas:

1. Prapemrosesan dan analisis sinyal.
2. P1: Identifikasi sistem sensor MOX.
3. P2: Estimasi konsentrasi gas melalui inverse problem.
4. P3: PINN waktu-kontinu dengan automatic differentiation.
5. Bonus: Kompensasi sensor drift.

## 2. Dataset

Dataset berasal dari UCI Machine Learning Repository.

| Dataset | Keterangan | DOI |
|---|---|---|
| UCI 322 | Dynamic gas mixtures | 10.24432/C5WP4C |
| UCI 308 | Gas flow modulation | 10.24432/C5BG7G |
| UCI 270 | Gas sensor array drift | 10.24432/C5MK6M |

Sumber dataset:

- https://doi.org/10.24432/C5WP4C
- https://doi.org/10.24432/C5BG7G
- https://doi.org/10.24432/C5MK6M

Dataset mentah harus tersedia sebelum eksperimen dijalankan.
Gunakan struktur subfolder dataset yang sesuai dengan eas_data.py.

## 3. Instalasi

Persyaratan minimum:

- Python 3.10 atau lebih baru.
- PyTorch 2.2 atau lebih baru.
- NumPy.
- Pandas.
- SciPy.
- Matplotlib.

### Windows PowerShell

Buat virtual environment:

```powershell
python -m venv .venv
```

Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instal dependensi:

```powershell
python -m pip install -r requirements.txt
```

Verifikasi pembacaan dataset:

```powershell
python eas_data.py
```

## 4. Struktur Proyek

```text
EAS/
├── eas_data.py
├── eas_signal.py
├── eas_physics.py
├── eas_pinn.py
├── eas_bonus.py
├── eas_part1_*.py
├── eas_part2_*.py
├── eas_part3_*.py
├── eas_part4_*.py
├── eas_bonus_*.py
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── data/
│   └── cache/
├── models/
├── figures/
└── results/
```

Keterangan:

- data: dataset dan cache hasil prapemrosesan.
- models: checkpoint parameter model.
- figures: visualisasi hasil eksperimen.
- results: tabel, metrik, dan hasil prediksi.

## 5. Menjalankan Eksperimen

Seluruh perintah dijalankan dari direktori utama proyek.

| Bagian | Perintah |
|---|---|
| Part 1 | python eas_pinn.py --part 1 |
| Part 2 | python eas_pinn.py --part 2 |
| Part 3 | python eas_pinn.py --part 3 |
| Part 4 | python eas_pinn.py --part 4 |
| Bonus | python eas_pinn.py --part bonus |
| Seluruh eksperimen | python eas_pinn.py --part all |

Jalankan bagian secara berurutan apabila memulai dari dataset
mentah karena beberapa eksperimen menggunakan cache dan
checkpoint dari bagian sebelumnya.

### Dry run

Memeriksa ketersediaan script dan urutan perintah tanpa
mengeksekusi eksperimen:

```powershell
python eas_pinn.py --part all --dry-run
```

### Validasi hasil yang sudah tersedia

```powershell
python eas_pinn.py --part all --validate-only
```

Mode validasi membutuhkan hasil eksperimen dan checkpoint
yang telah tersedia. Mode tersebut tidak melakukan training
ulang, tetapi beberapa validator dapat memperbarui file hasil.

### Mengulang grid Part 3

```powershell
python eas_pinn.py --part 3 --force-grid
```

Opsi tersebut memaksa training ulang seluruh konfigurasi
grid Part 3.

## 6. Metodologi

### Part 1 — Signal Processing

- Audit timestamp dan kualitas kanal sensor.
- Interpolasi ke grid seragam 100 Hz.
- Analisis DFT dan Welch PSD.
- Filter FIR metode jendela.
- Desimasi dua tahap dari 100 Hz menjadi 1 Hz.
- Turunan Savitzky–Golay.
- Identifikasi respons tangga dan waktu tunda.
- Korelasi silang.
- Filter Butterworth dan rekonstruksi fitur UCI 308.

Kanal S2 pada UCI 322 campuran CO-etilena dikeluarkan
karena memiliki proporsi nilai nonpositif yang tinggi.
Data pemanasan sebelum 1200 detik tidak digunakan.

### Part 2 — P1 System Identification

Model terdiri atas dinamika chamber dan sensor MOX orde satu
dengan kesetimbangan hukum pangkat.

Parameter sensor diidentifikasi melalui multiple shooting
menggunakan simulasi yang dapat didiferensiasi pada PyTorch.

Evaluasi meliputi:

- Koefisien determinasi R2 dan RMSE.
- Free-run simulation.
- Perbandingan konstanta waktu.
- Ablasi model simetris dan asimetris.
- Ablasi dinamika chamber.
- Ablasi ukuran jendela.
- Analisis kegagalan sensor.

### Part 3 — P2 Inverse Problem

Estimator berbasis neural network digunakan untuk menaksir
konsentrasi CO dan etilena.

Parameter fisika P1 dibekukan selama pelatihan.

Grid eksperimen:

- Fraksi label: 1, 0.1, 0.03.
- Physics weight: 0, 0.001, 0.01, 0.1, 1.
- Random seed: 2026, 2027, 2028.
- Total: 45 eksperimen.

Perbandingan dilakukan terhadap data-only dan physics-only
baseline menggunakan RMSE, R2, effective lag, serta residual
fisika.

Pemilihan lambda menggunakan validation loss, bukan data uji.

### Part 4 — P3 Continuous-Time PINN

PINN waktu-kontinu menggunakan Fourier embedding dan
torch.autograd.grad untuk menghitung turunan terhadap waktu.

Model menghasilkan:

- Respons 16 sensor.
- Masukan laten bersama.
- Konstanta waktu sensor.
- Parameter penguatan sensor.

Ambiguitas skala ditangani dengan menetapkan K1 = 1.
Masukan laten dibatasi nonnegatif dan konstanta waktu memiliki
batas bawah fisik.

Evaluasi dilakukan pada tiga kelas sampel UCI 308:

- Experiment 102: Ethanol.
- Experiment 100: Air.
- Experiment 103: Acetone.

Evaluasi meliputi validasi frekuensi, sensitivitas batas bawah
konstanta waktu, serta koefisien variasi antar-sampel.

### Bonus — Sensor Drift Compensation

Regresi konsentrasi UCI 270 menggunakan physics decoder
berbasis hukum pangkat.

Label konsentrasi batch 1 dan 2 digunakan untuk pelatihan.
Batch 3 hingga 10 menyediakan fitur tanpa label untuk
model physics-informed.

Eksperimen terdiri atas:

- Enam jenis gas.
- Data-only dan physics-informed model.
- Tiga random seed.
- Total 36 eksperimen.
- 12221 sampel evaluasi.

Evaluasi bersifat transduktif karena model physics-informed
menggunakan fitur tanpa label dari batch evaluasi.

## 7. File Hasil Utama

File JSON wajib:

```text
results/part1_metrics.json
results/part2_metrics.json
results/part3_results.json
results/part4_results.json
```

File tambahan bagian bonus:

```text
results/bonus_results.json
results/bonus_final_validation.json
```

Seluruh figur tersedia dalam direktori figures.
Tabel hasil eksperimen tersedia dalam direktori results.

## 8. Validasi Implementasi

Hasil validasi pada eksperimen yang telah dilakukan:

| Bagian | Passed | Failed |
|---|---:|---:|
| Part 1 | 56 | 0 |
| Part 2 | 62 | 0 |
| Part 3 | 163 | 0 |
| Part 4 | 267 | 0 |
| Bonus | 139 | 0 |
| Total | 687 | 0 |

Jumlah tersebut merupakan pemeriksaan konsistensi
implementasi, bukan ukuran akurasi model atau nilai akademik.

Pipeline dry run juga berhasil dilakukan.
Reproduksi penuh melalui pipeline gabungan dari direktori
kosong belum diuji secara end-to-end.

## 9. Keterbatasan

- Model fisika orde satu merupakan penyederhanaan dinamika
  sensor MOX.
- Beberapa sensor P1 masih memiliki R2 negatif pada data uji.
- Physics regularization tidak selalu meningkatkan akurasi.
- Parameter P3 belum sepenuhnya teridentifikasi secara unik.
- Hasil kecocokan sinyal P3 yang tinggi tidak selalu diikuti
  kesesuaian model dalam domain frekuensi.
- Physics-informed drift compensation tidak memberikan
  peningkatan pada seluruh jenis gas maupun batch.
- Relative RMSE sangat sensitif terhadap konsentrasi rendah.
- Evaluasi bonus bersifat transduktif.
- Starter kit dikembangkan secara mandiri karena starter kit
  asli belum tersedia saat pengerjaan.

## 10. Penggunaan AI

ChatGPT digunakan sebagai alat bantu penyusunan kode,
debugging, penjelasan algoritma, dan perancangan validasi.

Angka hasil eksperimen diperoleh melalui eksekusi program
Python pada dataset yang digunakan. Pemeriksaan dan pemahaman
terhadap implementasi tetap menjadi tanggung jawab kelompok.

## 11. Referensi

1. Raissi et al. (2019).
   Physics-informed neural networks.
   DOI: 10.1016/j.jcp.2018.10.045.

2. Karniadakis et al. (2021).
   Physics-informed machine learning.
   DOI: 10.1038/s42254-021-00314-5.

3. Fonollosa et al. (2015).
   Reservoir computing for dynamic gas mixtures.
   DOI: 10.1016/j.snb.2015.03.028.

4. Ziyatdinov et al. (2015).
   Gas flow modulation in chemo-sensory systems.
   DOI: 10.1016/j.snb.2014.09.001.

5. Vergara et al. (2012).
   Chemical gas sensor drift compensation.
   DOI: 10.1016/j.snb.2012.01.074.

6. Rodriguez-Lujan et al. (2014).
   Calibration of sensor arrays for pattern recognition.
   DOI: 10.1016/j.chemolab.2014.02.004.

7. Savitzky and Golay (1964).
   Smoothing and differentiation by least squares.
   DOI: 10.1021/ac60214a047.

8. Gustafsson (1996).
   Forward-backward filtering.
   DOI: 10.1109/78.492552.
