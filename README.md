# SISTEM MONITORING KADAR KOLESTEROL NON-INVASIVE DENGAN METODE PHOTOPLETHYSMOGRAPHY BERBASIS IOT

Repository ini berisi data pengujian, data kalibrasi, serta _listing code_ yang digunakan dalam penelitian skripsi sebagai lampiran digital.

## Identitas Peneliti
* **Nama:** TB Gevin Aulia Aziz
* **NIM:** 3332220110
* **Program Studi:** Teknik Elektro
* **Fakultas:** Teknik
* **Institusi:** Universitas Sultan Ageng Tirtayasa
* **Tahun:** 2026

## Struktur Repository

```text
├── DATA/                   # Berisi dataset hasil kalibrasi sensor dan pengujian alat/sistem
└── PROGRAM/                # Berisi program firmware
    └── Kolestrack_FinalHiveMQ/     # Berisi program utama dan inference CNN-1D
        ├── Kolestrack_FinalHiveMQ.ino/    # Program ESP32S3 Zero Mini Development
        ├── cnn_preprocessing.h/           # Program Preprocessing
        └── model_kolesterol.h/            # Model CNN-1D
