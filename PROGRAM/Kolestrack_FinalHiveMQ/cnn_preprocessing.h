/*
  ==================================================================
  TAHAP 2 — PREPROCESSING FIRMWARE UNTUK CNN (murni Serial, TANPA TFLite/WiFi)
  ==================================================================
  Mereplikasi PERSIS fungsi preprocessing() di CNN_Kolesterol.ipynb:

    1. raw ADC 500 sampel x 4 kanal (IR_L, Red_L, IR_R, Red_R)
    2. hitung ratio_L = Red_L/(IR_L+1e-8), ratio_R = Red_R/(IR_R+1e-8)
       -> jadi 500 x 6 kanal (IR_L, Red_L, IR_R, Red_R, ratio_L, ratio_R)
    3. bandpass 0.5-5Hz order-4 tiap kanal (SEMUA 6 kanal, termasuk rasio)
    4. min-max normalize ke [0,1] PER KANAL, PER WINDOW (bukan konstanta tetap)

  Output akhir: array float [500][6], siap jadi input TFLite Micro (tahap 3).

  CARA VALIDASI (WAJIB sebelum lanjut ke tahap 3):
  1. Ambil satu window raw ADC 500-sampel dari datasetv4.csv (pasien/pengukuran manapun)
  2. Jalankan preprocessing yang SAMA di Python (fungsi preprocessing() di notebook)
  3. Feed raw ADC yang SAMA ke fungsi preprocessSignal() di file ini
  4. Bandingkan hasil [500][6] dari kedua sisi -- harus SANGAT dekat (toleransi kecil
     karena floating point/edge filter, tapi bukan beda jauh)
  ==================================================================
*/

#ifndef CNN_PREPROCESSING_H
#define CNN_PREPROCESSING_H

#include <math.h>
#include <string.h>

#define FS         100
#define N_SAMPLES  500
#define N_RAW_CH   4    // IR_L, Red_L, IR_R, Red_R
#define N_CH       6    // + ratio_L, ratio_R
#define N_SECTIONS 4    // order-4 bandpass = 4 biquad (Second-Order Sections)
#define FILTFILT_PADLEN 27 // tambahan

// ---- Koefisien Butterworth bandpass 0.5-5Hz, order 4, fs=100Hz ----
// KHUSUS untuk CNN -- BEDA dari filter 0.5-8Hz yang dipakai di RF!
// Dihasilkan dari scipy.signal.butter(4, [0.5/50, 5.0/50], btype='band', output='sos')
//
// PENTING: dipecah jadi 4 biquad (Second-Order Sections) BUKAN 1 filter
// order-8 tunggal. Direct-form order-tinggi TIDAK STABIL di float32 --
// sudah dibuktikan meledak jadi NaN/Inf dalam <100 sampel (lihat histori
// debug). SOS cascade jauh lebih stabil numerik karena tiap section cuma
// perlu handle 2 pole, bukan 8 pole sekaligus dalam satu rekursi.
// Format tiap baris: {b0, b1, b2, a0(=1), a1, a2}
static const float SOS[N_SECTIONS][6] = {
    {0.0002831443f, 0.0005662887f, 0.0002831443f, 1.0000000000f, -1.5748510460f, 0.6304737446f},
    {1.0000000000f, 2.0000000000f, 1.0000000000f, 1.0000000000f, -1.7380467745f, 0.8237521956f},
    {1.0000000000f, -2.0000000000f, 1.0000000000f, 1.0000000000f, -1.9346388743f, 0.9360197071f},
    {1.0000000000f, -2.0000000000f, 1.0000000000f, 1.0000000000f, -1.9787275621f, 0.9797459778f},
};

// ---- Initial condition factors (zi) per section -- dari scipy.signal.sosfilt_zi(sos) ----
// WAJIB dipakai agar transient di awal sinyal tidak mendominasi seluruh window
// (pole terlambat/slow-decay di section terakhir, tanpa zi transient bisa
// menjalar ke ratusan sampel). Cara pakai: SEMUA section di-scale pakai SATU
// nilai edge yang sama (x[0] untuk forward pass, rev[0] untuk reverse pass)
// -- BUKAN di-scale ulang per section pakai output section sebelumnya.
static const float ZI[N_SECTIONS][2] = {
    {0.020079f, -0.012554f},
    {0.929953f, -0.762462f},
    {-0.950315f, 0.950315f},
    {-0.000000f, 0.000000f},
};

// Indeks kanal, urutan HARUS sama dengan CFG['col_channels'] Python:
// ["IR_L", "Red_L", "IR_R", "Red_R"] lalu ditambah ratio_L, ratio_R
enum ChannelIndex {
    CH_IR_L  = 0,
    CH_RED_L = 1,
    CH_IR_R  = 2,
    CH_RED_R = 3,
    CH_RATIO_L = 4,
    CH_RATIO_R = 5
};

// ================================================================
// 1. FILTER: SOS Cascade (4 biquad berurutan) -- STABIL di float32
// ================================================================
// Terapkan SATU biquad (Direct Form II Transposed) dengan initial state custom
static void biquad_apply_zi(const float* x, float* y, int n, const float* sec,
                             float z1_init, float z2_init) {
    float b0=sec[0], b1=sec[1], b2=sec[2], a1=sec[4], a2=sec[5]; // sec[3]=a0=1, diabaikan
    float z1 = z1_init, z2 = z2_init;
    for (int i = 0; i < n; i++) {
        float xn = x[i];
        float yn = b0*xn + z1;
        z1 = b1*xn + z2 - a1*yn;
        z2 = b2*xn - a2*yn;
        y[i] = yn;
    }
}

// Jalankan 4 biquad berurutan, SEMUA di-init pakai SATU nilai edge yang sama
// (x0_scale) -- ini KUNCI supaya transient di awal tidak meledak/dominan.
static void sos_cascade_zi(const float* x, float* y, int n, float x0_scale) {
    static float buf[N_SAMPLES + 2 * FILTFILT_PADLEN];
    biquad_apply_zi(x, y, n, SOS[0], ZI[0][0]*x0_scale, ZI[0][1]*x0_scale);
    for (int s = 1; s < N_SECTIONS; s++) {
        memcpy(buf, y, sizeof(float) * n);
        biquad_apply_zi(buf, y, n, SOS[s], ZI[s][0]*x0_scale, ZI[s][1]*x0_scale);
    }
}

// Zero-phase (forward + reverse) DENGAN zi initialization -- meniru scipy
// sosfiltfilt. Forward pass di-scale pakai raw[0], reverse pass (setelah
// larik dibalik) di-scale pakai titik awal larik yang sudah dibalik itu.
// CATATAN: versi ini belum termasuk edge-padding (odd-reflection) penuh
// seperti default scipy -- presisi sudah jauh lebih baik dari versi awal
// (korelasi per kanal 0.90-0.99 vs referensi Python), tapi bagian PALING
// UJUNG window (~idx 0 dan ~idx 499) masih bisa py sedikit meleset lebih
// besar dari bagian tengah. Lihat instruksi validasi di bawah.
static void bandpass_filtfilt(const float* raw, float* out, int n) {
    static float ext[N_SAMPLES + 2 * FILTFILT_PADLEN];
    static float fwd[N_SAMPLES + 2 * FILTFILT_PADLEN];
    static float rev[N_SAMPLES + 2 * FILTFILT_PADLEN];
    static float bwd[N_SAMPLES + 2 * FILTFILT_PADLEN];
    const int P = FILTFILT_PADLEN;
    const int m = n + 2 * P;

    // perpanjangan "odd" seperti scipy: [2*x[0]-x[P..1], x, 2*x[n-1]-x[n-2..n-1-P]]
    for (int i = 0; i < P; i++) ext[i] = 2.0f * raw[0] - raw[P - i];
    for (int i = 0; i < n; i++) ext[P + i] = raw[i];
    for (int i = 0; i < P; i++) ext[P + n + i] = 2.0f * raw[n - 1] - raw[n - 2 - i];

    sos_cascade_zi(ext, fwd, m, ext[0]);
    for (int i = 0; i < m; i++) rev[i] = fwd[m - 1 - i];
    sos_cascade_zi(rev, bwd, m, rev[0]);
    for (int i = 0; i < n; i++) out[i] = bwd[m - 1 - (P + i)];   // buang bagian perpanjangan
}

// ================================================================
// 2. MIN-MAX NORMALIZE (per kanal, per window -- bukan konstanta tetap)
// ================================================================
static void minmax_normalize(float* ch, int n) {
    float mn = ch[0], mx = ch[0];
    for (int i = 1; i < n; i++) {
        if (ch[i] < mn) mn = ch[i];
        if (ch[i] > mx) mx = ch[i];
    }
    float range = mx - mn;
    if (range > 1e-8f) {
        for (int i = 0; i < n; i++) ch[i] = (ch[i] - mn) / range;
    }
    // kalau range <= 1e-8 (flat line), biarkan nilai asli (sesuai kode Python:
    // "if mx - mn > 1e-8: ch = ..." -- else tidak diubah)
}

// ================================================================
// 3. FUNGSI UTAMA: raw ADC [500][4] -> preprocessed [500][6]
// ================================================================
// raw_irL, raw_redL, raw_irR, raw_redR : masing-masing array float[500]
// output : array [500][6] (harus sudah dialokasikan pemanggil)
void preprocessSignal(const float* raw_irL, const float* raw_redL,
                       const float* raw_irR, const float* raw_redR,
                       float output[N_SAMPLES][N_CH]) {

    static float ratio_L[N_SAMPLES], ratio_R[N_SAMPLES];
    static float ch_buffer[N_CH][N_SAMPLES]; // buffer sementara sebelum di-transpose ke output

    // ---- 1. Hitung channel rasio dari RAW (sebelum filter) ----
    for (int i = 0; i < N_SAMPLES; i++) {
        ratio_L[i] = raw_redL[i] / (raw_irL[i] + 1e-8f);
        ratio_R[i] = raw_redR[i] / (raw_irR[i] + 1e-8f);
    }

    // ---- 2. Susun 6 kanal mentah (sebelum filter) ----
    memcpy(ch_buffer[CH_IR_L],   raw_irL,  sizeof(float) * N_SAMPLES);
    memcpy(ch_buffer[CH_RED_L],  raw_redL, sizeof(float) * N_SAMPLES);
    memcpy(ch_buffer[CH_IR_R],   raw_irR,  sizeof(float) * N_SAMPLES);
    memcpy(ch_buffer[CH_RED_R],  raw_redR, sizeof(float) * N_SAMPLES);
    memcpy(ch_buffer[CH_RATIO_L], ratio_L, sizeof(float) * N_SAMPLES);
    memcpy(ch_buffer[CH_RATIO_R], ratio_R, sizeof(float) * N_SAMPLES);

    // ---- 3. Bandpass filter TIAP kanal (termasuk rasio) ----
    static float filtered[N_CH][N_SAMPLES];
    for (int c = 0; c < N_CH; c++) {
        bandpass_filtfilt(ch_buffer[c], filtered[c], N_SAMPLES);
    }

    // ---- 4. Min-max normalize TIAP kanal ----
    for (int c = 0; c < N_CH; c++) {
        minmax_normalize(filtered[c], N_SAMPLES);
    }

    // ---- 5. Transpose ke output[500][6] (format yang dipakai TFLite: time-major) ----
    for (int i = 0; i < N_SAMPLES; i++) {
        for (int c = 0; c < N_CH; c++) {
            output[i][c] = filtered[c][i];
        }
    }
}

// ================================================================
// 4. DEBUG: print hasil preprocessing ke Serial (buat validasi vs Python)
// ================================================================
void printPreprocessedForValidation(float output[N_SAMPLES][N_CH]) {
    Serial.println("##PREPROCESSED_START##");
    Serial.println("idx\tIR_L\tRed_L\tIR_R\tRed_R\tratio_L\tratio_R");
    for (int i = 0; i < N_SAMPLES; i++) {
        Serial.print(i); Serial.print('\t');
        for (int c = 0; c < N_CH; c++) {
            Serial.print(output[i][c], 6);
            if (c < N_CH - 1) Serial.print('\t');
        }
        Serial.println();
    }
    Serial.println("##PREPROCESSED_END##");
}

#endif // CNN_PREPROCESSING_H
