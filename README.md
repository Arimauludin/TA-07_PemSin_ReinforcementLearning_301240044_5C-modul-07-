# TA-07 Pembelajaran Mesin: Implementasi Q-Learning untuk Optimasi Rute Kurir Paket Diskrit

Aplikasi simulasi dan visualisasi **Reinforcement Learning (Q-Learning)** berbasis web interaktif menggunakan **Python (Flask)** dan **Bootstrap 5**. Proyek ini dirancang untuk memenuhi **Tugas Akhir 07 (TA-07)** mata kuliah Praktikum Pembelajaran Mesin[cite: 1, 2, 13].

- **Nama:** Ari Mauludin
- **NIM:** 301240044
- **Kelas:** 5C — Teknik Informatika, Universitas Bale Bandung

---

## Deskripsi Skenario (TP-07 & TA-07)

Agen kurir listrik (*Autonomous Delivery Scooter*) dilatih untuk mengambil paket dari titik penjemputan (**Pick-up `(0,4)`**) dan mengantarkannya ke titik tujuan (**Drop-off `(4,4)`**) pada peta kota berbentuk *grid* **5×5** sambil menghindari 4 titik kemacetan (**Obstacles**) serta menjaga efisiensi baterai[cite: 14, 15].

- **State Space ($S$):** 25 Posisi Grid × 2 Status Paket × 2 Level Baterai = **100 States**
- **Action Space ($A$):** 5 Aksi Diskrit (`Atas`, `Bawah`, `Kiri`, `Kanan`, `Ambil/Turunkan Paket`)
- **Reward Function ($R$):**
  - `+20`: Berhasil mengantarkan paket ke titik *Drop-off* (`Goal`)
  - `+5`: Berhasil mengambil paket di titik *Pick-up*
  - `-1`: Setiap langkah pergerakan (*step cost*)
  - `-5`: Menabrak batas dinding grid atau salah lokasi *pick-up/drop-off*
  - `-10`: Masuk ke titik kemacetan (`X`) atau kehabisan baterai sebelum tujuan tercapai
- **Strategi Pelatihan:** Tabular *Q-Learning* (Persamaan Bellman) dengan kebijakan eksplorasi-eksploitasi **$\epsilon$-greedy** ($\alpha = 0.8$, $\gamma = 0.9$, *decay rate* $= 0.002$)[cite: 5, 6, 14].

---

## Struktur Repositori

```text
TA-07_RL-Kurir-Paket_301240044_5C/
├── app.py                                           # Backend Flask, Environment, Q-Learning & Grafik
├── requirements.txt                                 # Daftar dependensi library Python
├── TA-07_Q-Learning_AriMauludin_301240044.ipynb     # Notebook eksperimen & generator gambar laporan
├── README.md                                        # Dokumentasi proyek
├── .gitignore                                       # Filter file cache/environment
└── templates/
    └── index.html                                   # Antarmuka web interaktif (Bootstrap 5 + JS)