# Battuta — Konsep Data Mining (Data Mining Concepts)

Coursework from the **Konsep Data Mining** class, Information Systems program,
Universitas Battuta.

## What's inside

- `kmeans.py` — K-Means clustering implemented from scratch in pure Python
  (no scikit-learn), with a small worked example.

## K-Means example

Six customers are grouped into **k = 2** clusters based on two features.
Initial centroids are taken from data points **D1 (1, 1)** and **D4 (5, 7)**.

The algorithm repeats two steps until the centroids stop moving:

1. **Assignment** — each point joins the cluster whose centroid is nearest
   (Euclidean distance).
2. **Update** — each centroid moves to the mean of its members.

Result — converged at iteration 2:

```
Cluster 1 = {D1, D2, D3}
Cluster 2 = {D4, D5, D6}
```

An interesting detail: at iteration 1, point **D3 is exactly equidistant**
(√13) from both centroids. The tie is resolved to the lowest cluster number,
which is why D3 ends up in Cluster 1.

Run it:

```bash
python3 kmeans.py
```

---

## Penjelasan (Bahasa Indonesia)

Repo ini berisi tugas mata kuliah **Konsep Data Mining** Universitas Battuta.
File `kmeans.py` adalah implementasi algoritma **K-Means** yang ditulis
manual dengan Python murni, tanpa library machine learning.

Klastering adalah teknik mengelompokkan data yang mirip ke dalam kelompok
(klaster) yang sama tanpa label yang ditentukan sebelumnya. Pada contoh ini,
6 pelanggan dikelompokkan menjadi 2 klaster. Sentroid awal diambil dari titik
D1 (1, 1) dan D4 (5, 7). Setiap iterasi, tiap titik bergabung ke sentroid
terdekat, lalu sentroid digeser ke rata-rata anggotanya. Proses berhenti
(konvergen) pada iterasi ke-2 dengan hasil Klaster 1 = {D1, D2, D3} dan
Klaster 2 = {D4, D5, D6}.
