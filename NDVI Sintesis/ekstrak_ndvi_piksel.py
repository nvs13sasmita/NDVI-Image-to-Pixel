"""
=============================================================
  EKSTRAKSI NILAI NDVI PER PIKSEL
  dari gambar output CycleGAN (false-color NDVI)
=============================================================
  Cara pakai:
    python ekstrak_ndvi_piksel.py                    -> proses output.jpg
    python ekstrak_ndvi_piksel.py gambar.jpg         -> proses 1 file
    python ekstrak_ndvi_piksel.py folder/            -> proses semua .jpg/.png di folder
=============================================================
"""

import sys
import os
import numpy as np
from PIL import Image
import csv

# ─────────────────────────────────────────────
#  KONFIGURASI
# ─────────────────────────────────────────────
DEFAULT_IMAGE = r"E:\TESIS S2\NDVI Sintesis\sawahpakwarii\sawahpakwarii\backend\temp\output.jpg"

# Batas kategori NDVI
BATAS_SEHAT   =  0.4   # NDVI > 0.4  → vegetasi lebat / sangat sehat
BATAS_SEDANG  =  0.2   # 0.2–0.4    → vegetasi sedang
BATAS_JARANG  =  0.0   # 0.0–0.2    → vegetasi jarang
                        # NDVI < 0   → tanah/air/bangunan


# ─────────────────────────────────────────────
#  FUNGSI UTAMA EKSTRAKSI
# ─────────────────────────────────────────────
def ekstrak_ndvi(image_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Baca gambar output CycleGAN dan kembalikan array NDVI per piksel.

    Model CycleGAN memakai aktivasi Tanh → output tensor ∈ [-1, 1].
    Saat disimpan sebagai gambar: pixel = (tensor + 1) / 2 * 255
    Invers:  tensor = pixel / 127.5 - 1.0

    NDVI per piksel = rata-rata inverse-Tanh dari ketiga channel (R, G, B).
    Hasilnya tetap ∈ [-1, 1], sama persis dengan rentang NDVI standar.

    Return:
        img_array : np.ndarray [H, W, 3] uint8  – gambar asli
        ndvi      : np.ndarray [H, W]    float32 – nilai NDVI ∈ [-1, 1]
    """
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img, dtype=np.float32)          # [H, W, 3], range 0–255

    # Inverse transformasi model
    ndvi = (arr / 127.5 - 1.0).mean(axis=2)        # [H, W], range [-1, 1]
    ndvi = np.clip(ndvi, -1.0, 1.0)

    return arr.astype(np.uint8), ndvi


def hitung_statistik(ndvi: np.ndarray) -> dict:
    H, W   = ndvi.shape
    total  = H * W
    return {
        "lebar"       : W,
        "tinggi"      : H,
        "total_piksel": total,
        "mean"        : float(ndvi.mean()),
        "median"      : float(np.median(ndvi)),
        "min"         : float(ndvi.min()),
        "max"         : float(ndvi.max()),
        "std"         : float(ndvi.std()),
        "pct_sangat_sehat" : float((ndvi > BATAS_SEHAT).mean()  * 100),
        "pct_sedang"       : float(((ndvi > BATAS_SEDANG) & (ndvi <= BATAS_SEHAT)).mean() * 100),
        "pct_jarang"       : float(((ndvi >= BATAS_JARANG) & (ndvi <= BATAS_SEDANG)).mean() * 100),
        "pct_stres"        : float((ndvi < BATAS_JARANG).mean() * 100),
    }


def cetak_statistik(stats: dict, nama_file: str):
    sep = "=" * 54
    print()
    print(sep)
    print(f"  File     : {nama_file}")
    print(f"  Resolusi : {stats['lebar']} x {stats['tinggi']} = {stats['total_piksel']:,} piksel")
    print(sep)
    print(f"  NDVI Mean   : {stats['mean']:>10.6f}")
    print(f"  NDVI Median : {stats['median']:>10.6f}")
    print(f"  NDVI Min    : {stats['min']:>10.6f}")
    print(f"  NDVI Max    : {stats['max']:>10.6f}")
    print(f"  Std Dev     : {stats['std']:>10.6f}")
    print(sep)
    print(f"  Sangat Sehat  (NDVI > {BATAS_SEHAT})       : {stats['pct_sangat_sehat']:>6.2f}%")
    print(f"  Sedang        ({BATAS_SEDANG} - {BATAS_SEHAT})           : {stats['pct_sedang']:>6.2f}%")
    print(f"  Veg. Jarang   (0 - {BATAS_SEDANG})           : {stats['pct_jarang']:>6.2f}%")
    print(f"  Stres/Non-Veg (NDVI < 0)          : {stats['pct_stres']:>6.2f}%")
    print(sep)


def simpan_csv(ndvi: np.ndarray, csv_path: str):
    H, W = ndvi.shape
    total = H * W
    print(f"\n  Menyimpan CSV ({total:,} baris) -> {csv_path}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "ndvi"])
        for r in range(H):
            writer.writerows((r, c, round(float(ndvi[r, c]), 6)) for c in range(W))

    ukuran_mb = os.path.getsize(csv_path) / (1024 * 1024)
    print(f"  Selesai   : {ukuran_mb:.2f} MB")


def simpan_visualisasi(img_arr: np.ndarray, ndvi: np.ndarray, png_path: str, nama_file: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import matplotlib.patches as mpatches

        # Colormap NDVI standar: merah→kuning→hijau tua
        cmap_ndvi = mcolors.LinearSegmentedColormap.from_list(
            "ndvi",
            [
                (0.00, "#8b0000"),  # NDVI -1.0 : merah gelap
                (0.25, "#d73027"),  # NDVI -0.5 : merah
                (0.50, "#fee08b"),  # NDVI  0.0 : kuning
                (0.60, "#a6d96a"),  # NDVI  0.2 : hijau muda
                (0.70, "#1a9850"),  # NDVI  0.4 : hijau
                (1.00, "#004529"),  # NDVI  1.0 : hijau gelap
            ],
            N=256
        )

        # Peta kategori (4 kelas)
        kategori = np.zeros(ndvi.shape, dtype=int)
        kategori[ndvi < 0]                                   = 0  # stres
        kategori[(ndvi >= 0) & (ndvi < BATAS_SEDANG)]        = 1  # jarang
        kategori[(ndvi >= BATAS_SEDANG) & (ndvi < BATAS_SEHAT)] = 2  # sedang
        kategori[ndvi >= BATAS_SEHAT]                        = 3  # sehat

        warna_kat = mcolors.ListedColormap(["#d73027", "#fee08b", "#a6d96a", "#1a9850"])
        batas_kat = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], warna_kat.N)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f"Ekstraksi NDVI Per Piksel — {nama_file}", fontsize=13, fontweight="bold")

        # 1. Gambar asli
        axes[0].imshow(img_arr)
        axes[0].set_title("Output CycleGAN (RGB)")
        axes[0].axis("off")

        # 2. Heatmap NDVI kontinu
        im2 = axes[1].imshow(ndvi, cmap=cmap_ndvi, vmin=-1, vmax=1, interpolation="nearest")
        axes[1].set_title("Nilai NDVI Per Piksel")
        axes[1].axis("off")
        cb2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        cb2.set_label("NDVI")
        cb2.set_ticks([-1, -0.5, 0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # 3. Peta kategori
        im3 = axes[2].imshow(kategori, cmap=warna_kat, norm=batas_kat, interpolation="nearest")
        axes[2].set_title("Kategori Vegetasi")
        axes[2].axis("off")
        legend_patches = [
            mpatches.Patch(color="#d73027", label=f"Stres / Non-Vegetasi (< 0)"),
            mpatches.Patch(color="#fee08b", label=f"Vegetasi Jarang (0–{BATAS_SEDANG})"),
            mpatches.Patch(color="#a6d96a", label=f"Vegetasi Sedang ({BATAS_SEDANG}–{BATAS_SEHAT})"),
            mpatches.Patch(color="#1a9850", label=f"Vegetasi Sehat (> {BATAS_SEHAT})"),
        ]
        axes[2].legend(handles=legend_patches, loc="lower left", fontsize=7,
                       framealpha=0.85, borderpad=0.5)

        # 4. Histogram distribusi NDVI
        stats = hitung_statistik(ndvi)
        n, bins, patches = axes[3].hist(ndvi.ravel(), bins=80, edgecolor="none", linewidth=0)

        # Warnai bar histogram sesuai nilai NDVI
        for patch, left_edge in zip(patches, bins[:-1]):
            v = left_edge
            if v < 0:
                patch.set_facecolor("#d73027")
            elif v < BATAS_SEDANG:
                patch.set_facecolor("#fee08b")
            elif v < BATAS_SEHAT:
                patch.set_facecolor("#a6d96a")
            else:
                patch.set_facecolor("#1a9850")

        axes[3].axvline(stats["mean"],   color="black", linestyle="-",  lw=1.5,
                        label=f"Mean = {stats['mean']:.3f}")
        axes[3].axvline(stats["median"], color="blue",  linestyle="--", lw=1.2,
                        label=f"Median = {stats['median']:.3f}")
        axes[3].axvline(0,              color="gray",   linestyle=":",  lw=1)
        axes[3].axvline(BATAS_SEDANG,   color="gray",   linestyle=":",  lw=1)
        axes[3].axvline(BATAS_SEHAT,    color="gray",   linestyle=":",  lw=1)
        axes[3].set_title("Distribusi Nilai NDVI")
        axes[3].set_xlabel("Nilai NDVI")
        axes[3].set_ylabel("Jumlah Piksel")
        axes[3].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Visualisasi : {png_path}")

    except ImportError:
        print("  [INFO] matplotlib tidak tersedia — install: pip install matplotlib")


# ─────────────────────────────────────────────
#  PROSES SATU FILE
# ─────────────────────────────────────────────
def proses_file(image_path: str):
    if not os.path.isfile(image_path):
        print(f"[ERROR] File tidak ditemukan: {image_path}")
        return

    nama   = os.path.basename(image_path)
    stem   = os.path.splitext(nama)[0]
    folder = os.path.dirname(os.path.abspath(image_path))

    print(f"\nMemproses: {image_path}")

    img_arr, ndvi = ekstrak_ndvi(image_path)
    stats = hitung_statistik(ndvi)

    cetak_statistik(stats, nama)
    simpan_csv(ndvi, os.path.join(folder, f"ndvi_{stem}.csv"))
    simpan_visualisasi(img_arr, ndvi, os.path.join(folder, f"ndvi_{stem}.png"), nama)


# ─────────────────────────────────────────────
#  PROSES FOLDER (BATCH)
# ─────────────────────────────────────────────
def proses_folder(folder_path: str):
    ekstensi = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    files = [
        os.path.join(folder_path, f)
        for f in sorted(os.listdir(folder_path))
        if os.path.splitext(f)[1].lower() in ekstensi
    ]

    if not files:
        print(f"[INFO] Tidak ada gambar di folder: {folder_path}")
        return

    print(f"\nDitemukan {len(files)} gambar di {folder_path}")
    for path in files:
        proses_file(path)

    print(f"\nSelesai memproses {len(files)} gambar.")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE

    if os.path.isdir(target):
        proses_folder(target)
    else:
        proses_file(target)
