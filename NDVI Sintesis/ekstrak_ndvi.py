"""
Ekstraksi Nilai NDVI Per Piksel dari Gambar Output CycleGAN
============================================================
Cara pakai:
    python ekstrak_ndvi.py                          # proses output.jpg (default)
    python ekstrak_ndvi.py gambar.jpg               # proses file tertentu
    python ekstrak_ndvi.py gambar.jpg --no-plot     # tanpa tampilkan plot

Output:
    ndvi_<namafile>.csv     -- nilai NDVI per piksel (row, col, ndvi)
    ndvi_<namafile>.png     -- visualisasi heatmap NDVI
    (statistik dicetak ke terminal)
"""

import sys
import os
import numpy as np
from PIL import Image

# ── argumen ─────────────────────────────────────────────────────────────────
image_path = sys.argv[1] if len(sys.argv) > 1 else \
    r"E:\TESIS S2\NDVI Sintesis\sawahpakwarii\sawahpakwarii\backend\temp\output.jpg"
show_plot = "--no-plot" not in sys.argv

if not os.path.exists(image_path):
    print(f"[ERROR] File tidak ditemukan: {image_path}")
    sys.exit(1)

basename = os.path.splitext(os.path.basename(image_path))[0]
out_dir   = os.path.dirname(os.path.abspath(image_path))
csv_path  = os.path.join(out_dir, f"ndvi_{basename}.csv")
png_path  = os.path.join(out_dir, f"ndvi_{basename}.png")

# ── baca gambar ──────────────────────────────────────────────────────────────
print(f"Membaca: {image_path}")
img   = Image.open(image_path).convert("RGB")
arr   = np.array(img, dtype=np.float32)   # shape [H, W, 3], range [0..255]
H, W  = arr.shape[:2]
R, G, B = arr[:,:,0], arr[:,:,1], arr[:,:,2]

# ── metode ekstraksi NDVI ───────────────────────────────────────────────────
# Model CycleGAN: output Tanh [-1,1] → disimpan sebagai (v*0.5+0.5)*255
# Inverse: nilai_tanh = pixel/127.5 - 1
# NDVI diambil dari rata-rata ketiga channel Tanh (mencerminkan intensitas)
ndvi_tanh = (arr / 127.5 - 1.0).mean(axis=2)          # range [-1, 1]

# Estimasi tambahan dari rasio warna false-color (G-R)/(G+R)
# Cocok untuk gambar NDVI false-color standar (hijau=sehat, merah=stres)
eps = 1e-6
ndvi_color = (G - R) / (G + R + eps)                   # range [-1, 1]

# Gabungkan: bobot lebih ke metode Tanh karena sesuai arsitektur model
ndvi = 0.7 * ndvi_tanh + 0.3 * ndvi_color
ndvi = np.clip(ndvi, -1.0, 1.0)

# ── statistik ───────────────────────────────────────────────────────────────
total = H * W
healthy  = (ndvi > 0.2).sum()
moderate = ((ndvi >= 0) & (ndvi <= 0.2)).sum()
stressed = (ndvi < 0).sum()

print("\n" + "="*52)
print(f"  Gambar     : {os.path.basename(image_path)}")
print(f"  Resolusi   : {W} x {H} = {total:,} piksel")
print("-"*52)
print(f"  NDVI Mean  : {ndvi.mean():.6f}")
print(f"  NDVI Min   : {ndvi.min():.6f}")
print(f"  NDVI Max   : {ndvi.max():.6f}")
print(f"  Std Dev    : {ndvi.std():.6f}")
print("-"*52)
print(f"  Sehat    (NDVI > 0.2)    : {healthy:>7,} px  ({healthy/total*100:.1f}%)")
print(f"  Sedang   (0 <= NDVI <= 0.2): {moderate:>7,} px  ({moderate/total*100:.1f}%)")
print(f"  Stres    (NDVI < 0)      : {stressed:>7,} px  ({stressed/total*100:.1f}%)")
print("="*52)

# ── simpan CSV ───────────────────────────────────────────────────────────────
print(f"\nMenyimpan CSV ({total:,} baris) ...")
with open(csv_path, "w", newline="") as f:
    f.write("row,col,ndvi\n")
    for r in range(H):
        line = "\n".join(f"{r},{c},{ndvi[r,c]:.6f}" for c in range(W))
        f.write(line + "\n")
print(f"  Tersimpan : {csv_path}")

# ── simpan & tampilkan heatmap ───────────────────────────────────────────────
try:
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    # Colormap: merah → kuning → hijau (sesuai standar NDVI)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "ndvi", ["#d73027", "#fee08b", "#1a9850"], N=256
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Analisis NDVI — {os.path.basename(image_path)}", fontsize=13, fontweight="bold")

    # Panel 1: gambar asli
    axes[0].imshow(img)
    axes[0].set_title("Gambar Output (CycleGAN)")
    axes[0].axis("off")

    # Panel 2: heatmap NDVI
    im = axes[1].imshow(ndvi, cmap=cmap, vmin=-1, vmax=1)
    axes[1].set_title("Heatmap Nilai NDVI")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="NDVI")

    # Panel 3: histogram
    axes[2].hist(ndvi.ravel(), bins=50, color="#2d7a2d", edgecolor="white", linewidth=0.3)
    axes[2].axvline(x=0,   color="orange", linestyle="--", linewidth=1.2, label="NDVI = 0")
    axes[2].axvline(x=0.2, color="green",  linestyle="--", linewidth=1.2, label="NDVI = 0.2")
    axes[2].axvline(x=ndvi.mean(), color="red", linestyle="-", linewidth=1.5,
                    label=f"Mean = {ndvi.mean():.3f}")
    axes[2].set_title("Distribusi Nilai NDVI")
    axes[2].set_xlabel("Nilai NDVI")
    axes[2].set_ylabel("Jumlah Piksel")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"  Heatmap   : {png_path}")

    if show_plot:
        print("\nMenunjukkan visualisasi (tutup jendela untuk selesai)...")
        plt.show()

except ImportError:
    print("\n[INFO] matplotlib tidak tersedia, heatmap dilewati.")
    print("       Install dengan: pip install matplotlib")

print("\nSelesai.")
