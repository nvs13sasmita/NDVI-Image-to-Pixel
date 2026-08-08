# =============================================================
#  PROGRAM EKSTRAKSI NILAI NDVI PER PIKSEL
#  dari gambar output CycleGAN
# =============================================================

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import csv
import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ─── Konstanta ─────────────────────────────────────────────
BATAS_SEHAT  = 0.4
BATAS_SEDANG = 0.2

WARNA_SEHAT   = "#1a9850"
WARNA_SEDANG  = "#a6d96a"
WARNA_JARANG  = "#fee08b"
WARNA_STRES   = "#d73027"

CMAP_NDVI = mcolors.LinearSegmentedColormap.from_list(
    "ndvi",
    [(0.0,"#8b0000"),(0.25,"#d73027"),(0.50,"#fee08b"),
     (0.60,"#a6d96a"),(0.70,"#1a9850"),(1.0,"#004529")],
    N=256
)


# ─── Fungsi ekstraksi ──────────────────────────────────────
def ekstrak_ndvi(image_path):
    """
    Inverse transformasi CycleGAN (Tanh):
        pixel = (tensor + 1) / 2 * 255
        ndvi  = pixel / 127.5 - 1.0   → rentang [-1, 1]
    """
    img  = Image.open(image_path).convert("RGB")
    arr  = np.array(img, dtype=np.float32)
    ndvi = np.clip((arr / 127.5 - 1.0).mean(axis=2), -1.0, 1.0)
    return img, ndvi


def hitung_statistik(ndvi):
    total = ndvi.size
    H, W  = ndvi.shape
    return {
        "lebar"  : W,
        "tinggi" : H,
        "total"  : total,
        "mean"   : float(ndvi.mean()),
        "median" : float(np.median(ndvi)),
        "min"    : float(ndvi.min()),
        "max"    : float(ndvi.max()),
        "std"    : float(ndvi.std()),
        "p_sehat"  : float((ndvi > BATAS_SEHAT).mean()  * 100),
        "p_sedang" : float(((ndvi > BATAS_SEDANG) & (ndvi <= BATAS_SEHAT)).mean() * 100),
        "p_jarang" : float(((ndvi >= 0) & (ndvi <= BATAS_SEDANG)).mean() * 100),
        "p_stres"  : float((ndvi < 0).mean() * 100),
    }


# ─── Aplikasi GUI ──────────────────────────────────────────
class AplikasiNDVI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Ekstraksi Nilai NDVI Per Piksel")
        self.geometry("1200x780")
        self.configure(bg="#f0f4f0")
        self.resizable(True, True)

        self.image_path = None
        self.ndvi_array = None
        self.img_pil    = None
        self.stats      = None

        self._build_ui()

    # ── UI ───────────────────────────────────────────────
    def _build_ui(self):
        # ── Judul ──
        header = tk.Frame(self, bg="#1a5c2e", height=56)
        header.pack(fill="x")
        tk.Label(
            header,
            text="  Ekstraksi Nilai NDVI Per Piksel  |  CycleGAN Output",
            font=("Segoe UI", 14, "bold"),
            fg="white", bg="#1a5c2e"
        ).pack(side="left", pady=14, padx=16)

        # ── Toolbar ──
        toolbar = tk.Frame(self, bg="#e8f0e8", pady=8)
        toolbar.pack(fill="x", padx=10)

        btn_style = {"font": ("Segoe UI", 10), "relief": "flat",
                     "cursor": "hand2", "padx": 14, "pady": 6}

        self.btn_buka = tk.Button(
            toolbar, text="Buka Gambar",
            bg="#2e7d32", fg="white",
            command=self.buka_gambar, **btn_style
        )
        self.btn_buka.pack(side="left", padx=(0, 6))

        self.btn_proses = tk.Button(
            toolbar, text="Proses NDVI",
            bg="#388e3c", fg="white",
            command=self.mulai_proses, state="disabled", **btn_style
        )
        self.btn_proses.pack(side="left", padx=6)

        tk.Frame(toolbar, bg="#e8f0e8", width=16).pack(side="left")

        self.btn_csv = tk.Button(
            toolbar, text="Simpan CSV",
            bg="#1565c0", fg="white",
            command=self.simpan_csv, state="disabled", **btn_style
        )
        self.btn_csv.pack(side="left", padx=6)

        self.btn_png = tk.Button(
            toolbar, text="Simpan Gambar",
            bg="#6a1b9a", fg="white",
            command=self.simpan_png, state="disabled", **btn_style
        )
        self.btn_png.pack(side="left", padx=6)

        self.lbl_file = tk.Label(
            toolbar, text="Belum ada gambar dipilih",
            font=("Segoe UI", 9), fg="#555", bg="#e8f0e8"
        )
        self.lbl_file.pack(side="left", padx=16)

        # ── Konten utama ──
        konten = tk.Frame(self, bg="#f0f4f0")
        konten.pack(fill="both", expand=True, padx=10, pady=6)

        # Panel kiri — gambar + statistik
        kiri = tk.Frame(konten, bg="#f0f4f0", width=320)
        kiri.pack(side="left", fill="y", padx=(0, 8))
        kiri.pack_propagate(False)

        tk.Label(kiri, text="Gambar Input", font=("Segoe UI", 10, "bold"),
                 bg="#f0f4f0", fg="#333").pack(anchor="w")

        self.canvas_img = tk.Canvas(kiri, width=300, height=300,
                                    bg="#dde8dd", relief="solid", bd=1)
        self.canvas_img.pack()
        self.canvas_img.create_text(150, 150, text="Belum ada gambar",
                                    fill="#888", font=("Segoe UI", 10))

        # Kartu statistik
        tk.Label(kiri, text="Statistik NDVI", font=("Segoe UI", 10, "bold"),
                 bg="#f0f4f0", fg="#333").pack(anchor="w", pady=(12, 4))

        self.frm_stats = tk.Frame(kiri, bg="white", relief="solid", bd=1)
        self.frm_stats.pack(fill="x")

        self.stat_vars = {}
        baris_stat = [
            ("Mean",   "mean"),
            ("Median", "median"),
            ("Min",    "min"),
            ("Max",    "max"),
            ("Std Dev","std"),
        ]
        for i, (label, key) in enumerate(baris_stat):
            bg = "#f9fbf9" if i % 2 == 0 else "white"
            row = tk.Frame(self.frm_stats, bg=bg)
            row.pack(fill="x")
            tk.Label(row, text=label, width=10, anchor="w",
                     font=("Segoe UI", 9), bg=bg, fg="#555",
                     padx=8, pady=4).pack(side="left")
            var = tk.StringVar(value="-")
            self.stat_vars[key] = var
            tk.Label(row, textvariable=var, width=12, anchor="e",
                     font=("Segoe UI", 9, "bold"), bg=bg, fg="#1a5c2e",
                     padx=8).pack(side="right")

        # Bar kategori
        tk.Label(kiri, text="Distribusi Kategori", font=("Segoe UI", 10, "bold"),
                 bg="#f0f4f0", fg="#333").pack(anchor="w", pady=(12, 4))

        self.frm_kat = tk.Frame(kiri, bg="white", relief="solid", bd=1)
        self.frm_kat.pack(fill="x")

        self.kat_data = [
            ("Sangat Sehat (>0.4)", "p_sehat",  WARNA_SEHAT),
            ("Sedang (0.2–0.4)",    "p_sedang", WARNA_SEDANG),
            ("Veg. Jarang (0–0.2)", "p_jarang", WARNA_JARANG),
            ("Stres / Non-Veg (<0)","p_stres",  WARNA_STRES),
        ]
        self.bar_widgets = {}
        for label, key, warna in self.kat_data:
            f = tk.Frame(self.frm_kat, bg="white")
            f.pack(fill="x", padx=8, pady=3)
            tk.Label(f, text=label, font=("Segoe UI", 8),
                     bg="white", fg="#444", anchor="w").pack(fill="x")
            bar_bg = tk.Frame(f, bg="#e0e0e0", height=14)
            bar_bg.pack(fill="x")
            bar_bg.pack_propagate(False)
            bar_fill = tk.Frame(bar_bg, bg=warna, height=14, width=0)
            bar_fill.place(x=0, y=0, relheight=1.0, width=0)
            pct_var = tk.StringVar(value="0%")
            tk.Label(f, textvariable=pct_var, font=("Segoe UI", 8, "bold"),
                     bg="white", fg="#333").pack(anchor="e")
            self.bar_widgets[key] = (bar_bg, bar_fill, pct_var)

        # Panel kanan — visualisasi
        kanan = tk.Frame(konten, bg="#f0f4f0")
        kanan.pack(side="left", fill="both", expand=True)

        tk.Label(kanan, text="Visualisasi NDVI", font=("Segoe UI", 10, "bold"),
                 bg="#f0f4f0", fg="#333").pack(anchor="w")

        self.fig = plt.Figure(figsize=(8, 6), facecolor="#f0f4f0")
        self.fig_canvas = FigureCanvasTkAgg(self.fig, master=kanan)
        self.fig_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._gambar_placeholder()

        # ── Status bar ──
        self.status_var = tk.StringVar(value="Siap. Buka gambar untuk memulai.")
        status_bar = tk.Frame(self, bg="#c8dcc8")
        status_bar.pack(fill="x", side="bottom")
        tk.Label(status_bar, textvariable=self.status_var,
                 font=("Segoe UI", 9), bg="#c8dcc8",
                 fg="#1a3d1a", anchor="w", padx=10, pady=4).pack(fill="x")

        # Progress bar
        self.progress = ttk.Progressbar(self, mode="indeterminate", length=300)

    def _gambar_placeholder(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        ax.text(0.5, 0.5, "Proses gambar untuk melihat visualisasi NDVI",
                ha="center", va="center", fontsize=12, color="#888",
                transform=ax.transAxes)
        ax.set_facecolor("#e8f0e8")
        ax.axis("off")
        self.fig_canvas.draw()

    # ── Aksi tombol ──────────────────────────────────────
    def buka_gambar(self):
        path = filedialog.askopenfilename(
            title="Pilih Gambar Output NDVI",
            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.tiff"), ("Semua", "*.*")]
        )
        if not path:
            return
        self.image_path = path
        self.ndvi_array = None
        self.stats      = None

        nama = os.path.basename(path)
        self.lbl_file.config(text=nama)
        self.status_var.set(f"Gambar dipilih: {nama}")
        self.btn_proses.config(state="normal")
        self.btn_csv.config(state="disabled")
        self.btn_png.config(state="disabled")

        # Tampilkan preview
        img = Image.open(path).convert("RGB")
        img.thumbnail((300, 300))
        self._tk_img = ImageTk.PhotoImage(img)
        self.canvas_img.delete("all")
        self.canvas_img.create_image(150, 150, image=self._tk_img)

        # Reset statistik
        for var in self.stat_vars.values():
            var.set("-")
        for _, bar_fill, pct_var in self.bar_widgets.values():
            bar_fill.place(width=0)
            pct_var.set("0%")

        self._gambar_placeholder()

    def mulai_proses(self):
        self.btn_proses.config(state="disabled")
        self.btn_buka.config(state="disabled")
        self.status_var.set("Memproses... mohon tunggu.")
        self.progress.pack(pady=4)
        self.progress.start(10)
        threading.Thread(target=self._proses_worker, daemon=True).start()

    def _proses_worker(self):
        try:
            img, ndvi = ekstrak_ndvi(self.image_path)
            stats     = hitung_statistik(ndvi)
            self.img_pil    = img
            self.ndvi_array = ndvi
            self.stats      = stats
            self.after(0, self._selesai_proses)
        except Exception as e:
            self.after(0, lambda: self._error_proses(str(e)))

    def _selesai_proses(self):
        self.progress.stop()
        self.progress.pack_forget()
        self.btn_proses.config(state="normal")
        self.btn_buka.config(state="normal")
        self.btn_csv.config(state="normal")
        self.btn_png.config(state="normal")

        s = self.stats
        self.status_var.set(
            f"Selesai  |  {s['lebar']}x{s['tinggi']} piksel  |  "
            f"NDVI Mean={s['mean']:.4f}  Min={s['min']:.4f}  Max={s['max']:.4f}"
        )

        # Update statistik
        for key in ("mean","median","min","max","std"):
            self.stat_vars[key].set(f"{s[key]:.6f}")

        # Update bar kategori
        for _, key, _ in self.kat_data:
            pct = s[key]
            bar_bg, bar_fill, pct_var = self.bar_widgets[key]
            self.after(50, lambda bg=bar_bg, bf=bar_fill, p=pct: self._update_bar(bg, bf, p))
            pct_var.set(f"{pct:.1f}%")

        self._gambar_visualisasi()

    def _update_bar(self, bar_bg, bar_fill, pct):
        bar_bg.update_idletasks()
        total_w = bar_bg.winfo_width()
        fill_w  = max(1, int(total_w * pct / 100))
        bar_fill.place(x=0, y=0, relheight=1.0, width=fill_w)

    def _error_proses(self, msg):
        self.progress.stop()
        self.progress.pack_forget()
        self.btn_proses.config(state="normal")
        self.btn_buka.config(state="normal")
        self.status_var.set(f"Error: {msg}")
        messagebox.showerror("Error", f"Gagal memproses gambar:\n{msg}")

    # ── Visualisasi ──────────────────────────────────────
    def _gambar_visualisasi(self):
        ndvi = self.ndvi_array
        s    = self.stats
        self.fig.clear()
        self.fig.patch.set_facecolor("#f0f4f0")

        gs = self.fig.add_gridspec(2, 3, hspace=0.38, wspace=0.35,
                                   left=0.05, right=0.97,
                                   top=0.93, bottom=0.08)

        # 1. Gambar asli
        ax1 = self.fig.add_subplot(gs[0, 0])
        ax1.imshow(np.array(self.img_pil))
        ax1.set_title("Output CycleGAN", fontsize=9, fontweight="bold")
        ax1.axis("off")

        # 2. Heatmap NDVI
        ax2 = self.fig.add_subplot(gs[0, 1])
        im  = ax2.imshow(ndvi, cmap=CMAP_NDVI, vmin=-1, vmax=1, interpolation="nearest")
        ax2.set_title("Heatmap NDVI", fontsize=9, fontweight="bold")
        ax2.axis("off")
        cb = self.fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        cb.set_label("NDVI", fontsize=8)
        cb.set_ticks([-1, -0.5, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cb.ax.tick_params(labelsize=7)

        # 3. Peta kategori
        kategori = np.zeros(ndvi.shape, dtype=int)
        kategori[(ndvi >= 0)           & (ndvi <= BATAS_SEDANG)] = 1
        kategori[(ndvi > BATAS_SEDANG) & (ndvi <= BATAS_SEHAT)]  = 2
        kategori[ndvi > BATAS_SEHAT]                              = 3

        cmap_kat  = mcolors.ListedColormap([WARNA_STRES, WARNA_JARANG, WARNA_SEDANG, WARNA_SEHAT])
        norm_kat  = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_kat.N)

        ax3 = self.fig.add_subplot(gs[0, 2])
        ax3.imshow(kategori, cmap=cmap_kat, norm=norm_kat, interpolation="nearest")
        ax3.set_title("Peta Kategori", fontsize=9, fontweight="bold")
        ax3.axis("off")
        patches = [
            mpatches.Patch(color=WARNA_STRES,  label=f"Stres/Non-Veg (<0)"),
            mpatches.Patch(color=WARNA_JARANG, label=f"Veg. Jarang (0-{BATAS_SEDANG})"),
            mpatches.Patch(color=WARNA_SEDANG, label=f"Sedang ({BATAS_SEDANG}-{BATAS_SEHAT})"),
            mpatches.Patch(color=WARNA_SEHAT,  label=f"Sehat (>{BATAS_SEHAT})"),
        ]
        ax3.legend(handles=patches, loc="lower left", fontsize=6,
                   framealpha=0.85, borderpad=0.4)

        # 4. Histogram
        ax4 = self.fig.add_subplot(gs[1, :2])
        n, bins, patches_h = ax4.hist(ndvi.ravel(), bins=80, edgecolor="none")
        for patch, left in zip(patches_h, bins[:-1]):
            if left < 0:               patch.set_facecolor(WARNA_STRES)
            elif left < BATAS_SEDANG:  patch.set_facecolor(WARNA_JARANG)
            elif left < BATAS_SEHAT:   patch.set_facecolor(WARNA_SEDANG)
            else:                      patch.set_facecolor(WARNA_SEHAT)

        ax4.axvline(s["mean"],   color="black", lw=1.5, label=f"Mean={s['mean']:.3f}")
        ax4.axvline(s["median"], color="navy",  lw=1.2, linestyle="--",
                    label=f"Median={s['median']:.3f}")
        for v in [0, BATAS_SEDANG, BATAS_SEHAT]:
            ax4.axvline(v, color="gray", lw=0.8, linestyle=":")
        ax4.set_title("Distribusi Nilai NDVI Per Piksel", fontsize=9, fontweight="bold")
        ax4.set_xlabel("Nilai NDVI", fontsize=8)
        ax4.set_ylabel("Jumlah Piksel", fontsize=8)
        ax4.tick_params(labelsize=7)
        ax4.legend(fontsize=7)

        # 5. Pie distribusi
        ax5 = self.fig.add_subplot(gs[1, 2])
        sizes  = [s["p_sehat"], s["p_sedang"], s["p_jarang"], s["p_stres"]]
        labels = [
            f"Sehat\n{s['p_sehat']:.1f}%",
            f"Sedang\n{s['p_sedang']:.1f}%",
            f"Jarang\n{s['p_jarang']:.1f}%",
            f"Stres\n{s['p_stres']:.1f}%",
        ]
        colors = [WARNA_SEHAT, WARNA_SEDANG, WARNA_JARANG, WARNA_STRES]
        wedges, texts = ax5.pie(
            sizes, labels=labels, colors=colors,
            startangle=90, labeldistance=1.15,
            textprops={"fontsize": 7},
            wedgeprops={"linewidth": 0.5, "edgecolor": "white"}
        )
        ax5.set_title("Komposisi Vegetasi", fontsize=9, fontweight="bold")

        self.fig_canvas.draw()

    # ── Ekspor ───────────────────────────────────────────
    def simpan_csv(self):
        if self.ndvi_array is None:
            return
        default = "ndvi_" + os.path.splitext(os.path.basename(self.image_path))[0] + ".csv"
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=default,
            filetypes=[("CSV", "*.csv")]
        )
        if not path:
            return

        self.status_var.set("Menyimpan CSV...")
        self.btn_csv.config(state="disabled")

        def worker():
            ndvi = self.ndvi_array
            H, W = ndvi.shape
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["row", "col", "ndvi"])
                for r in range(H):
                    writer.writerows((r, c, round(float(ndvi[r, c]), 6)) for c in range(W))
            ukuran = os.path.getsize(path) / (1024 * 1024)
            self.after(0, lambda: self._csv_selesai(path, H * W, ukuran))

        threading.Thread(target=worker, daemon=True).start()

    def _csv_selesai(self, path, total, ukuran_mb):
        self.btn_csv.config(state="normal")
        self.status_var.set(f"CSV disimpan: {path}  ({total:,} baris, {ukuran_mb:.2f} MB)")
        messagebox.showinfo("Berhasil", f"CSV berhasil disimpan!\n\n{path}\n{total:,} baris  |  {ukuran_mb:.2f} MB")

    def simpan_png(self):
        if self.ndvi_array is None:
            return
        default = "ndvi_" + os.path.splitext(os.path.basename(self.image_path))[0] + ".png"
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=default,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")]
        )
        if not path:
            return
        self.fig.savefig(path, dpi=150, bbox_inches="tight")
        self.status_var.set(f"Gambar disimpan: {path}")
        messagebox.showinfo("Berhasil", f"Gambar berhasil disimpan!\n\n{path}")


# ─── Jalankan ──────────────────────────────────────────────
if __name__ == "__main__":
    app = AplikasiNDVI()
    app.mainloop()
