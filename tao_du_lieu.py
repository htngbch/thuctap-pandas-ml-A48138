"""Tao bo du lieu MAU (gia lap) phuc vu thuc hanh xu ly du lieu.
Day KHONG phai du lieu that cua cong ty. Du lieu duoc sinh ngau nhien (seed co dinh)
va co chu y chen loi: gia tri thieu, dong trung, ngoai lai, ten khu vuc viet khong thong nhat.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
n = 500

tuoi = rng.integers(18, 65, n)
thu_nhap = np.round(rng.normal(15, 5, n).clip(4, 40), 1)          # trieu dong/thang
so_lan_mua = rng.poisson(2, n)
thoi_gian = np.round(rng.gamma(3, 4, n), 1)                       # phut xem san pham
gia_tri_gio = np.round(rng.normal(900, 300, n).clip(100, 3000), 0) # nghin dong
khu_vuc = rng.choice(["Ha Noi", "Ho Chi Minh", "Da Nang", "Hai Phong"], n, p=[.35, .35, .15, .15])

# xac suat mua phu thuoc vao cac bien (quy luat gia lap)
z = -3.2 + 0.08 * thoi_gian + 0.35 * so_lan_mua + 0.04 * thu_nhap + 0.0006 * gia_tri_gio
p = 1 / (1 + np.exp(-z))
mua = (rng.random(n) < p).astype(int)

df = pd.DataFrame({
    "ma_don": [f"DH{i:04d}" for i in range(1, n + 1)],
    "tuoi": tuoi,
    "thu_nhap_trieu": thu_nhap,
    "so_lan_mua_truoc": so_lan_mua,
    "thoi_gian_xem_phut": thoi_gian,
    "gia_tri_gio_hang_nghin": gia_tri_gio,
    "khu_vuc": khu_vuc,
    "da_mua": mua,
})

# --- chen loi co chu y ---
for col, k in [("thu_nhap_trieu", 25), ("thoi_gian_xem_phut", 20), ("khu_vuc", 15)]:
    idx = rng.choice(n, k, replace=False)
    df.loc[idx, col] = np.nan
df.loc[rng.choice(n, 6, replace=False), "thu_nhap_trieu"] = 250.0   # ngoai lai (nhap sai)
df.loc[rng.choice(n, 4, replace=False), "tuoi"] = 150                # ngoai lai (nhap sai)
mask = df["khu_vuc"].notna()
sub = df[mask].sample(40, random_state=1).index
df.loc[sub, "khu_vuc"] = df.loc[sub, "khu_vuc"].str.upper().str.replace(" ", "  ")  # viet hoa + du khoang trang
df = pd.concat([df, df.sample(12, random_state=3)], ignore_index=True)               # dong trung

df.to_csv("du_lieu_mau.csv", index=False, encoding="utf-8-sig")
print("Da tao du_lieu_mau.csv:", df.shape)
