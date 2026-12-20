"""Thuc hanh: lam sach, phan tich va xay dung mo hinh hoc may co ban voi Pandas, NumPy, scikit-learn.
Chay:  python xu_ly_du_lieu.py
Ket qua: thu muc ketqua/ (du lieu sach, bieu do, bao cao ket qua dang van ban)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT = "ketqua"
CAC_COT_SO = ["tuoi", "thu_nhap_trieu", "so_lan_mua_truoc", "thoi_gian_xem_phut", "gia_tri_gio_hang_nghin"]
log_lines = []


def ghi(*args):
    """In ra man hinh va luu vao bao cao."""
    s = " ".join(str(a) for a in args)
    print(s)
    log_lines.append(s)


def doc_du_lieu(duong_dan):
    return pd.read_csv(duong_dan, encoding="utf-8-sig")


def kiem_tra_chat_luong(df):
    ghi("=== 1. KIEM TRA CHAT LUONG DU LIEU ===")
    ghi("So dong, so cot:", df.shape)
    ghi("\nKieu du lieu cac cot:\n" + df.dtypes.to_string())
    thieu = df.isna().sum()
    ghi("\nSo gia tri thieu theo cot:\n" + thieu[thieu > 0].to_string())
    ghi("\nSo dong trung lap:", int(df.duplicated().sum()))
    ghi("\nThong ke mo ta (truoc khi lam sach):\n" + df[CAC_COT_SO].describe().round(2).to_string())


def chuan_hoa_khu_vuc(s):
    """Dua ten khu vuc ve dang thong nhat: bo khoang trang thua, viet hoa chu cai dau moi tu."""
    if pd.isna(s):
        return s
    return " ".join(str(s).split()).title()


def xu_ly_ngoai_lai_iqr(series):
    """Cat gia tri ngoai lai ve bien theo quy tac IQR (Q1 - 1.5*IQR, Q3 + 1.5*IQR)."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return series.clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)


def lam_sach(df):
    ghi("\n=== 2. LAM SACH DU LIEU ===")
    df = df.copy()
    truoc = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    ghi(f"Xoa dong trung lap: {truoc} -> {len(df)} dong")

    df["khu_vuc"] = df["khu_vuc"].apply(chuan_hoa_khu_vuc)
    ghi("Cac gia tri khu_vuc sau chuan hoa:", sorted(df["khu_vuc"].dropna().unique()))

    # xu ly ngoai lai truoc, roi moi dien thieu bang trung vi
    for cot in ["tuoi", "thu_nhap_trieu"]:
        df[cot] = xu_ly_ngoai_lai_iqr(df[cot])
    ghi("Da cat ngoai lai (IQR) cho cot: tuoi, thu_nhap_trieu")

    for cot in ["thu_nhap_trieu", "thoi_gian_xem_phut"]:
        tv = df[cot].median()
        df[cot] = df[cot].fillna(tv)
        ghi(f"Dien thieu cot {cot} bang trung vi = {tv:.2f}")
    mode = df["khu_vuc"].mode()[0]
    df["khu_vuc"] = df["khu_vuc"].fillna(mode)
    ghi(f"Dien thieu cot khu_vuc bang gia tri xuat hien nhieu nhat = {mode}")

    ghi("\nSau lam sach: so gia tri thieu =", int(df.isna().sum().sum()), "| so dong =", len(df))
    ghi("Thong ke mo ta (sau lam sach):\n" + df[CAC_COT_SO].describe().round(2).to_string())
    return df


def phan_tich(df):
    ghi("\n=== 3. PHAN TICH KHAM PHA ===")
    ty_le = df["da_mua"].mean()
    ghi(f"Ty le mua hang chung: {ty_le:.1%}")
    theo_kv = df.groupby("khu_vuc")["da_mua"].agg(["count", "mean"]).round(3)
    theo_kv.columns = ["so_don", "ty_le_mua"]
    ghi("\nTy le mua theo khu vuc:\n" + theo_kv.to_string())
    tuong_quan = df[CAC_COT_SO + ["da_mua"]].corr()["da_mua"].drop("da_mua").round(3)
    ghi("\nHe so tuong quan cac bien voi 'da_mua':\n" + tuong_quan.to_string())

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    df["thoi_gian_xem_phut"].hist(ax=ax[0], bins=25)
    ax[0].set_title("Phan bo thoi gian xem (phut)")
    theo_kv["ty_le_mua"].plot.bar(ax=ax[1], rot=0)
    ax[1].set_title("Ty le mua theo khu vuc")
    tuong_quan.plot.barh(ax=ax[2])
    ax[2].set_title("Tuong quan voi 'da_mua'")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "bieu_do_phan_tich.png"), dpi=130)
    plt.close()


def huan_luyen(df):
    ghi("\n=== 4. XAY DUNG VA DANH GIA MO HINH ===")
    X = pd.get_dummies(df[CAC_COT_SO + ["khu_vuc"]], columns=["khu_vuc"], drop_first=True)
    y = df["da_mua"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    ghi(f"Tap huan luyen: {len(X_tr)} dong | Tap kiem tra: {len(X_te)} dong")

    # chuan hoa (z-score) bang thong ke cua tap huan luyen
    mu, sd = X_tr[CAC_COT_SO].mean(), X_tr[CAC_COT_SO].std()
    X_tr_s, X_te_s = X_tr.copy(), X_te.copy()
    X_tr_s[CAC_COT_SO] = (X_tr[CAC_COT_SO] - mu) / sd
    X_te_s[CAC_COT_SO] = (X_te[CAC_COT_SO] - mu) / sd

    models = {
        "Hoi quy Logistic": (LogisticRegression(max_iter=1000), X_tr_s, X_te_s),
        "Cay quyet dinh (max_depth=4)": (DecisionTreeClassifier(max_depth=4, random_state=42), X_tr, X_te),
    }
    ket_qua = {}
    for ten, (m, a, b) in models.items():
        m.fit(a, y_tr)
        pred = m.predict(b)
        acc = accuracy_score(y_te, pred)
        ket_qua[ten] = acc
        ghi(f"\n--- {ten} ---")
        ghi(f"Do chinh xac (accuracy) tren tap kiem tra: {acc:.3f}")
        ghi("Ma tran nham lan [[TN, FP], [FN, TP]]:\n" + str(confusion_matrix(y_te, pred)))
        ghi(classification_report(y_te, pred, digits=3, zero_division=0))
    baseline = max(y_te.mean(), 1 - y_te.mean())
    ghi(f"Moc so sanh (luon doan lop da so): {baseline:.3f}")
    return ket_qua


def main():
    os.makedirs(OUT, exist_ok=True)
    df = doc_du_lieu("du_lieu_mau.csv")
    kiem_tra_chat_luong(df)
    sach = lam_sach(df)
    sach.to_csv(os.path.join(OUT, "du_lieu_da_lam_sach.csv"), index=False, encoding="utf-8-sig")
    phan_tich(sach)
    huan_luyen(sach)
    with open(os.path.join(OUT, "bao_cao_ket_qua.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print("\nDa luu ket qua vao thu muc:", OUT)


if __name__ == "__main__":
    main()
