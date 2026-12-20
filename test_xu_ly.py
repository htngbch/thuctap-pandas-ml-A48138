"""Kiem thu don vi (unittest) cho cac ham xu ly du lieu. Chay:  python -m unittest -v"""
import unittest
import numpy as np
import pandas as pd
from xu_ly_du_lieu import chuan_hoa_khu_vuc, xu_ly_ngoai_lai_iqr, lam_sach


class TestXuLy(unittest.TestCase):
    def test_chuan_hoa_khu_vuc(self):
        self.assertEqual(chuan_hoa_khu_vuc("HA  NOI"), "Ha Noi")
        self.assertEqual(chuan_hoa_khu_vuc("  da nang "), "Da Nang")
        self.assertTrue(pd.isna(chuan_hoa_khu_vuc(np.nan)))

    def test_ngoai_lai_bi_cat(self):
        s = pd.Series([10, 11, 12, 13, 14, 500])
        r = xu_ly_ngoai_lai_iqr(s)
        self.assertLess(r.max(), 500)
        self.assertEqual(r.iloc[0], 10)  # gia tri binh thuong khong doi

    def test_lam_sach_khong_con_thieu_va_trung(self):
        df = pd.DataFrame({
            "ma_don": ["A", "B", "B", "C"],
            "tuoi": [20, 30, 30, 40],
            "thu_nhap_trieu": [10.0, np.nan, np.nan, 12.0],
            "so_lan_mua_truoc": [1, 2, 2, 3],
            "thoi_gian_xem_phut": [5.0, 6.0, 6.0, np.nan],
            "gia_tri_gio_hang_nghin": [500, 600, 600, 700],
            "khu_vuc": ["Ha Noi", None, None, "HA NOI"],
            "da_mua": [0, 1, 1, 0],
        })
        sach = lam_sach(df)
        self.assertEqual(len(sach), 3)               # da bo 1 dong trung
        self.assertEqual(int(sach.isna().sum().sum()), 0)


if __name__ == "__main__":
    unittest.main()
