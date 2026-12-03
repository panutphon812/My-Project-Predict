"""ทดสอบกติกาสำคัญด้วยข้อมูลจำลองขนาดเล็ก (ไม่ต้องอ่านไฟล์ M5)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast.config import ExperimentConfig  # noqa: E402
from forecast.features import FEATURE_COLUMNS, build_frame  # noqa: E402
from forecast.metrics import mase_scale, summarize  # noqa: E402
from forecast.splits import make_splits  # noqa: E402


def _toy(n_days=120, n_items=3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    return rng.poisson(3, size=(n_items, n_days)).astype(float), [f"I{i}" for i in range(n_items)], dates


def test_features_do_not_use_future():
    mat, ids, dates = _toy()
    origin = dates[80]
    a = build_frame(mat, ids, dates, [origin], 14, 56)
    future = mat.copy()
    future[:, 81:] = 999                       # เปลี่ยนข้อมูลหลังจุดเริ่มพยากรณ์ทั้งหมด
    b = build_frame(future, ids, dates, [origin], 14, 56)
    pd.testing.assert_frame_equal(a[FEATURE_COLUMNS], b[FEATURE_COLUMNS])


def test_seasonal_naive_is_same_weekday_last_week():
    mat, ids, dates = _toy()
    fr = build_frame(mat, ids, dates, [dates[80]], 14, 56)
    for h in (1, 7, 8, 14):
        row = fr[(fr["item_id"] == "I0") & (fr["h"] == h)].iloc[0]
        expected_pos = 80 + h - (7 if h <= 7 else 14)
        assert row["same_wd_1"] == mat[0, expected_pos]
        assert dates[expected_pos].day_of_week == row["target_date"].day_of_week


def test_splits_do_not_overlap():
    cfg = ExperimentConfig()
    s = make_splits(cfg)
    h = pd.Timedelta(days=cfg.horizon)
    assert s["validation"].origins[0] >= pd.Timestamp(cfg.train_end)
    assert s["validation"].origins[-1] + h <= pd.Timestamp(cfg.validation_end)
    assert s["test"].origins[0] >= pd.Timestamp(cfg.validation_end)
    assert s["test"].origins[-1] + h <= pd.Timestamp(cfg.test_end)


def test_metrics_handle_zero_scale():
    assert mase_scale(np.zeros(30)) == 0
    pred = pd.DataFrame({"item_id": ["A", "A", "B"], "y_true": [1, 3, 0], "y_pred": [2, 1, 1]})
    res = summarize(pred, pd.Series({"A": 1.0, "B": 0.0})).iloc[0]
    assert res["MAE"] == (1 + 2 + 1) / 3
    assert res["MASE"] == (1 + 2) / 2            # B ถูกตัดออกเพราะตัวหารเป็นศูนย์
    assert res["mase_excluded_rows"] == 1
