"""ทดสอบการตรวจข้อมูลอัปโหลดและการทำนายด้วยโมเดลที่บันทึกไว้"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast.predict import MODEL_DIR, forecast, load_model, validate_sales  # noqa: E402


def _sales(n_days=90, items=("NEW_A", "NEW_B"), seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    return pd.DataFrame([{"date": d.strftime("%Y-%m-%d"), "item_id": i, "sales": int(rng.poisson(2))}
                         for i in items for d in dates])


def test_validate_reports_each_problem():
    df = _sales()
    assert validate_sales(df, 56) == []
    bad = df.copy()
    bad.loc[0, "sales"] = -1
    bad.loc[1, "date"] = "not-a-date"
    errs = validate_sales(bad, 56)
    assert any("ติดลบ" in e for e in errs) and any("วันที่" in e for e in errs)
    assert any("ซ้ำ" in e for e in validate_sales(pd.concat([df, df.iloc[:3]]), 56))
    assert any("ไม่ต่อเนื่อง" in e for e in validate_sales(df.drop(index=10), 56))
    assert any("ขั้นต่ำ" in e for e in validate_sales(_sales(n_days=30), 56))
    assert validate_sales(df.drop(columns="sales"), 56) == ["ไม่มีคอลัมน์ sales"]


@pytest.mark.skipif(not (MODEL_DIR / "ridge.joblib").exists(), reason="ยังไม่ได้รัน scripts/04_freeze_and_save.py")
@pytest.mark.parametrize("kind", ["lightgbm", "ridge"])
def test_saved_model_forecasts_new_items_without_training(kind):
    model, meta = load_model(kind)
    est_before = model.estimator
    out = forecast(model, _sales(), horizon=meta["horizon"], min_history=meta["min_history_days"])
    assert model.estimator is est_before                      # ไม่ฝึกใหม่
    assert len(out) == 2 * 14 and set(out["h"]) == set(range(1, 15))
    assert out["date"].min() == pd.Timestamp("2016-03-31") and (out["forecast"] >= 0).all()
    with pytest.raises(ValueError):
        forecast(model, _sales(n_days=20))
