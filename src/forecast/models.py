"""โมเดลพยากรณ์ 2 แบบ ใช้อินเทอร์เฟซเดียวกัน: fit(frame) / predict(frame)

1. LightGBM  : gradient boosting tree แบบโมเดลร่วมหลายสินค้า (แนวทางที่ใช้มากในผู้ชนะ M5,
               Makridakis et al., 2022) รองรับยอดขายที่เป็นศูนย์บ่อยด้วย objective แบบ tweedie/poisson
2. Ridge     : การถดถอยเชิงเส้นแบบมี regularization ตีความค่าสัมประสิทธิ์ได้ เป็นคู่เทียบที่เรียบง่าย
               กว่าโมเดลต้นไม้ (Hyndman & Athanasopoulos, 2021 บทการถดถอยกับอนุกรมเวลา)

ทั้งสองแบบไม่ใช้รหัสสินค้าเป็นตัวแปร และไม่ฝึกใหม่ตอนทำนาย
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_GROUPS


def feature_list(groups: list[str]) -> list[str]:
    return [c for g in groups for c in FEATURE_GROUPS[g]]


@dataclass
class ForecastModel:
    kind: str                         # "lightgbm" | "ridge"
    params: dict[str, Any]
    feature_groups: list[str]
    train_window_days: int | None = None   # None = ใช้ประวัติทั้งหมด
    seed: int = 812
    estimator: Any = field(default=None, repr=False)

    @property
    def features(self) -> list[str]:
        return feature_list(self.feature_groups)

    @property
    def name(self) -> str:
        return self.kind

    def _make(self):
        if self.kind == "lightgbm":
            return lgb.LGBMRegressor(random_state=self.seed, verbose=-1, **self.params)
        if self.kind == "ridge":
            p = dict(self.params)
            target = p.pop("target", "none")
            reg = make_pipeline(StandardScaler(), Ridge(**p))
            if target == "log1p":
                return TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)
            return reg
        raise ValueError(self.kind)

    def fit(self, frame: pd.DataFrame) -> "ForecastModel":
        if self.train_window_days:
            start = frame["target_date"].max() - pd.Timedelta(days=self.train_window_days)
            frame = frame[frame["target_date"] > start]
        self.estimator = self._make()
        self.estimator.fit(frame[self.features], frame["y_true"])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("โมเดลยังไม่ได้ฝึก")
        return np.clip(self.estimator.predict(frame[self.features]), 0, None)

    def spec(self) -> dict[str, Any]:
        """ข้อมูลที่พอสร้างโมเดลเดิมซ้ำได้ (ไม่รวมน้ำหนักที่ฝึกแล้ว)"""
        return {"kind": self.kind, "params": self.params, "feature_groups": self.feature_groups,
                "train_window_days": self.train_window_days, "seed": self.seed}

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> "ForecastModel":
        return cls(**spec)
