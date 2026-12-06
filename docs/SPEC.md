# 规格契约文档 · theater_stage_rank

## 1. 数据契约与模块边界

- **输入候选项 `ShowCandidate`**：`show_id: str`, `genre: str`, `venue_type: str`, `curtain_ts: int`, `remaining_seats: int`, `total_seats: int`, `exposure_pos: int`, `historical_cvr: float`, `cast_popularity: float`, `price_fit: float`, `venue_rating: float`, `distance_km: float`。所有浮点特征入参均须满足 `math.isfinite`，否则抛出 `InvalidShowInputError`。
- **策略快照 `StagePolicySnapshot`**：含 `policy_id`, `version_id`, `config_hash`（基于规范化 JSON 载荷的 SHA-256 摘要）、特征权重、`ips_propensity_floor`、`calibration_temperature`、`ood_entropy_ceiling`、`min_confidence_floor`、衰减配置、滑动窗配置与场馆配额配置。
- **跨模块依赖约束**：所有子包仅通过同级模块的 `__init__.py`、`contracts.py` 或 `service.py` 交互，严禁穿透导入私有实现模块。

## 2. 核心数值公式与误差容限

- **IPS 曝光纠偏**：倾向度 `p = max(propensity_floor, 1 / (1 + 0.35 * (pos - 1)))`，权重 `w = min(6.0, 1 / p)`，纠偏转化率 `cvr_debias = historical_cvr * (1 + 0.18 * ln(w))`。
- **稳定 Softmax**：`z_i = (x_i / T) - max_j(x_j / T)`，`softmax_i = exp(z_i) / sum_j exp(z_j)`。相对 50 位高精度 `Decimal` 参考基线的逐元素最大绝对误差 `< 1e-6`。
- **温度缩放与 ECE**：按 `10` 个等宽置信度分桶计算期望校准误差 `ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)|`，温度搜索步长 `0.05`，覆盖 `[0.40, 4.00]`。
- **半开区间衰减**：有效窗口为 `curtain_ts > now_ts` 且 `remaining_seats >= min_remaining_seats`；分区时段采用半开区间 `[start_ts, end_ts)`。衰减因子 `mult = 0.65 + 0.55 * 0.5^(h / half_life) + urgent_boost * I(h <= urgent_window_hours)`。
- **最大余额配额守恒**：基于 `Decimal` 精确计算各场馆配额 `q_v = total_slots * share_v / sum(shares)`，向下取整后按余数降序补齐余量，保证 `sum(allocated_slots) == total_slots`。

## 3. 退化与异常原因码

| 原因码 | 触发模块 | 含义 |
|---|---|---|
| `curtain_started_or_expired` | `curtain_decay_model` | `curtain_ts <= now_ts`，场次已开演或过期 |
| `sold_out` | `curtain_decay_model` | `remaining_seats < min_remaining_seats` |
| `ood_extreme_feature` | `ticket_cvr_calibrator` | 特征绝对值超过 `25.0` 或 Logit 超过 `20.0` |
| `ood_high_entropy` | `ticket_cvr_calibrator` | 局部多头预测熵超过 `ood_entropy_ceiling` |
| `low_confidence_floor_clamp` | `ticket_cvr_calibrator` | 校准转化率低于 `min_confidence_floor` |
| `EMPTY_RANKING_POOL` | `curtain_rank_audit` | 终排候选为空列表 |
| `ZERO_RELEVANT_LABELS` | `curtain_rank_audit` | 标注相关场次集合为空 |
| `NO_RELEVANT_HITS` | `curtain_rank_audit` | 终排前 K 位未命中任何相关场次 |
