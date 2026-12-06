# 系统设计文档 · 话剧音乐剧场次精排与剧种打散开演时效重排（`theater_stage_rank`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：串联 IPS 曝光位置纠偏、温度校准与 OOD 拒识、半开区间开演倒计时衰减、确定性剧种滑动窗打散、最大余额场馆配额守恒及 SQLite WAL 策略版本联动失效。
- 使用者与场景：演艺票务平台排序工程师在临近开演、极端异常特征、冷门深位优质场次与高并发策略更新下验证精排重排质量与不变量。
- **业务对象与输出**：对象：观演用户城市剧场候选场次与开演倒计时余票状态；结果：兼顾购票转化、剧种滑动窗打散与临开演优先的终排序列
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 场次特征与纠偏打分 | 计算单场次特征向量、IPS 位置纠偏权重与批不变原始 Logit | 模块门面 `service.py` | `src/theater_stage_rank/show_feature_scorer/contracts.py` `src/theater_stage_rank/show_feature_scorer/scorer_matrix.py` `src/theater_stage_rank/show_feature_scorer/service.py` | `tests/test_show_feature_scorer.py` |
| 购票转化校准与拒识 | 局部极值平移稳定 Softmax、温度缩放 ECE 拟合与 OOD 异常样本拒识降级 | 模块门面 `service.py` | `src/theater_stage_rank/ticket_cvr_calibrator/contracts.py` `src/theater_stage_rank/ticket_cvr_calibrator/temperature_ece.py` `src/theater_stage_rank/ticket_cvr_calibrator/service.py` | `tests/test_ticket_cvr_calibrator.py` |
| 开演倒计时衰减模型 | 半开区间 `[now_ts, curtain_ts)` 过滤已开演/售罄场次并计算临开演加权衰减 | 模块门面 `service.py` | `src/theater_stage_rank/curtain_decay_model/contracts.py` `src/theater_stage_rank/curtain_decay_model/countdown_decay.py` `src/theater_stage_rank/curtain_decay_model/service.py` | `tests/test_curtain_decay_model.py` |
| 剧种滑动窗打散引擎 | 基于滑动窗限制同剧种密度，并通过显式优先级排序解决多规则冲突 | 模块门面 `service.py` | `src/theater_stage_rank/genre_window_diversify/contracts.py` `src/theater_stage_rank/genre_window_diversify/sliding_diversifier.py` `src/theater_stage_rank/genre_window_diversify/service.py` | `tests/test_genre_window_diversify.py` |
| 场馆配额最大余额均衡 | 采用 Hamilton 最大余额法分配不同场馆类别槽位并保证整数配额严格守恒 | 模块门面 `service.py` | `src/theater_stage_rank/venue_quota_balancer/contracts.py` `src/theater_stage_rank/venue_quota_balancer/largest_remainder.py` `src/theater_stage_rank/venue_quota_balancer/service.py` | `tests/test_venue_quota_balancer.py` |
| 策略版本持久化台账 | SQLite WAL + `BEGIN IMMEDIATE` 乐观锁发布/回滚策略并广播 SHA-256 `config_hash` | 模块门面 `service.py` | `src/theater_stage_rank/stage_policy_store/contracts.py` `src/theater_stage_rank/stage_policy_store/capacity.py` `src/theater_stage_rank/stage_policy_store/policy_journal.py` `src/theater_stage_rank/stage_policy_store/service.py` | `tests/test_stage_policy_store.py` |
| 多城策略开售与承接裁定 | 新城剧场构成对主城配额的 Hamilton 承压裁定、固化继承来源版本与哈希、分城快照隔离 | 模块门面 `service.py` | `src/theater_stage_rank/stage_policy_store/capacity.py` `src/theater_stage_rank/stage_policy_store/policy_journal.py` `src/theater_stage_rank/stage_policy_store/service.py` | `tests/test_multi_city_policy.py` |
| 重排评估与审计追踪 | 统计 NDCG@K、MRR 与剧种熵，防护零相关/空候选集除零边界并落库审计 | 模块门面 `service.py` | `src/theater_stage_rank/curtain_rank_audit/contracts.py` `src/theater_stage_rank/curtain_rank_audit/metrics_reconciler.py` `src/theater_stage_rank/curtain_rank_audit/service.py` | `tests/test_curtain_rank_audit.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 (M4) | 多条重排规则同时命中同一场次；常见误区：按字典遍历或代码书写顺序覆盖，打乱输入或规则顺序即变 | 按 `(-priority, rule_name)` 排序裁决并输出 `RuleConflictRecord` | `src/theater_stage_rank/genre_window_diversify/sliding_diversifier.py:38` | `tests/test_genre_window_diversify.py::TestGenreWindowDiversify::test_deterministic_rule_priority_order_independent_of_dict_order` |
| 半开时间与数值区间边界 (M3) | 场次恰好在 `curtain_ts == now_ts` 或时段边界切分；常见误区：闭区间两端都计入，已开演瞬间被误判可售或跨时段重复计数 | 强制 `delta_seconds <= 0` 剔除及 `[start_ts, end_ts)` 半开区间判定 | `src/theater_stage_rank/curtain_decay_model/countdown_decay.py:45` | `tests/test_curtain_decay_model.py::TestCurtainDecayModel::test_half_open_curtain_boundary_excludes_exact_now_ts` |
| 离散配额舍入守恒分配 (M5) | 各剧场类别配额分别四舍五入后总槽位不等；常见误区：10 槽位三等分得到 3+3+3=9 或 4+4+4=12 | `Decimal` 精确余数 + Hamilton 最大余额法补齐至 `allocated_sum == total_slots` | `src/theater_stage_rank/venue_quota_balancer/largest_remainder.py:24` | `tests/test_venue_quota_balancer.py::TestVenueQuotaBalancer::test_largest_remainder_conserves_exact_total_slots` |
| 极端得分数值溢出稳定性 (M2) | 极端大 Logit `±500` 引发 Softmax 指数溢出；常见误区：直接 `math.exp(x)` 抛出 `OverflowError` 或全零除零 | `max(scaled)` 平移后再指数归一化，全对齐 50 位 `Decimal` 基线 | `src/theater_stage_rank/ticket_cvr_calibrator/temperature_ece.py:14` | `tests/test_ticket_cvr_calibrator.py::TestTicketCvrCalibrator::test_extreme_logits_softmax_stability_and_decimal_parity` |
| 空集与零正样本安全评测 (M7) | 空候选池或无相关标注场次计算 NDCG/MRR；常见误区：`idcg == 0` 时直接 `dcg / idcg` 崩溃或假报高分 | 显式短路返回 `ZERO_RELEVANT_LABELS` / `EMPTY_RANKING_POOL` 状态码 | `src/theater_stage_rank/curtain_rank_audit/metrics_reconciler.py:31` | `tests/test_curtain_rank_audit.py::TestCurtainRankAudit::test_zero_relevant_labels_guard_returns_status_without_zero_division` |
| 置信度校准与分布外拒识 (M2) | 未校准高自信放行与分布外极端特征高分穿透；常见误区：把原始 Logit/Sigmoid 直接当转化概率，OOD 异常场次置信度达 0.99 | 温度缩放降低 ECE，且对特征异常/高熵样本触发 `ood_rejected` 降级 | `src/theater_stage_rank/ticket_cvr_calibrator/temperature_ece.py:120` | `tests/test_ticket_cvr_calibrator.py::TestTicketCvrCalibrator::test_ood_extreme_input_triggers_rejection_fallback` |
| 多路异构分数融合与位置纠偏 (M1) | 首屏高曝光场次垄断，深位高转化场次被埋没；常见误区：仅按原始 `historical_cvr` 排序，忽略曝光位置偏差 | 计算受限倾向度 `propensity` 并施加 IPS 逆倾向纠偏权重 | `src/theater_stage_rank/show_feature_scorer/scorer_matrix.py:21` | `tests/test_show_feature_scorer.py::TestShowFeatureScorer::test_ips_position_debiasing_lifts_deep_position_tail_item` |
| 单条与拼批推理结果一致性 (M1) | `batch=1` 与 `batch=N` 混入极端样本时单条得分漂移；常见误区：在批内做 min-max 或 z-score 标准化导致同场次得分随邻近项波动 | 严格逐条独立计算特征与 Logit，禁用跨样本批统计耦合 | `src/theater_stage_rank/show_feature_scorer/scorer_matrix.py:53` | `tests/test_show_feature_scorer.py::TestShowFeatureScorer::test_batch_one_vs_batch_n_scoring_invariance` |

## 4. 核心不变式与一致性约束

- 配额守恒：`QuotaAllocationPlan.allocated_sum == total_slots` 对任意非负整数槽位恒成立。
- 批不变性：单条打分与混批打分 `raw_logit` 及 `calibrated_cvr` 绝对差 `< 1e-9`。
- 状态传播：`stage_policy_store` 发布或回滚版本后生成新 `config_hash`，同步触发 `curtain_decay_model`、`genre_window_diversify`、`venue_quota_balancer` 缓存失效计数递增，并在 `curtain_rank_audit` 留痕。
- 多城隔离：每个 `policy_id` 的版本序列、激活标记、`config_hash` 与原子快照文件相互独立；新城沿用主城后其 `origin_policy_id` / `origin_version_id` / `origin_config_hash` 固定为开售时点的主城激活版本。
- 开售裁定守恒：`CityCapacityDecision.compatible` 当且仅当主城 Hamilton 配额中每个正配额场馆类型在新城可承接槽位 `>=` 所需槽位；裁定与开售写入同一事务，不可承接时不产生任何新城修订。

## 4.1 多城开售 / 回滚 / 并发更新时序

1. 调用方提交新城 `city_policy_id` 与剧场构成（`venue_type -> 可承接槽位数`）。
2. `evaluate_city_capacity` 以主城**当前激活**修订的 `venue_quota` 计算整数配额并逐类比对新城容量。
3. 可承接：`BEGIN IMMEDIATE` 内读取主城激活修订，固化 `origin_*`，写新城 v1 修订并提交，随后在文件锁内重读激活行、原子替换该城快照文件。
4. 不可承接：抛出 `CityQuotaIncompatibleError`，事务回滚，新城无任何修订/快照残留。
5. 回滚后再发：发布以激活修订为基座，版本号 = 该城最新版本 + 1；`expected_version` 允许为激活版本或最新版本，其余判过期（HTTP 409）。
6. 并发多城：各城事务与快照文件互不共享写路径，主城后续变更不回流到已固定来源的新城。

## 5. 运行边界与非目标范围

- 本系统定位为单机离线自足的检索/推荐核心引擎（CLI + 标准库 HTTP 服务），不依赖外部消息队列、分布式向量库或第三方 Python 运行时包。
- 持久化状态默认写入本地 SQLite WAL 数据库与原子 JSON 快照文件；容器部署支持纯标准库跨架构（`arm64` / `amd64`）无网运行。
