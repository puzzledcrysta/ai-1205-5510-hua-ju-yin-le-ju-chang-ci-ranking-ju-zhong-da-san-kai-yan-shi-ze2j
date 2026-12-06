# 架构与核心设计 · theater_stage_rank (5510)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）
- **核心机制**：串联 IPS 曝光位置纠偏、温度校准与 OOD 拒识、半开区间开演倒计时衰减、确定性剧种滑动窗打散、最大余额场馆配额守恒及 SQLite WAL 策略版本联动失效。
- **业务场景**：演艺票务平台排序工程师在临近开演、极端异常特征、冷门深位优质场次与高并发策略更新下验证精排重排质量与不变量。

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 场次特征与纠偏打分 | 场次特征与纠偏打分；计算单场次特征向量、IPS 位置纠偏权重与批不变原始 Logit | `src/theater_stage_rank/show_feature_scorer/contracts.py` `src/theater_stage_rank/show_feature_scorer/scorer_matrix.py` `src/theater_stage_rank/show_feature_scorer/service.py` | `tests/test_show_feature_scorer.py` |
| 购票转化校准与拒识 | 购票转化校准与拒识；局部极值平移稳定 Softmax、温度缩放 ECE 拟合与 OOD 异常样本拒识降级 | `src/theater_stage_rank/ticket_cvr_calibrator/contracts.py` `src/theater_stage_rank/ticket_cvr_calibrator/temperature_ece.py` `src/theater_stage_rank/ticket_cvr_calibrator/service.py` | `tests/test_ticket_cvr_calibrator.py` |
| 开演倒计时衰减模型 | 开演倒计时衰减模型；半开区间 `[now_ts, curtain_ts)` 过滤已开演/售罄场次并计算临开演加权衰减 | `src/theater_stage_rank/curtain_decay_model/contracts.py` `src/theater_stage_rank/curtain_decay_model/countdown_decay.py` `src/theater_stage_rank/curtain_decay_model/service.py` | `tests/test_curtain_decay_model.py` |
| 剧种滑动窗打散引擎 | 剧种滑动窗打散引擎；基于滑动窗限制同剧种密度，并通过显式优先级排序解决多规则冲突 | `src/theater_stage_rank/genre_window_diversify/contracts.py` `src/theater_stage_rank/genre_window_diversify/sliding_diversifier.py` `src/theater_stage_rank/genre_window_diversify/service.py` | `tests/test_genre_window_diversify.py` |
| 场馆配额最大余额均衡 | 场馆配额最大余额均衡；采用 Hamilton 最大余额法分配不同场馆类别槽位并保证整数配额严格守恒 | `src/theater_stage_rank/venue_quota_balancer/contracts.py` `src/theater_stage_rank/venue_quota_balancer/largest_remainder.py` `src/theater_stage_rank/venue_quota_balancer/service.py` | `tests/test_venue_quota_balancer.py` |
| 策略版本持久化台账 | 策略版本持久化台账；SQLite WAL + `BEGIN IMMEDIATE` 乐观锁发布/回滚策略并广播 SHA-256 `config_hash` | `src/theater_stage_rank/stage_policy_store/contracts.py` `src/theater_stage_rank/stage_policy_store/capacity.py` `src/theater_stage_rank/stage_policy_store/policy_journal.py` `src/theater_stage_rank/stage_policy_store/service.py` | `tests/test_stage_policy_store.py` |
| 多城策略开售与承接裁定 | 新城剧场构成对主城配额的 Hamilton 承压裁定、固化继承来源版本与哈希、分城快照与并发写隔离 | `src/theater_stage_rank/stage_policy_store/capacity.py` `src/theater_stage_rank/stage_policy_store/policy_journal.py` `src/theater_stage_rank/stage_policy_store/service.py` | `tests/test_multi_city_policy.py` |
| 重排评估与审计追踪 | 重排评估与审计追踪；统计 NDCG@K、MRR 与剧种熵，防护零相关/空候选集除零边界并落库审计 | `src/theater_stage_rank/curtain_rank_audit/contracts.py` `src/theater_stage_rank/curtain_rank_audit/metrics_reconciler.py` `src/theater_stage_rank/curtain_rank_audit/service.py` | `tests/test_curtain_rank_audit.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | M4：多条重排规则同时命中同一场次：按 `(-priority, rule_name)` 排序裁决并输出 `RuleConflictRecord` | `src/theater_stage_rank/genre_window_diversify/sliding_diversifier.py:38` | `tests/test_genre_window_diversify.py::TestGenreWindowDiversify::test_deterministic_rule_priority_order_independent_of_dict_order` |
| INV-02 | M3：场次恰好在 `curtain_ts == now_ts` 或时段边界切分：强制 `delta_seconds <= 0` 剔除及 `[start_ts, end_ts)` 半开区间判定 | `src/theater_stage_rank/curtain_decay_model/countdown_decay.py:45` | `tests/test_curtain_decay_model.py::TestCurtainDecayModel::test_half_open_curtain_boundary_excludes_exact_now_ts` |
| INV-03 | M5：各剧场类别配额分别四舍五入后总槽位不等：`Decimal` 精确余数 + Hamilton 最大余额法补齐至 `allocated_sum == total_slots` | `src/theater_stage_rank/venue_quota_balancer/largest_remainder.py:24` | `tests/test_venue_quota_balancer.py::TestVenueQuotaBalancer::test_largest_remainder_conserves_exact_total_slots` |
| INV-04 | M2：极端大 Logit `±500` 引发 Softmax 指数溢出：`max(scaled)` 平移后再指数归一化，全对齐 50 位 `Decimal` 基线 | `src/theater_stage_rank/ticket_cvr_calibrator/temperature_ece.py:14` | `tests/test_ticket_cvr_calibrator.py::TestTicketCvrCalibrator::test_extreme_logits_softmax_stability_and_decimal_parity` |
| INV-05 | M7：空候选池或无相关标注场次计算 NDCG/MRR：显式短路返回 `ZERO_RELEVANT_LABELS` / `EMPTY_RANKING_POOL` 状态码 | `src/theater_stage_rank/curtain_rank_audit/metrics_reconciler.py:31` | `tests/test_curtain_rank_audit.py::TestCurtainRankAudit::test_zero_relevant_labels_guard_returns_status_without_zero_division` |
| INV-06 | M2：未校准高自信放行与分布外极端特征高分穿透：温度缩放降低 ECE，且对特征异常/高熵样本触发 `ood_rejected` 降级 | `src/theater_stage_rank/ticket_cvr_calibrator/temperature_ece.py:120` | `tests/test_ticket_cvr_calibrator.py::TestTicketCvrCalibrator::test_ood_extreme_input_triggers_rejection_fallback` |
| INV-07 | M1：首屏高曝光场次垄断，深位高转化场次被埋没：计算受限倾向度 `propensity` 并施加 IPS 逆倾向纠偏权重 | `src/theater_stage_rank/show_feature_scorer/scorer_matrix.py:21` | `tests/test_show_feature_scorer.py::TestShowFeatureScorer::test_ips_position_debiasing_lifts_deep_position_tail_item` |
| INV-08 | M1：`batch=1` 与 `batch=N` 混入极端样本时单条得分漂移：严格逐条独立计算特征与 Logit，禁用跨样本批统计耦合 | `src/theater_stage_rank/show_feature_scorer/scorer_matrix.py:53` | `tests/test_show_feature_scorer.py::TestShowFeatureScorer::test_batch_one_vs_batch_n_scoring_invariance` |
| INV-09 | M8：新城未建本地策略：先按新城剧场构成对主城配额做 Hamilton 承压裁定，可承接才沿用主城并固定来源版本/哈希，否则拦截开售且不落半成品修订 | `src/theater_stage_rank/stage_policy_store/capacity.py:117` `src/theater_stage_rank/stage_policy_store/policy_journal.py:290` | `tests/test_multi_city_policy.py::TestMultiCityPolicyLedger::test_capable_city_inherits_source_policy_and_pins_version` `tests/test_multi_city_policy.py::TestMultiCityPolicyLedger::test_incapable_city_is_blocked_instead_of_mismatched_ratio` |
| INV-10 | M8：回滚后再发：以现行激活修订为载荷基座续写，版本号取最新+1 保证单调，被废弃改动不复活；中断事务回滚保留上一激活版 | `src/theater_stage_rank/stage_policy_store/policy_journal.py:196` | `tests/test_multi_city_policy.py::TestMultiCityPolicyLedger::test_rollback_then_republish_continues_active_version_and_drops_discarded_changes` |
| INV-11 | M8：多城并发改策略：修订表按 `(policy_id, version_id)` 隔离，快照按城市分文件并在文件锁内重读激活行原子写盘，版本与继承来源不串城 | `src/theater_stage_rank/stage_policy_store/policy_journal.py:72` `src/theater_stage_rank/stage_policy_store/policy_journal.py:151` | `tests/test_multi_city_policy.py::TestMultiCityPolicyLedger::test_concurrent_city_and_main_updates_do_not_cross_version_or_origin` `tests/test_multi_city_policy.py::TestMultiCityPolicyLedger::test_two_city_snapshot_paths_are_distinct` |
