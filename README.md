> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# theater_stage_rank (5510)

话剧与音乐剧场次精排、购票转化率校准、开演倒计时衰减与剧种/场馆配额重排后端服务（纯 Python 3.11 标准库实现）。

## 业务定位与能力

- **领域归属**：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- **核心流程**：
  1. `show_feature_scorer`：基于历史转化率、卡司热度、余票稀缺度、票价契合度与场馆距离计算逐条特征分，并执行 IPS 曝光位置纠偏。
  2. `ticket_cvr_calibrator`：通过局部极值平移稳定 Softmax 与温度缩放拟合（ECE 最小化）输出校准转化率，并拦截高熵/极端分布外异常样本。
  3. `curtain_decay_model`：按半开区间 `[now_ts, curtain_ts)` 剔除已开演及售罄场次，对临开演场次施加加权倒计时衰减。
  4. `genre_window_diversify`：执行剧种滑动窗打散，采用显式优先级队列裁决冲突规则，保证排列顺序不受输入或规则顺序影响。
  5. `venue_quota_balancer`：使用最大余额法（Hamilton）分配不同体量剧场席位配额，满足整数槽位严格守恒。
  6. `stage_policy_store`：基于 SQLite WAL、乐观锁版本号（`expected_version`）与原子 JSON 快照管理策略修订与回滚，生成确定性 SHA-256 `config_hash` 并失效下游缓存。
  7. `curtain_rank_audit`：计算 NDCG@K、MRR 与剧种香农熵，安全防护空候选池与零相关标签除零边界，并持久化审计明细。

## 快速运行

```bash
# 运行完整单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行 CLI 演示与退化场景
PYTHONPATH=src python3 -m theater_stage_rank.cli demo
PYTHONPATH=src python3 -m theater_stage_rank.cli degraded

# 启动 HTTP 服务（默认端口 8000，Compose 映射 18510:8000）
PYTHONPATH=src python3 -m theater_stage_rank.server --host 127.0.0.1 --port 18510
```

## HTTP 接口清单

- `GET /healthz`：健康检查与 SQLite WAL 状态
- `GET /routes`：路由注册清单
- `POST /api/v1/shows/rank`：执行端到端场次精排与重排
- `POST /api/v1/cvr/calibrate`：拟合温度缩放参数并输出 ECE 对比
- `GET /api/v1/policy/current`：查看当前激活策略及 `config_hash`
- `POST /api/v1/policy/publish`：带 `expected_version` 乐观锁发布新策略
- `POST /api/v1/policy/rollback`：回滚至指定历史策略版本
- `GET /api/v1/policy/history`：查询策略版本历史
- `GET /api/v1/audit/events`：查询重排审计事件
