# ZC_Gold-Silver_Strategy
Strategies for identifying buying and selling points...

## 数据更新与检查

- 使用 Ubuntu 24.04 / Python 3.12，数据更新依赖见 `Strategy/requirements-update.txt`。
- 每天北京时间 17:00 自动检查数据；相关代码推送到 main 时执行仅预检的自动测试；手动运行默认仅预检，不写入 CSV。
- 检查交易日历、目标交易日、日期重复/缺口、OHLCV 字段和新数据有效性；网络超时或连接失败进行最多三次尝试；任何品种仍失败会退出非零状态。通过后仅追加新日期，不覆盖已有历史记录。
- `.github/workflows/daily_update.yml` 是 GitHub 实际执行的工作流；`Strategy/daily_update.yml` 是历史配置，不会自动运行。

本地更新（在有权使用的数据目录中执行）：

```bash
python -m pip install -r Strategy/requirements-update.txt
python -m unittest discover -s Strategy/tests -v
python Strategy/update_data.py --dry-run
python Strategy/update_data.py
```

如数据源交易日历暂未覆盖目标日期，可在查证交易所日历后手工指定 `--expected-date YYYY-MM-DD`；该模式仅校验目标日期及数据结构，不校验逐日交易日历缺口。

公开数据发布：数据来自新浪财经（期货连续）、上海黄金交易所及指数数据源，数据使用及再分发授权独立于代码。**默认只进行预检，不向公开仓库提交新行情。** 仅在确认具有相关数据对外发布权限后，在仓库 Settings → Secrets and variables → Actions → Variables 设置 `PUBLISH_MARKET_DATA=true`，即可恢复定时更新并提交行情 CSV。手动运行仍默认 Dry run。

连续期货行情用于研究信号，不代表实际可交易合约的回测表现。
