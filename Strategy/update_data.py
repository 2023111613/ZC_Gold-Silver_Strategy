
import akshare as ak
import pandas as pd
import requests
import argparse
import math
from pathlib import Path
from zoneinfo import ZoneInfo
from tempfile import NamedTemporaryFile
import shutil
import time
from datetime import datetime

# --- 配置 ---
CODE_MAP = {
    'AU.SHF': 'au0',       # 上海黄金期货主力连续
    'AG.SHF': 'ag0',       # 上海白银期货主力连续
    'TL.CFE': 'TL0',       # 30年国债期货主力连续
    'Au9999.SGE': 'Au99.99', # 上海黄金交易所现货
    '000905.SHF': '000905',   # 中证500指数
    '932000.CSI': '932000'    # 中证2000指数 (新增)
}

DATA_DIR = Path(__file__).resolve().parent / "data"
FUTURES = {"AU.SHF", "AG.SHF", "TL.CFE"}
PRICE_COLS = ["Open", "High", "Low", "Close"]



def fetch_csi_index(symbol: str, start_date: str = "20000101") -> pd.DataFrame:
    """
    从中证指数公司官网直接获取指数历史数据。

    背景：ak.index_zh_hist_em() 内部裸调 requests.get() 请求东方财富
    push2his.eastmoney.com，既无浏览器请求头也无 TLS 指纹模拟，
    东方财富服务器对频繁请求做 IP 级反爬（RemoteDisconnected）。
    本函数改用 www.csindex.com.cn 官方 API，无反爬问题，
    同时支持 000905 和 932000，返回完整 OHLCV。

    Args:
        symbol: 指数代码，如 '000905'（中证500）、'932000'（中证2000）
        start_date: 起始日期，格式 YYYYMMDD

    Returns:
        包含 Date/Open/High/Low/Close/Volume 列的 DataFrame

    Raises:
        requests.RequestException: 网络请求失败时抛出
    """
    url = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
    end_date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
    params = {"indexCode": symbol, "startDate": start_date, "endDate": end_date}

    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    data = r.json().get("data", [])

    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df = df.rename(columns={
        "tradeDate": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "tradingVol": "Volume",
    })

    # 过滤基准日（OHLC 为 None 的行，如 932000 的 2000-01-01 基准行）
    df = df.dropna(subset=["Open", "High", "Low"]).reset_index(drop=True)

    cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    return df[[c for c in cols if c in df.columns]].copy()


def fetch_index_data(wind_code: str, ak_code: str, max_retries: int = 3) -> pd.DataFrame:
    """
    多源获取股票指数历史数据，按可靠性依次尝试：
      1. CSI 官网 — 同时支持 000905 和 932000，无反爬（首选）
      2. 新浪财经 — 仅支持 000905，作为备选
      3. 东方财富 — 最后手段，带重试（可能被反爬拦截）

    Args:
        wind_code: Wind 代码，如 '000905.SHF'
        ak_code: 指数代码，如 '000905'
        max_retries: 每个数据源的最大重试次数

    Returns:
        包含 OHLCV 列的 DataFrame；全部失败时返回空 DataFrame
    """
    # --- Source 1: CSI 官网（首选）---
    for attempt in range(max_retries):
        try:
            print(f"   [源1-CSI官网] 第 {attempt + 1}/{max_retries} 次尝试...")
            df = fetch_csi_index(ak_code)
            if not df.empty:
                print(f"   ✅ CSI官网获取成功，共 {len(df)} 条")
                return df
            print(f"   ⚠️ CSI官网返回空数据")
        except Exception as e:
            print(f"   ⚠️ CSI官网失败: {type(e).__name__}: {e}")
        time.sleep(2)

    # --- Source 2: 新浪财经（仅 000905）---
    if wind_code == '000905.SHF':
        for attempt in range(max_retries):
            try:
                print(f"   [源2-新浪] 第 {attempt + 1}/{max_retries} 次尝试...")
                df = ak.index_zh_daily_sina(symbol=f"sh{ak_code}")
                if not df.empty:
                    print(f"   ✅ 新浪获取成功，共 {len(df)} 条")
                    return df
                print(f"   ⚠️ 新浪返回空数据")
            except Exception as e:
                print(f"   ⚠️ 新浪失败: {type(e).__name__}: {e}")
            time.sleep(2)

    # --- Source 3: 东方财富（最后手段）---
    for attempt in range(max_retries):
        try:
            print(f"   [源3-东方财富] 第 {attempt + 1}/{max_retries} 次尝试...")
            df = ak.index_zh_hist_em(symbol=ak_code, period="daily", start_date="19700101")
            if not df.empty:
                print(f"   ✅ 东方财富获取成功，共 {len(df)} 条")
                return df
            print(f"   ⚠️ 东方财富返回空数据")
        except Exception as e:
            print(f"   ⚠️ 东方财富失败: {type(e).__name__}: {e}")
        time.sleep(5)

    return pd.DataFrame()


def retry_network(call, attempts=3):
    """Retry ordinary transient network errors with bounded backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt == attempts:
                raise
            print(f"网络请求超时/连接失败，第 {attempt}/{attempts} 次；稍后重试: {type(exc).__name__}", flush=True)
            time.sleep(2 ** attempt)


def fetch_symbol(wind_code):
    ak_code = CODE_MAP[wind_code]
    if wind_code in FUTURES:
        return retry_network(lambda: ak.futures_main_sina(symbol=ak_code))
    if wind_code == "Au9999.SGE":
        return retry_network(lambda: ak.spot_hist_sge(symbol=ak_code))
    return fetch_index_data(wind_code, ak_code)


def normalize(raw, symbol):
    """Reject malformed provider data rather than creating synthetic OHLC."""
    if raw.empty:
        raise ValueError("数据源返回空表")
    aliases = {
        "日期": "Date", "date": "Date",
        "收盘价": "Close", "收盘": "Close", "close": "Close", "price": "Close", "last": "Close",
        "最高价": "High", "最高": "High", "high": "High", "max": "High",
        "最低价": "Low", "最低": "Low", "low": "Low", "min": "Low",
        "开盘价": "Open", "开盘": "Open", "open": "Open",
        "成交量": "Volume", "vol": "Volume", "volume": "Volume", "tradingVol": "Volume",
    }
    df = raw.rename(columns=aliases)
    cols = ["Date", *PRICE_COLS] + ([] if symbol == "Au9999.SGE" else ["Volume"])
    if df.columns.duplicated().any():
        raise ValueError("列名映射后出现重复列")
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"缺少所需列: {sorted(missing)}")
    df = df[cols].copy()
    df["Date"] = pd.to_datetime(df["Date"].astype(str), errors="raise").dt.normalize()
    if df["Date"].isna().any() or df["Date"].duplicated().any():
        raise ValueError("日期为空或重复")
    for col in cols[1:]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")
    return df.set_index("Date").sort_index()


def validate_new(df, symbol):
    if df.empty:
        return
    if not df.map(math.isfinite).all().all():
        raise ValueError("新增行情存在空值或非有限数值")
    if (df[PRICE_COLS] <= 0).any().any():
        raise ValueError("新增行情存在非正价格")
    if (df["High"] < df["Low"]).any():
        raise ValueError("新增行情最高价低于最低价")
    # SGE's close field may use a different convention from intraday OHLC.
    if symbol != "Au9999.SGE":
        if ((df["High"] < df[["Open", "Close"]].max(axis=1)) |
            (df["Low"] > df[["Open", "Close"]].min(axis=1))).any():
            raise ValueError("新增行情 OHLC 不一致")
    if "Volume" in df and (df["Volume"] < 0).any():
        raise ValueError("新增行情成交量为负")


def exchange_calendar(as_of):
    """Mainland trading date proxy; refuse to guess if coverage ends early."""
    raw = retry_network(ak.calendar_trade_date_hist_sina)
    dates = pd.DatetimeIndex(pd.to_datetime(raw["trade_date"], errors="raise")).normalize()
    if dates.empty or dates.isna().any() or dates.has_duplicates or dates.max() < as_of:
        raise ValueError("交易日历缺失或覆盖不足；可用 --expected-date 指定已核实的交易日")
    return dates.sort_values()


def expected_session():
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    cutoff = pd.Timestamp(now.date())
    if now.hour < 17:
        cutoff -= pd.Timedelta(days=1)
    dates = exchange_calendar(cutoff)
    return dates[dates <= cutoff][-1], dates


def prepare_update(path, raw, symbol, expected, calendar=None):
    source = normalize(raw, symbol)
    if not path.exists():
        raise ValueError("缺少原始 CSV；拒绝从未知历史覆盖初始化")
    old_raw = pd.read_csv(path)
    old = normalize(old_raw, symbol)
    if old_raw.columns.tolist() != ["Date", *old.columns]:
        raise ValueError("原 CSV 列顺序与追加格式不一致")
    if not pd.to_datetime(old_raw["Date"], errors="raise").is_monotonic_increasing or old.empty:
        raise ValueError("本地历史数据为空或日期异常")
    last = old.index[-1]
    if last > expected:
        raise ValueError(f"本地历史末日 {last.date()} 晚于指定交易日")
    if source.index[-1] < expected or expected not in source.index:
        raise ValueError(f"数据源末日 {source.index[-1].date()} 未覆盖目标交易日 {expected.date()}")
    if last not in source.index:
        raise ValueError(f"数据源缺少历史衔接日 {last.date()}")
    new = source.loc[(source.index > last) & (source.index <= expected)]
    validate_new(new, symbol)
    if calendar is not None and symbol != "Au9999.SGE":
        needed = calendar[(calendar > last) & (calendar <= expected)]
        if not needed.equals(new.index):
            missing = needed.difference(new.index).strftime("%Y-%m-%d").tolist()
            extra = new.index.difference(needed).strftime("%Y-%m-%d").tolist()
            raise ValueError(f"新增交易日期与日历不一致，缺失 {missing}，额外 {extra}")
    print(f"{symbol}: 历史 {len(old)} 行，{last.date()} -> {expected.date()}，新增 {len(new)} 行")
    return new


def append_csv(path, new):
    """Preserve exact existing CSV bytes and replace atomically after append."""
    if new.empty:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        shutil.copyfile(path, temp)
        with temp.open("ab+") as fh:
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
        new.to_csv(temp, mode="a", header=False, date_format="%Y-%m-%d")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def update_data_akshare(data_dir=DATA_DIR, symbols=None, expected_date=None, dry_run=False):
    if expected_date is None:
        expected, calendar = expected_session()
    else:
        expected = pd.Timestamp(expected_date).normalize()
        if expected > pd.Timestamp(datetime.now(ZoneInfo("Asia/Shanghai")).date()):
            raise ValueError("目标日期不得晚于当前北京时间日期")
        calendar = None  # Explicit override uses a verified date, not a full session calendar.
    print(f"目标交易日：{expected.date()}；dry_run={dry_run}")
    candidates, errors = {}, []
    for symbol in symbols or list(CODE_MAP):
        try:
            path = Path(data_dir) / f"{symbol}.csv"
            candidates[symbol] = prepare_update(path, fetch_symbol(symbol), symbol, expected, calendar)
        except Exception as exc:
            print(f"ERROR {symbol}: {type(exc).__name__}: {exc}", flush=True)
            errors.append(symbol)
        time.sleep(1)
    if {"AU.SHF", "AG.SHF"} <= candidates.keys() and not candidates["AU.SHF"].index.equals(candidates["AG.SHF"].index):
        errors.append("AU/AG")
        print("ERROR 黄金、白银新增日期不一致")
    if errors:
        raise RuntimeError(f"数据验证失败: {', '.join(errors)}；不写入任何 CSV")
    if not dry_run:
        for symbol, new in candidates.items():
            append_csv(Path(data_dir) / f"{symbol}.csv", new)
    print("验证全部通过；" + ("仅预检，没有写入文件" if dry_run else "更新完成"))
    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="更新并验证已有行情 CSV")
    parser.add_argument("--dry-run", action="store_true", help="只验证数据，不写入")
    parser.add_argument("--expected-date", help="已核实的目标交易日 YYYY-MM-DD；不校验中间交易日历")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--symbols", nargs="+", choices=list(CODE_MAP))
    args = parser.parse_args()
    update_data_akshare(args.data_dir, args.symbols, args.expected_date, args.dry_run)
