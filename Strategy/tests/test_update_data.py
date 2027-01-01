import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import requests
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import update_data as updater


def quotes(dates):
    return pd.DataFrame({"Date": dates, "Open": 10, "High": 12, "Low": 9, "Close": 11, "Volume": 123})


EXPECTED = pd.Timestamp("2026-12-31")
# Fixtures are synthetic, not real market prices.
DATES = ["2026-12-29", "2026-12-30", "2026-12-31"]


class UpdateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.path = self.folder / "AU.SHF.csv"
        self.ag = self.folder / "AG.SHF.csv"
        quotes(DATES[:1]).to_csv(self.path, index=False)
        self.ag.write_bytes(self.path.read_bytes())
        self.old = self.path.read_bytes()
        self.calendar = pd.DatetimeIndex(DATES)

    def tearDown(self):
        self.tmp.cleanup()

    def candidate(self, raw):
        return updater.prepare_update(self.path, raw, "AU.SHF", EXPECTED, self.calendar)

    def test_append_and_repeat(self):
        new = self.candidate(quotes(DATES))
        self.assertEqual(len(new), 2)
        updater.append_csv(self.path, new)
        self.assertTrue(self.path.read_bytes().startswith(self.old))
        final = pd.read_csv(self.path)
        self.assertEqual(final.Date.tolist(), DATES)
        self.assertTrue(self.candidate(quotes(DATES)).empty)

    def test_stale(self):
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            self.candidate(quotes(DATES[:2]))

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "空表"):
            self.candidate(pd.DataFrame())

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            self.candidate(quotes(DATES + [DATES[-1]]))

    def test_incomplete_schema(self):
        with self.assertRaisesRegex(ValueError, "缺少"):
            self.candidate(quotes(DATES).drop(columns="Volume"))

    def test_bad_price(self):
        df = quotes(DATES)
        df.loc[2, "Close"] = 100
        with self.assertRaisesRegex(ValueError, "OHLC"):
            self.candidate(df)

    def test_nan_volume(self):
        df = quotes(DATES)
        df.loc[2, "Volume"] = float("nan")
        with self.assertRaisesRegex(ValueError, "非有限"):
            self.candidate(df)

    def test_missing_session(self):
        with self.assertRaisesRegex(ValueError, "日期与日历"):
            self.candidate(quotes([DATES[0], DATES[2]]))

    def test_missing_anchor(self):
        with self.assertRaisesRegex(ValueError, "衔接"):
            self.candidate(quotes(DATES[1:]))

    def test_network_retry_success(self):
        fetch = Mock(side_effect=[requests.ReadTimeout("timeout"), quotes(DATES)])
        with patch.object(updater.time, "sleep") as delay:
            result = updater.retry_network(fetch)
        self.assertEqual(fetch.call_count, 2)
        delay.assert_called_once_with(2)
        pd.testing.assert_frame_equal(result, quotes(DATES))

    def test_network_retry_exhausted(self):
        fetch = Mock(side_effect=requests.ReadTimeout("timeout"))
        with patch.object(updater.time, "sleep"):
            with self.assertRaises(requests.ReadTimeout):
                updater.retry_network(fetch)
        self.assertEqual(fetch.call_count, 3)

    def test_no_retry_nontransient_error(self):
        fetch = Mock(side_effect=ValueError("invalid data"))
        with self.assertRaises(ValueError):
            updater.retry_network(fetch)
        self.assertEqual(fetch.call_count, 1)

    def test_calendar_coverage(self):
        with patch.object(updater.ak, "calendar_trade_date_hist_sina", return_value=pd.DataFrame({"trade_date": DATES[:2]})):
            with self.assertRaisesRegex(ValueError, "覆盖不足"):
                updater.exchange_calendar(EXPECTED)

    def run_update(self, dry_run, spot_failure=False):
        def provider(symbol):
            if spot_failure and symbol == "AG.SHF":
                return pd.DataFrame()
            return quotes(DATES)
        with patch.object(updater, "fetch_symbol", side_effect=provider), patch.object(updater.time, "sleep"):
            updater.update_data_akshare(self.folder, ["AU.SHF", "AG.SHF"], "2026-12-31", dry_run)

    def test_dry_run_no_writes(self):
        self.run_update(True)
        self.assertEqual(self.path.read_bytes(), self.old)
        self.assertEqual(self.ag.read_bytes(), self.old)

    def test_partial_failure_no_writes(self):
        with self.assertRaisesRegex(RuntimeError, "AG"):
            self.run_update(False, True)
        self.assertEqual(self.path.read_bytes(), self.old)
        self.assertEqual(self.ag.read_bytes(), self.old)

    def test_both_success(self):
        self.run_update(False)
        self.assertEqual(pd.read_csv(self.path).Date.tolist(), DATES)
        self.assertEqual(pd.read_csv(self.ag).Date.tolist(), DATES)


if __name__ == "__main__":
    unittest.main()
