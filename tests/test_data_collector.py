"""Treasury-only downloads, byte-preserving storage and cache behavior."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.data_collector import collect_treasury


RAW = b"observation_date,DTB3\n1969-12-31,7\n1970-01-01,.\n1970-01-02,8\n"


class TreasuryCollectorTests(unittest.TestCase):
    def test_download_preserves_raw_bytes_and_records_provenance(self):
        with TemporaryDirectory() as directory:
            with patch("src.data_collector.urlopen", return_value=BytesIO(RAW)) as download:
                path = collect_treasury("1969-12-31", "1970-01-03", directory)
            self.assertEqual(path.read_bytes(), RAW)
            self.assertEqual({p.name for p in Path(directory).iterdir()},
                             {"dtb3.csv", "treasury_source.json"})
            url = download.call_args.args[0]
            self.assertIn("id=DTB3", url)
            self.assertIn("coed=1970-01-02", url)
            metadata = json.loads(Path(directory, "treasury_source.json").read_text())
            self.assertEqual(metadata["sha256"], sha256(RAW).hexdigest())
            self.assertEqual(metadata["quote_basis"], "discount basis")

    def test_cache_covers_subsets_and_refresh_downloads(self):
        with TemporaryDirectory() as directory:
            with patch("src.data_collector.urlopen", side_effect=lambda *a, **k: BytesIO(RAW)) as download:
                collect_treasury("1969-12-31", "1970-01-03", directory)
                collect_treasury("1970-01-01", "1970-01-03", directory)
                self.assertEqual(download.call_count, 1)
                collect_treasury("1969-12-31", "1970-01-03", directory, refresh=True)
                self.assertEqual(download.call_count, 2)
                Path(directory, "dtb3.csv").write_bytes(b"corrupted")
                collect_treasury("1969-12-31", "1970-01-03", directory)
                self.assertEqual(download.call_count, 3)
                collect_treasury("1969-12-30", "1970-01-03", directory)
                self.assertEqual(download.call_count, 4)

    def test_bad_dates_fail_before_download(self):
        with patch("src.data_collector.urlopen") as download:
            with self.assertRaises(ValueError):
                collect_treasury("2024-02-01", "2024-01-01")
            download.assert_not_called()

    def test_invalid_quotes_fail_before_saving(self):
        for data in [b"date,DTB3\n1970-01-02,8\n1970-01-02,9\n",
                     b"date,DTB3\n1970-01-02,.\n", b"date,DTB3\n1970-01-02,inf\n"]:
            with self.subTest(data=data), TemporaryDirectory() as directory:
                with patch("src.data_collector.urlopen", return_value=BytesIO(data)):
                    with self.assertRaises(ValueError):
                        collect_treasury(raw_dir=directory)
                self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
