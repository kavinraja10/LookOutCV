# LookOutCV

Monitoring for computer vision models that runs on the device itself. No server, no account, no network calls.

A camera on a loading dock collects a film of dust on its lens. The detector keeps running. Nothing crashes and nothing is logged as an error. Confidence just slides from 0.9 to 0.6 over a few weeks, and nobody notices until someone asks why the counts look wrong.

LookOutCV is a small Python library you call next to your inference code. For every prediction it records what the model said, how sure it was, and a few numbers about the frame itself, like sharpness and brightness. Those go into Parquet files on local disk, and you can check them for drift on the same device, without shipping images anywhere.

```python
from look_out_cv import ClassificationLogger, CVMetrics, DriftDetector

logger = ClassificationLogger(
    "dock_cam",
    enabled_metrics=[CVMetrics.BLUR, CVMetrics.BRIGHTNESS],
    buffer_size=50,
)

for frame_id, frame in camera:
    label, conf = model(frame)
    logger.log_prediction(image=frame, image_name=frame_id, pred_class=label, confidence=conf)
logger.flush()

print(DriftDetector("dock_cam").detect())
```

Here's what [examples/dusty_lens.py](examples/dusty_lens.py) prints for 400 simulated frames, where dust starts building up on the lens halfway through (the confidence values are simulated too):

```text
=== Drift Report ===
[DRIFT] confidence | PSI stat=16.3540 (threshold=0.2)
[DRIFT] blur | PSI stat=15.0566 (threshold=0.2)
[OK] brightness | PSI stat=0.0991 (threshold=0.2)

Drift detected in: ['confidence', 'blur']
```

![Simulated lens dust: blur and model confidence fall after frame 200 while brightness stays flat](docs/dusty_lens.png)

Confidence dropped and the frames got softer at the same time, while brightness stayed put. That points at the lens rather than the lighting, and it's the kind of hint you only get when you keep image statistics next to the predictions.

## Install

It isn't on PyPI yet, so install it from GitHub:

```bash
pip install git+https://github.com/kavinraja10/LookOutCV.git
```

You need Python 3.9 or newer. The dependencies are numpy, pandas, pyarrow and Pillow. OpenCV, PyTorch and TensorFlow aren't needed. If you plan to use the KS drift test, also install SciPy. Without it the KS test can't compute a p-value, so it never reports drift.

## What gets recorded

Every row has a millisecond timestamp (`ts`), a random `row_id` and a `device_id` (the hostname unless you pass one), followed by the fields of the logger you picked:

| Logger | Fields you pass |
|---|---|
| `ClassificationLogger` | `image_name`, `pred_class`, `confidence` |
| `DetectionLogger` | the same, plus `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2` and an optional `num_boxes` |
| `DataCollectionLogger` | `image_name` only, for profiling a dataset with no model involved |

On top of that come the image metrics you enabled. `image` can be a file path, a numpy array or a PIL image. The image itself is never stored.

| Metric | What it is |
|---|---|
| `BLUR` | Variance of the Laplacian. Higher is sharper, so a falling value means the picture is getting soft. |
| `BRIGHTNESS` | Mean pixel value. |
| `CONTRAST` | Standard deviation of the pixel values. |
| `ORIENTATION` | 0 for portrait, 1 for landscape, 0.5 for square. |

Rows are buffered in memory and written every `buffer_size` predictions. The default is 1, which writes a file per prediction. That's safe, but on an SD card you want something like 50 to 500. Call `flush()` before your process exits, or use the logger as a context manager, which flushes on exit.

## On disk

```text
lookout_cv_logs/
    dock_cam/
        1794077644951_8812_0.parquet
        1794077645513_8812_1.parquet
        archive/
```

Each flush writes one new file named `<ms timestamp>_<pid>_<sequence>.parquet`. The data goes to a `.tmp` file first and is renamed into place, so a power cut in the middle of a write can't corrupt the files that are already there. The logger never touches a file again after writing it. Files are only merged, moved or removed by commands you run yourself: compaction, retention and `export --prune-after-ack`.

It's all plain Parquet, so any tool that reads Parquet can open it. Point the tool at `*.parquet` inside the model folder rather than at the folder itself. Otherwise you'll also pick up `archive/` and any `.tmp` file left behind by a crash.

```python
import glob
import pandas as pd

df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("lookout_cv_logs/dock_cam/*.parquet")))
```

In DuckDB, that's `SELECT * FROM 'lookout_cv_logs/dock_cam/*.parquet'`.

## Reading the logs

### Rollups

Summary stats over the last N rows, or the last stretch of time:

```python
from look_out_cv import MetricsRollup

print(MetricsRollup("dock_cam", window_size=100).summary())
MetricsRollup("dock_cam", last="24h").compute()      # DataFrame, one column per metric
MetricsRollup("dock_cam", window_size=100).compute_rolling(step=10)
```

```text
MetricsRollup - model='dock_cam', window=100
      confidence        blur  brightness
mean    0.673683  193.046722  112.242607
std     0.046834   35.061031    9.651868
min     0.573832  133.452515   95.794708
max     0.781172  270.679718  129.447006
```

### Drift

`DriftDetector` compares an older slice of the log (the reference) with a newer one (current), column by column:

```python
from look_out_cv import DriftDetector, DriftTest

report = DriftDetector("dock_cam", test=DriftTest.KS).detect()
report.has_drift          # True
report.drifted_columns    # ['confidence', 'blur']
report.to_dataframe()
```

| Test | Flags drift when | Default threshold |
|---|---|---|
| `PSI` | the population stability index is above the threshold | 0.2 |
| `KS` | the Kolmogorov-Smirnov p-value is below the threshold | 0.05 |
| `Z_MEAN` | the shift in the mean, as a z-score, is above the threshold | 3.0 |

By default the first half of the log is the reference and the second half is current. You can set `reference_window` and `current_window` as row counts, or `current_window_time="24h"` to compare the last day against everything before it. Pass `columns=[...]` to watch only some columns, or call `detect_all()` to run all three tests.

### Everything at once

`DataInsightsCalculator("dock_cam").print_insights()` prints summary statistics, rows that are IQR outliers, and a correlation matrix of the metrics.

## Keeping the disk under control

Edge devices run out of space, and nothing here grows forever unless you let it:

```python
from look_out_cv import DataRetentionManager, RetentionPolicy

DataRetentionManager(
    "dock_cam",
    max_rows=50_000,
    max_bytes=200 * 1024 * 1024,
    policy=RetentionPolicy.ARCHIVE_AND_TRIM,   # or KEEP_LATEST to delete
).apply()
```

Retention removes the oldest whole files, using the row counts stored in the Parquet footers, so it never has to read the data. Because it can't split a file, you may end up with a little under `max_rows`. After a compaction the oldest file can be very large, and retention may remove far more than that (see Limitations). `ARCHIVE_AND_TRIM` moves files into `archive/`, which rollups, drift detection and the export skip. Copy it off the device when you get the chance, then call `purge_archive()`.

Lots of small files make reading slow, so merge the old ones every now and then:

```bash
lookoutcv compact dock_cam
```

## Getting data off the device

```bash
lookoutcv inspect dock_cam
lookoutcv export dock_cam --to sqlite:///fleet.db
lookoutcv export dock_cam --to jsonl > dock_cam.jsonl
```

```text
model=dock_cam segments=8 rows=400 min_ts=1794077644951 max_ts=1794077649465 bytes=43549
```

Exports are incremental. Each destination keeps its own cursor, so running the same command again only sends files it hasn't sent before. In SQLite, `(device_id, row_id)` is the primary key, so rows sent twice are ignored. JSONL has no such check, so if a file is sent again after a compaction, you'll see its rows twice. Add `--prune-after-ack` to move each file into `archive/` once it has been sent.

## Design notes

A few decisions that shaped the code:

- You can't append to a Parquet file in place. Adding rows means rewriting the whole file, and a power cut during the rewrite loses all of it. Writing one new file per flush means the worst case is losing only the rows that hadn't been flushed yet.
- Retention deletes whole files instead of trimming rows. Deleting a file is cheap and atomic. Rewriting one to drop exactly N rows isn't, and it wears out flash storage.
- Blur is a 3x3 convolution, which is easy enough in NumPy. Doing it there keeps OpenCV, a big dependency, out of the requirements.
- A row is identified by `row_id` plus `device_id`. Compaction uses it to drop rows that appear twice, and the SQLite export uses it as the primary key, so rows from many devices can land in one table without clashing.

## Limitations

This is version 0.2, and the API may still change. Known gaps:

- Drift compares two slices of the same log, so the reference keeps moving and retention eventually deletes it. Slow drift that shows up in both halves can slip through. A frozen baseline you fit once and ship with the model is the next big item.
- Analysis loads the model's whole live log into memory. On a small board, keep retention switched on.
- `DetectionLogger` writes one row per box, so the image metrics get computed again for every box in a frame.
- Retention after `compact` can remove far more rows than `max_rows` asks for, because the merged file is deleted as one unit. Until that's fixed, don't combine `compact` with a tight `max_rows` on the same model.

The roadmap is in [to_do.md](to_do.md), and [sample_notebook.ipynb](sample_notebook.ipynb) walks through the loggers, rollups and drift detection.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT, see [LICENSE](LICENSE).
