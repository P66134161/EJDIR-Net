# Paired pushbroom patches

The ray_trac dataset pairs each degraded patch with a simulated jitter-free target and a line-by-line jitter vector. All 15 degradation levels at one location share the same target and split.

| Split | Locations | Pairs |
|---|---:|---:|
| train | 4,584 | 68,760 |
| val | 504 | 7,560 |
| test | 1,272 | 19,080 |
| Total | 6,360 | 95,400 |

## Extract the data

Keep the 16 ZIP files together in an `archives/` directory. The archives contain the top-level `ray_trac/` folder. From the code repository root, run the following Python snippet. Allow approximately 28 GB of free space in addition to the archives.

```python
from pathlib import Path
from zipfile import ZipFile

archives = Path("archives")
names = ["stable"] + [f"jitter_{i / 10:.1f}m" for i in range(1, 16)]
for name in names:
    with ZipFile(archives / f"{name}.zip") as archive:
        archive.extractall("dataset")
```

The loader uses `dataset/split.csv` in the code repository. Its columns are `row`, `column` and `split`. A tile is identified by its grid indices. For example, the files for one location at level 1.3 are

```text
dataset/ray_trac/stable/PAN_250_0_stable.tif
dataset/ray_trac/jitter_1.3m/PAN_250_0_jitter.tif
dataset/ray_trac/jitter_1.3m/PAN_250_0_relative.npy
```

TIFF files contain 512 × 512 unsigned 8-bit panchromatic samples. Each NumPy array contains 512 pairs of roll and pitch increments in radians. The network uses a scale factor of 1,500,000 for training. The inference command converts predictions back to radians.

For a single example, extract `jitter_1.3m.zip` and run

```sh
python inference.py --model all --input dataset/ray_trac/jitter_1.3m/PAN_250_0_jitter.tif
```

The full training and split evaluation commands require all 16 archives.
