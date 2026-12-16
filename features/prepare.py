import gzip
import time

import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

t = time.time()
for name in ["test", "train"]:
    with gzip.open(name + ".csv.gz", "rt", encoding="utf8") as f:
        cols = f.readline().strip().replace('"', "").split(",")
    dtype = {
        c: pa.string() if c in ["search_id", "item_id", "title", "query"] else pa.float32()
        for c in cols
    }
    dtype["day"] = pa.int16()
    dtype["location_id"] = pa.int32()
    if name == "train":
        dtype["target"] = pa.int8()
    r = csv.open_csv(
        name + ".csv.gz",
        read_options=csv.ReadOptions(block_size=2**23),
        convert_options=csv.ConvertOptions(column_types=dtype),
        parse_options=csv.ParseOptions(newlines_in_values=True),
    )
    with pq.ParquetWriter(
        name + ".parquet",
        r.schema,
        compression="snappy",
        use_dictionary=["search_id", "query", "category", "day", "location_id"],
    ) as writer:
        for batch in r:
            writer.write_batch(batch)
        print(name, round(time.time() - t, 1), flush=True)
