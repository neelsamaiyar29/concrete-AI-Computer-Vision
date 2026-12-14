# Dataset setup

Download the Concrete Crack Images for Classification archive from [Mendeley Data](https://data.mendeley.com/datasets/5y9wdsg2zt/2). Review the source terms and extract the two real image folders as:

```text
data/raw/no_crack/
data/raw/crack/
```

Do not put fabricated samples here. Then create a deterministic 70/15/15 stratified split:

```bash
python -m src.prepare_data
```

The utility verifies decodable images, records dimensions/formats, and keeps byte-identical copies in the same split. It cannot identify near-duplicates or group patches by original structure because the source patches do not provide source structure metadata. Treat the reported test performance with that limitation in mind. The test partition must remain untouched until final evaluation.
