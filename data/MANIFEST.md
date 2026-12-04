# Data manifest

Data files are not committed. Each shard is little-endian uint16 GPT-2 BPE tokens; every
document starts with token 50256. `scripts/prepare_data.py` writes this table, and
`scripts/prepare_data.py --verify` checks the files on disk against it.

Source: not yet prepared.

| Shard | Split | Tokens | Bytes | SHA-256 |
|---|---|---|---|---|
