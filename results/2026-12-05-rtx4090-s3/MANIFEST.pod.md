# Data manifest

Data files are not committed. Each shard is little-endian uint16 GPT-2 BPE tokens; every
document starts with token 50256. `scripts/prepare_data.py` writes this table, and
`scripts/prepare_data.py --verify` checks the files on disk against it.

Source: `HuggingFaceFW/fineweb-edu`, subset `sample-10BT`, split `train`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, streamed in
published order. Tokenizer: tiktoken 0.14.0 `gpt2`. Directory: `data/fineweb_edu`.
Command: `scripts/prepare_data.py --out data/fineweb_edu --total-tokens 2600000000 --shard-tokens 100000000 --val-tokens 10000000 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`

Total: 2,600,000,000 tokens in 27 shards (validation: shard 0, 10,000,000 tokens).

| Shard | Split | Tokens | Bytes | SHA-256 |
|---|---|---|---|---|
| shard_0000.bin | val | 10,000,000 | 20,000,000 | `c32b30b54e5ab55d573d903d11f35a86cb257240ca2ce1496f2e424637bed457` |
| shard_0001.bin | train | 100,000,000 | 200,000,000 | `c17153b591c8b87b54a998d2e2c591e15144070b97fda14104941016dcb853c9` |
| shard_0002.bin | train | 100,000,000 | 200,000,000 | `ff45d5094454bc4a40f53bc2766dfcfa4f4bd53f5962308b17771c16f15ae812` |
| shard_0003.bin | train | 100,000,000 | 200,000,000 | `ccb7c5b7bfb6b3ad9fdc06a1c6e2f65c299d3706e6ae656bacc11ef793174078` |
| shard_0004.bin | train | 100,000,000 | 200,000,000 | `8e44405ce7a6a9d04c85cfa73582d855c2d273a90ba99d216801308828234805` |
| shard_0005.bin | train | 100,000,000 | 200,000,000 | `bae492099fcc4ffaea645731dfe1373ec83dfd1eec9b648744ea1ffaec9448ae` |
| shard_0006.bin | train | 100,000,000 | 200,000,000 | `97dd4acc90de6e8f25a751de2937142b187bb059c6acbe278e2e0ae661f773d7` |
| shard_0007.bin | train | 100,000,000 | 200,000,000 | `8e934429407a4b84de58c1c8da6bc7ea804f8b5b50ddcfa68e1e9f062c99dd14` |
| shard_0008.bin | train | 100,000,000 | 200,000,000 | `c7127a21dea3bf56eb6afb0a3a906a53f36152f704c68745d0f0e3a2fa71c0a9` |
| shard_0009.bin | train | 100,000,000 | 200,000,000 | `2e56b39d91b6bcb8bca433885921872488d467d1f66ea85c9f6135661254e12c` |
| shard_0010.bin | train | 100,000,000 | 200,000,000 | `bf90d03304627454cf910ca607828eba35ba62f91c0ba4940bf496ed4bed487e` |
| shard_0011.bin | train | 100,000,000 | 200,000,000 | `3ebd0a7417ad81c96013aa76084977211898a5937a302f15aaccf01d6b8b280d` |
| shard_0012.bin | train | 100,000,000 | 200,000,000 | `f9123d71e3b4a80422a160c7a3dff22428ba9624a0b8002733b25a5263183612` |
| shard_0013.bin | train | 100,000,000 | 200,000,000 | `70e07b1bce27ef61a68cb61f211e37094fd9d9c0bd1e9777db53795f637324b9` |
| shard_0014.bin | train | 100,000,000 | 200,000,000 | `614e8da2c43bc326e2701be7efe72073356c77b25375bacec63da5640e49622f` |
| shard_0015.bin | train | 100,000,000 | 200,000,000 | `7ac998346637705bed578625035a4483e1746dc7ca84884403f5afcfb66dbc07` |
| shard_0016.bin | train | 100,000,000 | 200,000,000 | `c37364715d2615f5754ae60c0c4bb3cbd245341d0f8c916b4d3f7c6dbdce768b` |
| shard_0017.bin | train | 100,000,000 | 200,000,000 | `32b4563b47bb8a871785633535c97a2362ccd6f2aa848b30da672974874b84ca` |
| shard_0018.bin | train | 100,000,000 | 200,000,000 | `d58b8a244856c3212748c74bc90a3f79ce20b56d8dd0676fb603fc2b8c547142` |
| shard_0019.bin | train | 100,000,000 | 200,000,000 | `8eabb53c101b321cb53cdc0ae8f070189b5b3524afc9bdcaa81270760a251009` |
| shard_0020.bin | train | 100,000,000 | 200,000,000 | `95ae2280dfd2262536dcd0057e70482e38e40ccc05551f19799fabe2f3063a26` |
| shard_0021.bin | train | 100,000,000 | 200,000,000 | `39de40cd61f73ebb78f3a7f4f368f724d3488ee13767010775db5462d5f61549` |
| shard_0022.bin | train | 100,000,000 | 200,000,000 | `b50ab1e080228db28f8780840941975067233a3bafddbdcb01cd67729fb6fed2` |
| shard_0023.bin | train | 100,000,000 | 200,000,000 | `c9dfa290fd9ef89abf37818d745f23a3ddd4656e3d7b95e37e26c1f60e299a2b` |
| shard_0024.bin | train | 100,000,000 | 200,000,000 | `7adba1c040256d9bafd11f1bf0f6efbab196ca59e897bff48a9a220d3762c558` |
| shard_0025.bin | train | 100,000,000 | 200,000,000 | `0c3561982e2b63d96af6707635a4c1c6f2615eec94117bf6684fac4bdba6b689` |
| shard_0026.bin | train | 90,000,000 | 180,000,000 | `8daf3896b3db3bfce71347ff7514d67aa36eafcb4b77f2b29d497ad133c8590a` |
