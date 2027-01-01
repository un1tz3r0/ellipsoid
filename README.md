# ellipsoid: text in, oriented Gaussian out

Probabilistic text embeddings from scratch in C++23, with the corpora, models and logs behind the results. Snapshot of 2027-01-01.

    cd src
    g++-14 -std=c++23 -O3 -march=native -ffast-math -fno-finite-math-only -pthread ellipsoid.cpp -o ellipsoid
    g++-14 -std=c++23 -O3 -march=native -ffast-math -fno-finite-math-only -pthread -DAXES=0 ellipsoid.cpp -o diagonal
    ./ellipsoid check
    ./ellipsoid eval ../corpora/heldout_news.txt ../models/model.bin
    ./diagonal eval ../corpora/wiki20k.tsv ../models/k.wiki20k.v32k.bin

| Folder | Contents |
|---|---|
| `src/` | The program, `make_pairs.py` (Wikipedia and synthetic ambiguity), `haiku_pairs.py` (extra passages through the Claude Batch API, tested only against a mock), `get_corpus.py` (AG News and WikiText-2) |
| `src/experiments/` | Ablation builds, run scripts, benchmarks, TF-IDF baseline, axis-alignment probe, and `ellipsoid_v1.cpp`, the version before labeled data. Scripts contain paths from the original workspace |
| `corpora/` | Training and held-out text, both synthetic controls, and Wikipedia sets of 4,000, 20,000 and 80,104 names |
| `models/` | `model.bin` (news and WikiText, 2 layers), `lexical.bin` (same, 0 layers), `k.wiki20k.v32k.bin` (the best on ambiguous names: diagonal, 0 layers, 32,768-token vocabulary), `k.wiki20k.0.bin` and `k.wiki80k.0.48000.bin` (diagonal, 0 layers), `k.wiki20k.1.12000.bin` (diagonal, 1 layer), and a search index for `model.bin` |
| `models/ablations/` | `r.<corpus>.<ellipsoid, diagonal or point>.<seed>.bin` are the head-to-head runs; the rest are earlier experiments |
| `logs/` | Output of every long run |
| `tests/` | Tokenizer and math checks, and the fake API used to test `haiku_pairs.py` |

Models load only in a build with the same number of axes: `diagonal` runs need `-DAXES=0`. `point` runs need `src/experiments/point.cpp` with `-DAXES=0`. Of the earlier experiments, `abl1`, `abl2`, `f1` and `f2` need `exp.cpp` with the environment variable `ABL=1` or `ABL=2`.

Left out: the 11.6 GB Wikipedia download (`make_pairs.py` fetches it), compiled binaries, and indexes that can be rebuilt.

Wikipedia text is CC BY-SA. AG News and WikiText-2 have their own terms.
