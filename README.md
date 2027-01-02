# ellipsoid: text in, oriented Gaussian out

Probabilistic text embeddings from scratch in C++23, with the logs behind the results. Snapshot of 2027-01-01.

**The corpora and trained models are not in this repository**, because they are too large for git. `check` works straight away; the two `eval` commands below need files you have to [rebuild](#rebuilding-the-corpora-and-models) first.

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
| `corpora/` (not in git) | Training and held-out text, both synthetic controls, and Wikipedia sets of 4,000, 20,000 and 80,104 names |
| `models/` (not in git) | `model.bin` (news and WikiText, 2 layers), `lexical.bin` (same, 0 layers), `k.wiki20k.v32k.bin` (the best on ambiguous names: diagonal, 0 layers, 32,768-token vocabulary), `k.wiki20k.0.bin` and `k.wiki80k.0.48000.bin` (diagonal, 0 layers), `k.wiki20k.1.12000.bin` (diagonal, 1 layer), and a search index for `model.bin` |
| `models/ablations/` (not in git) | `r.<corpus>.<ellipsoid, diagonal or point>.<seed>.bin` are the head-to-head runs; the rest are earlier experiments |
| `logs/` | Output of every long run |
| `tests/` | Tokenizer and math checks, and the fake API used to test `haiku_pairs.py` |

Models load only in a build with the same number of axes: `diagonal` runs need `-DAXES=0`. `point` runs need `src/experiments/point.cpp` with `-DAXES=0`. Of the earlier experiments, `abl1`, `abl2`, `f1` and `f2` need `exp.cpp` with the environment variable `ABL=1` or `ABL=2`.

## Rebuilding the corpora and models

The scripts need Python 3 with `aiohttp` and `yarl`, plus `pyarrow` for the Wikipedia sets. They write to the current folder, so run them from `corpora/`:

    mkdir -p corpora models
    cd corpora
    python3 ../src/get_corpus.py                                                  # train.txt, heldout_news.txt, heldout_wiki.txt
    python3 ../src/make_pairs.py synthetic coupled.tsv
    python3 ../src/make_pairs.py synthetic independent.tsv --independent
    python3 ../src/make_pairs.py wikipedia wiki.tsv                               # 4,000 names
    python3 ../src/make_pairs.py wikipedia wiki20k.tsv --items 20000
    python3 ../src/make_pairs.py wikipedia wiki80k.tsv --items 80104

The first `wikipedia` command downloads 11.6 GB into `corpora/wikipedia/`, and the other two reuse it.

How closely this matches the files behind the logs:

- `coupled.tsv` and `independent.tsv` come out byte for byte the same.
- `heldout_news.txt` has the same passages.
- `train.txt` and `heldout_wiki.txt` come out 12 and 3 passages short, out of 135,570 and 3,528. The missing ones are very short lines. `eval` on `heldout_wiki.txt` then samples different passages, so its numbers move a little.
- The Wikipedia sets have not been rebuilt and compared. Those commands are inferred from the script's options and the size of each set.

Then train the two models used at the top, from `src/`:

    ./ellipsoid train ../corpora/train.txt ../models/model.bin
    ./diagonal train ../corpora/wiki20k.tsv ../models/k.wiki20k.v32k.bin --layers 0 --vocab 32768 --steps 12000

A retrained model may not match the original exactly. The scripts in `src/experiments/` and the files in `logs/` show how the other models were trained.

## License

The code is under the [MIT license](LICENSE). That does not cover the corpora: Wikipedia text is CC BY-SA, and AG News and WikiText-2 have their own terms.
