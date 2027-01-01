"""Build ambiguity corpora for ellipsoid: one line per text, as  item <tab> sense <tab> text.

Sense 0 is a vague query that fits every sense of its item. Senses 1, 2, ... are passages that fit only one.

  python3 make_pairs.py wikipedia wiki20k.tsv --items 20000         articles that share a name (downloads 11.6 GB once)
  python3 make_pairs.py synthetic coupled.tsv                       each query could mean any of 2 to 5 unrelated things
  python3 make_pairs.py synthetic independent.tsv --independent     each query leaves one or two attributes open
"""
import argparse, asyncio, random, re
from collections import defaultdict
from itertools import product
from pathlib import Path

SHARDS, WORDS = 41, 45  # passages of about 45 words fill most of a 64-token context


def write(path, rows):
    rows = list(rows)
    Path(path).write_text("".join(f"{item}\t{sense}\t{text}\n" for item, sense, text in rows), encoding="utf-8")
    queries = sum(sense == 0 for _, sense, _ in rows)
    senses = len({(item, sense) for item, sense, _ in rows if sense})
    print(f"{path}: {queries} queries, {senses} senses, {len(rows) - queries} passages")


# ── Wikipedia ──

async def download(folder):
    import aiohttp
    from yarl import URL
    base = URL("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en")
    folder.mkdir(exist_ok=True)
    gate = asyncio.Semaphore(4)

    async def fetch(session, name):
        target, partial = folder / name, folder / f"{name}.part"
        if target.exists():
            return target
        async with gate, session.get(base / name) as response:
            with partial.open("wb") as out:
                async for chunk in response.content.iter_chunked(1 << 20):
                    out.write(chunk)
        print("downloaded", name, flush=True)
        return partial.rename(target)

    async with aiohttp.ClientSession(trust_env=True, raise_for_status=True, timeout=aiohttp.ClientTimeout(total=None)) as session:
        return await asyncio.gather(*(fetch(session, f"train-{i:05}-of-{SHARDS:05}.parquet") for i in range(SHARDS)))


def passages(text, name, limit):
    """Cut an article into passages and mask its name, so a passage can only be matched by what it is about."""
    masked = re.compile("|".join(rf"\b{re.escape(w)}\b" for w in [name, *name.split()] if len(w) > 3) or r"(?!)", re.I)
    out = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        for i in range(0, len(words) - WORDS // 2, WORDS):
            out.append(re.sub(r"\bit(\W+it)+\b", "it", masked.sub("it", " ".join(words[i:i + WORDS]))))
            if len(out) == limit:
                return out
    return out


def wikipedia(args):
    import pyarrow.parquet as parquet
    files = asyncio.run(download(Path("wikipedia")))
    parts = re.compile(r"(.+?) \(([^()]+)\)")
    name_of = lambda title: m[1] if (m := parts.fullmatch(title)) else title

    groups = defaultdict(list)
    for file in files:
        for title in parquet.read_table(file, columns=["title"])["title"].to_pylist():
            groups[name_of(title)].append(title)
    names = {n for n, titles in groups.items() if len(titles) > 1 and re.search(r"[A-Za-z]{3}", n)}
    print(f"{len(names)} names are shared by several articles", flush=True)

    found = defaultdict(list)
    for file in files:
        for batch in parquet.ParquetFile(file).iter_batches(4096, columns=["title", "text"]):
            for title, text in zip(batch["title"].to_pylist(), batch["text"].to_pylist()):
                if (name := name_of(title)) in names and "(disambiguation)" not in title and not re.search(r"\b(may|can|could) (also )?refer to\b", text[:300]):
                    if len(p := passages(text, name, args.passages)) == args.passages:
                        found[name].append(p)

    rng = random.Random(args.seed)
    items = sorted(n for n, senses in found.items() if len(senses) >= 2)
    print(f"{len(items)} of them have at least two articles long enough to use")
    for item, name in enumerate(rng.sample(items, min(args.items, len(items)))):
        yield item, 0, name
        for sense, texts in enumerate(rng.sample(found[name], min(args.senses, len(found[name]))), 1):
            for text in texts:
                yield item, sense, text


# ── Synthetic controls, where the right answer is known ──

def synthetic(args):
    rng = random.Random(args.seed)
    syllables = ["".join(s) for s in product("bdfgklmnprstvz", "aeiou")]
    vocabulary = ["".join(s) for s in product(syllables, repeat=2)]  # short enough for BPE to make each word one token
    rng.shuffle(vocabulary)
    take = lambda n: [vocabulary.pop() for _ in range(n)]
    say = lambda pools: " ".join(rng.sample([rng.choice(p) for p in pools], len(pools)))

    if args.independent:  # a meaning is 20 yes/no attributes; a query leaves one or two out, and every combination is possible
        pools = [[take(8), take(8)] for _ in range(20)]
        for item in range(args.items):
            base = [rng.randrange(2) for _ in pools]
            hidden = rng.sample(range(20), rng.choice([1, 2]))
            yield item, 0, say([pools[a][v] for a, v in enumerate(base) if a not in hidden])
            for sense, option in enumerate(product(range(2), repeat=len(hidden)), 1):
                meaning = {**dict(enumerate(base)), **dict(zip(hidden, option))}
                for _ in range(args.passages):
                    yield item, sense, say([pools[a][v] for a, v in meaning.items()])
    else:  # a meaning is its own random set of 8 words; a query is a word that could stand for 2 to 5 unrelated meanings
        common = take(1500)
        for item, word in enumerate(take(min(args.items, len(vocabulary)))):
            yield item, 0, f"{word} {word}"
            for sense in range(1, rng.randint(2, args.senses) + 1):
                topic = rng.sample(common, 8)
                for _ in range(args.passages):
                    yield item, sense, " ".join(rng.sample(topic, 6))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("source", choices=["wikipedia", "synthetic"])
parser.add_argument("output")
parser.add_argument("--items", type=int, default=4000)
parser.add_argument("--senses", type=int, default=5, help="most senses to keep per item")
parser.add_argument("--passages", type=int, default=6, help="passages per sense; ellipsoid holds out the last one")
parser.add_argument("--independent", action="store_true")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
write(args.output, (wikipedia if args.source == "wikipedia" else synthetic)(args))
