"""Download AG News and WikiText-2 and write them as plain text, one passage per blank-line separated block."""
import asyncio, csv, html, io, re
from pathlib import Path

import aiohttp
from yarl import URL

GITHUB = URL("https://raw.githubusercontent.com")
NEWS = GITHUB / "mhjabreel/CharCnn_Keras/master/data/ag_news_csv"
WIKI = GITHUB / "pytorch/examples/main/word_language_model/data/wikitext-2"
SOURCES = {"news_train": NEWS / "train.csv", "news_test": NEWS / "test.csv",
           "wiki_train": WIKI / "train.txt", "wiki_valid": WIKI / "valid.txt", "wiki_test": WIKI / "test.txt"}
WIKI_FIXES = [(r" @(.)@ ", r"\1"), ("<unk>", ""), (r" ([,.;:!?)%])", r"\1"), (r"\( ", "("), (" 's", "'s"), (r"\s+", " ")]


def news(text):
    for _, title, body in csv.reader(io.StringIO(text)):
        yield re.sub(r"<[^>]+>|\s+", " ", html.unescape(html.unescape(f"{title}. {body}")).replace("\\", " ")).strip()


def wiki(text):
    for line in text.split("\n"):
        if len(line) >= 80 and not line.startswith(" ="):
            for pattern, replacement in WIKI_FIXES:
                line = re.sub(pattern, replacement, line)
            yield line.strip()


def write(name, *passages):
    blocks = [p for group in passages for p in group]
    Path(name).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"{name}: {len(blocks)} passages")


async def main():
    async with aiohttp.ClientSession(trust_env=True, raise_for_status=True) as session:
        async def fetch(url):
            async with session.get(url) as response:
                return await response.text(encoding="utf-8")
        raw = dict(zip(SOURCES, await asyncio.gather(*map(fetch, SOURCES.values()))))
    write("train.txt", news(raw["news_train"]), wiki(raw["wiki_train"]))
    write("heldout_news.txt", news(raw["news_test"]))
    write("heldout_wiki.txt", wiki(raw["wiki_test"]), wiki(raw["wiki_valid"]))


asyncio.run(main())
