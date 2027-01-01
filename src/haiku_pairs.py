"""Have Claude Haiku 5.5 write extra training passages for a corpus from make_pairs.py, through the half-price Batch API.

  export ANTHROPIC_API_KEY=...
  python3 haiku_pairs.py wiki20k.tsv trial.tsv --items 50        a few cents at most; read the result before scaling up
  python3 haiku_pairs.py wiki20k.tsv wiki20k_haiku.tsv --items 20000

Shows an estimate and asks before spending. Batch ids are saved next to the output, so if you stop it, run the same
command again to collect the results without paying twice.
"""
import argparse, asyncio, json, os, re
from collections import defaultdict
from pathlib import Path

import aiohttp
from yarl import URL

MODEL, INPUT_PRICE, OUTPUT_PRICE = "claude-haiku-5-5", 0.05, 0.25  # dollars per million tokens, batch rates on 2027-01-01
PER_BATCH, SHOWN = 50_000, 2
API = URL(os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")) / "v1/messages/batches"

PROMPT = """Several different things share the name "{name}". For each numbered one, write {count} new passages of 30 to 45 words.

- Use only facts stated in its source text. Do not add facts from memory.
- Give each passage a different angle and different wording from the source and from the other passages.
- Call the subject "it", "he", "she" or "they". Never write the name or any part of it.
- Each passage must stand alone and fit only that one thing.

{sources}"""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["things"],
    "properties": {"things": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["number", "passages"],
        "properties": {"number": {"type": "integer"}, "passages": {"type": "array", "items": {"type": "string"}}}}}},
}


def load(path):
    items = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        item, sense, text = line.split("\t", 2)
        items[item][int(sense)].append(text)
    return items


def request(item, senses, count):
    # ellipsoid holds out the last passage of each sense, so Haiku must never see it
    sources = "\n\n".join(f"{n}. " + "\n".join(texts[:-1][:SHOWN]) for n, texts in sorted(senses.items()) if n)
    return {"custom_id": f"item-{item}", "params": {
        "model": MODEL, "max_tokens": 8000,
        "messages": [{"role": "user", "content": PROMPT.format(name=senses[0][0], count=count, sources=sources)}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}}}


async def call(session, method, url, **kwargs):
    async with session.request(method, url, **kwargs) as response:
        if response.status >= 400:
            raise SystemExit(f"API error {response.status}: {(await response.text())[:500]}")
        return await response.json()


async def submit(session, requests, state):
    ids = []
    for i in range(0, len(requests), PER_BATCH):
        ids.append((await call(session, "POST", API, json={"requests": requests[i:i + PER_BATCH]}))["id"])
        state.write_text(json.dumps(ids))  # after every batch, so an interrupted run never loses a paid one
        print("submitted", ids[-1])
    return ids


async def results(session, batch_id):
    while (batch := await call(session, "GET", API / batch_id))["processing_status"] != "ended":
        print(batch_id, batch["processing_status"], batch["request_counts"], flush=True)
        await asyncio.sleep(args.poll)
    if URL(batch["results_url"]).host != API.host:
        raise SystemExit("the results are on an unexpected host; not sending your key there")
    async with session.get(URL(batch["results_url"]), raise_for_status=True) as response:
        return [json.loads(line) for line in (await response.text(encoding="utf-8")).splitlines() if line.strip()]


def mask(text, name):
    names = [re.escape(w) for w in [name, *name.split()] if len(w) > 3]  # the full name first
    text = re.sub(rf"\b({'|'.join(names)})\b", "it", text, flags=re.I) if names else text
    return " ".join(text.split())


async def main():
    items = load(args.corpus)
    chosen = list(items)[:args.items]
    state = Path(f"{args.output}.batches.json")
    headers = {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2026-10-21"}
    if not headers["x-api-key"]:
        raise SystemExit("set ANTHROPIC_API_KEY first")

    async with aiohttp.ClientSession(headers=headers, trust_env=True, timeout=aiohttp.ClientTimeout(total=None)) as session:
        if state.exists():
            ids = json.loads(state.read_text())
            print("collecting batches already paid for:", *ids)
        else:
            requests = [request(i, items[i], args.count) for i in chosen]
            senses = sum(len(items[i]) - 1 for i in chosen)
            into = sum(len(json.dumps(r["params"])) for r in requests) / 3e6
            out = senses * args.count * 75 / 1e6
            print(f"{len(requests)} items, {senses} senses, {senses * args.count} new passages")
            print(f"about {into:.2f}M input and {out:.2f}M output tokens: ${into * INPUT_PRICE + out * OUTPUT_PRICE:.2f}, plus any thinking tokens")
            if input("Send it? [y/N] ").strip().lower() != "y":
                return
            ids = await submit(session, requests, state)
        answers = [line for batch_id in ids for line in await results(session, batch_id)]

    written, failed, used_in, used_out = 0, 0, 0, 0
    for answer in answers:
        item, result = answer["custom_id"].removeprefix("item-"), answer["result"]
        if result["type"] != "succeeded":
            failed += 1
            continue
        message = result["message"]
        used_in += message["usage"]["input_tokens"]
        used_out += message["usage"]["output_tokens"]
        text = "".join(block["text"] for block in message["content"] if block["type"] == "text")
        if message["stop_reason"] != "end_turn":
            failed += 1
            continue
        senses = items[item]
        for thing in json.loads(text)["things"]:
            if thing["number"] >= 1 and thing["number"] in senses:
                new = [p for p in (mask(t, senses[0][0]) for t in thing["passages"]) if len(p.split()) >= 15]
                senses[thing["number"]][:0] = new  # in front, so the held-out passage stays last and stays real
                written += len(new)

    with open(args.output, "w", encoding="utf-8") as out:
        for item in chosen:
            for sense, texts in sorted(items[item].items()):
                out.writelines(f"{item}\t{sense}\t{text}\n" for text in texts)
    cost = (used_in * INPUT_PRICE + used_out * OUTPUT_PRICE) / 1e6
    print(f"{args.output}: {written} new passages, {failed} failed requests, {used_in} input and {used_out} output tokens, ${cost:.2f}")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("corpus")
parser.add_argument("output")
parser.add_argument("--items", type=int, default=50)
parser.add_argument("--count", type=int, default=3, help="new passages per sense")
parser.add_argument("--poll", type=float, default=60, help="seconds between status checks")
args = parser.parse_args()
asyncio.run(main())
