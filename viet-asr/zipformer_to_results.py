"""Chuyển recogs-*.txt của icefall sang results/<name>.hyp.tsv (lowercase) để chấm chung với rescore.py.

  python zipformer_to_results.py <recogs.txt> <name> [--params-M 68.6] [--split test]
"""
import argparse, ast, json, re
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("recogs"); p.add_argument("name")
p.add_argument("--params-M", type=float, default=68.6); p.add_argument("--split", default="test")
a = p.parse_args()
refs, hyps = {}, {}
for line in open(a.recogs):
    m = re.match(r"(\S+):\t(ref|hyp)=(.*)$", line.rstrip("\n"))
    if m:
        (refs if m.group(2) == "ref" else hyps)[m.group(1)] = " ".join(ast.literal_eval(m.group(3))).lower()
gold = {f"openvi-{json.loads(l)['idx']}": json.loads(l)["text"]
        for l in open(Path(__file__).parent / "splits" / f"{a.split}.jsonl")}
out = Path(__file__).parent / "results"
with open(out / f"{a.name}.hyp.tsv", "w") as f:
    f.write("id\tref\thyp\n")
    for cid in sorted(hyps, key=lambda c: int(c.split("-")[1])):
        f.write(f"{cid.split('-')[1]}\t{gold[cid]}\t{hyps[cid]}\n")
json.dump({"name": a.name, "model": "zipformer", "split": a.split, "params_M": a.params_M},
          open(out / f"{a.name}.json", "w"))
print(a.name, len(hyps), "utts; missing:", len(set(gold) - set(hyps)))
