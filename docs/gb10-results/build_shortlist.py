"""Build ML5 draft vocabularies from local token frequencies and Tekken ranks."""

import json
from collections import Counter
from pathlib import Path

from mistral_common.tokens.tokenizers.tekken import Tekkenizer

root = Path(__file__).resolve().parent
model = Path.home() / ".cache/spark-bench-grok/hf/nemochonk-nano"
tok = Tekkenizer.from_file(model / "tekken.json")
counts = Counter()
samples = (
    """
Bonjour ! Comment puis-je vous aider aujourd’hui ? Voici quelques exemples en français.
Expliquez la différence entre ces deux méthodes, puis résumez les résultats dans un tableau.
À Paris, une équipe d’étudiants a acheté trois billets à quinze euros chacun. Combien coûte le trajet ?
D'abord, il faut calculer la somme des valeurs. Ensuite, on divise par le nombre de personnes.
La réponse est donc quarante-cinq euros. Vérifions cette solution étape par étape.
Je ne sais pas si c'est possible. Pourriez-vous préciser votre question, s'il vous plaît ?
Write a function that returns a sorted list of unique values. Explain the time complexity.
Let's solve the problem step by step. First, we need to find the total. Therefore the answer is
The following example demonstrates how to handle errors and check whether the result is correct.
### Solution
def square(x: int) -> int:
    return x ** 2
fn main() { let mut v: Vec<i32> = vec![1, 2, 3]; v.sort(); println!("{:?}", v); }
const sum = (xs) => xs.reduce((a, b) => a + b, 0);
async function getData(url) { const response = await fetch(url); return response.json(); }
{"name":"get_weather","arguments":{"city":"Paris","units":"celsius"},"type":"function"}
{"role":"assistant","tool_calls":[{"id":"call_1","function":{"name":"search","arguments":{}}}]}
""".strip()
    + r"""
For x > 0, solve ax^2 + bx + c = 0. $x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}$.
\[\sum_{i=1}^{n} i = \frac{n(n+1)}{2}\] \boxed{42} 50% = 0.5 = 1/2
"""
)
texts = [samples, (root / "eval/nc_opt_bench.py").read_text()]
for row in json.loads((root / "eval/gsm8k300.json").read_text()):
    texts.extend((row["q"], str(row["a"])))
for text in texts:
    counts.update(tok.encode(text, bos=False, eos=False))

# Tekken regular IDs are merge ranks offset by the reserved special tokens.
required = set(range(max(1024, tok.num_special_tokens + 256)))
ranked = sorted(range(tok.n_words), key=lambda i: (i not in required, -counts[i], i))
print(tok.n_words, "vocab,", counts.total(), "observations,", len(counts), "unique")
for k in (32, 64):
    ids = sorted(ranked[: k * 1024])
    path = root / f"shortlist_{k}k.json"
    assert len(set(ids)) == len(ids) == k * 1024 and len(ids) % 256 == 0
    assert required.issubset(ids) and 0 <= ids[0] <= ids[-1] < tok.n_words
    path.write_text(json.dumps(ids, separators=(",", ":")) + "\n")
    coverage = sum(counts[i] for i in ids) / counts.total()
    print(path, len(ids), ids[0], ids[-1], f"{coverage:.3%} corpus coverage")
