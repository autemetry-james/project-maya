"""tools/answer_check.py - 40 questions with checkable answers, asked of a running Maya: does a change to the prompt path
(chunking, kernels) cost right answers?  32 short ones, and 8 about details buried in a long prompt, each prompt
different from its first line on so none of it is reused.  Greedy, thinking off.

    python tools/answer_check.py http://127.0.0.1:8080 control.json
    python tools/answer_check.py --compare control.json changed.json      # exit 1: more than one fewer right
"""
from __future__ import annotations

import json
import random
import re
import sys
import urllib.request

SHORT = [
    ("What is 17 * 23?", "391"), ("What is 144 / 12 + 7?", "19"), ("What is 2 to the power of 13?", "8192"),
    ("What is 15% of 240?", "36"), ("What is the remainder when 100 is divided by 7?", "2"),
    ("What is the sum of the integers from 1 to 50?", "1275"), ("How many minutes are there in 3.5 hours?", "210"),
    ("A train travels 180 km in 2.5 hours. What is its average speed in km/h?", "72"),
    ("If x + 9 = 4x - 6, what is x?", "5"), ("What is the greatest common divisor of 84 and 126?", "42"),
    ("What is the next prime number after 89?", "97"), ("Convert the binary number 101101 to decimal.", "45"),
    ("Convert the decimal number 255 to hexadecimal.", "FF"), ("How many degrees are in the interior angles of a hexagon in total?", "720"),
    ("What is the capital of Australia?", "Canberra"), ("What is the capital of Canada?", "Ottawa"),
    ("Which planet is closest to the Sun?", "Mercury"), ("What is the chemical symbol for potassium?", "K"),
    ("What is the atomic number of carbon?", "6"), ("In which year did the first human land on the Moon?", "1969"),
    ("Who wrote the play 'Hamlet'?", "Shakespeare"), ("What is the longest side of a right triangle called?", "hypotenuse"),
    ("What is the square root of 1764?", "42"), ("Which gas do plants mainly absorb for photosynthesis?", "carbon dioxide|CO2"),
    ("Spell the word 'stressed' backwards.", "desserts"), ("How many letters are in the word 'keyboard'?", "8"),
    ("What does this Python expression give: len([x for x in range(20) if x % 3 == 0])", "7"),
    ("What does this Python expression give: 'abcdef'[1:4]", "bcd"), ("What does this Python expression give: sum(range(5)) * 2", "20"),
    ("Anna is older than Ben. Ben is older than Carl. Who is the youngest?", "Carl"),
    ("If today is Wednesday, what day of the week is it in 10 days?", "Saturday"),
    ("Translate the French word 'pomme' to English.", "apple"),
]
LONG = 8


def long_question(k: int) -> tuple[str, str]:
    """A register of 260 made-up storerooms (about 8K tokens) and a question about one of them."""
    r = random.Random(1000 + k)
    goods = ["copper wire", "glass jars", "wool blankets", "oak planks", "brass valves", "paper rolls", "clay tiles", "steel bolts"]
    towns = ["Arden", "Belmar", "Corvin", "Dunmore", "Eastley", "Farrow", "Glenby", "Hartwell"]
    rooms = r.sample(range(1000, 9999), 260)
    rows = [(n, r.choice(goods), r.randint(100, 999), r.choice(towns)) for n in rooms]
    n, _, count, _ = rows[[20, 60, 95, 130, 165, 200, 235, 255][k]]
    text = "\n".join(f"Storeroom {a} holds {c} units of {b} and is run from {t}." for a, b, c, t in rows)
    return f"Register {r.randint(10**6, 10**7)}.\n{text}\n\nHow many units does storeroom {n} hold?", str(count)


def right(answer: str, want: str) -> bool:
    last = re.sub(r"(?<=\d),(?=\d{3})", "", answer)
    return re.search(rf"(?<![\w.])(?:{want})(?![\w]|\.\d)", last, 0 if want == "K" else re.I) is not None


def ask(base: str, q: str) -> str:
    body = {"model": "maya", "temperature": 0, "max_tokens": 64, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": q + "\nReply with only the answer."}]}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


def main(argv: list[str]) -> int:
    if argv[:1] == ["--compare"] and len(argv) == 3:
        a, b = (json.loads(open(p, encoding="utf-8").read()) for p in argv[1:])
        for x, y in zip(a, b):
            if x["right"] != y["right"]:
                print(f"{'lost' if x['right'] else 'won'}: {x['q'][-90:]!r} want {x['want']} - {x['a']!r} -> {y['a']!r}")
        ra, rb = (sum(x["right"] for x in s) for s in (a, b))
        print(f"right: {ra} -> {rb} of {len(a)}; answers worded the same: {sum(x['a'] == y['a'] for x, y in zip(a, b))}")
        return 1 if rb < ra - 1 else 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = []
    for q, want in SHORT + [long_question(k) for k in range(LONG)]:
        got = ask(argv[0], q).strip()
        out.append({"q": q[-200:], "want": want, "a": got, "right": right(got, want)})
    with open(argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"right: {sum(x['right'] for x in out)} of {len(out)} ({sum(x['right'] for x in out[-LONG:])} of {LONG} long)")
    for x in out:
        if not x["right"]:
            print(f"  wrong: {x['q'][-90:]!r} want {x['want']}, got {x['a'][:80]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
