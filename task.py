"""A small RULER-style multi-key retrieval task (synthetic, made for this pilot).

Each prompt hides several "special magic numbers", one per key word, inside filler
text, and asks for the number of one key. Two layouts:

  end   - the question comes after the text (the usual layout).
  start - the question comes before the text, and the prompt ends with a generic
          instruction. The last prompt tokens then say little about which number the
          answer needs, so prompt-side scoring has less to go on.
"""
import random

FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
WORDS = (
    "apple river candle forest window silver garden marble rocket violin harbor pencil "
    "meadow lantern castle copper island blanket falcon mirror orchard pepper saddle "
    "tunnel walnut anchor basket cactus dragon engine feather glacier hammer jungle kettle "
    "ladder magnet needle oyster parrot quartz ribbon shadow thunder umbrella velvet "
    "wizard yogurt zipper bridge cobalt dolphin ember fossil granite helmet igloo jasmine "
    "kayak lemon mango nectar olive pirate quiver raven salmon tiger unicorn vortex"
).split()


def make_example(seed, layout="end", n_keys=24, n_filler=110):
    rng = random.Random(seed)
    keys = rng.sample(WORDS, n_keys)
    nums = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
    target = rng.randrange(n_keys)
    lines = [FILLER] * n_filler
    slots = sorted(rng.sample(range(n_filler), n_keys))
    for j, s in enumerate(slots):
        lines[s] = lines[s] + f"One of the special magic numbers for {keys[j]} is: {nums[j]}. "
    text = "".join(lines)
    question = f"What is the special magic number for {keys[target]} mentioned in the provided text?"
    intro = ("Some special magic numbers are hidden within the following text. "
             "Make sure to memorize it. I will quiz you about the numbers afterwards.")
    if layout == "end":
        user = f"{intro}\n{text}\n{question} Answer with only the number."
    else:
        user = f"{question}\n{intro}\n{text}\nNow answer the question from the very top. Answer with only the number."
    return {"seed": seed, "layout": layout, "key": keys[target], "answer": nums[target], "user": user}
