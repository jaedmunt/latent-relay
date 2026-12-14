"""Seeded synthetic hidden-fact relay data.

A sees `passage`; B sees only `question`. `answer` is a 4-digit key.
Distractor boxes carry other keys so B cannot succeed by format alone.
`python data.py` prints a few samples.
"""
import random

COLORS = ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown"]
ITEMS = ["a map", "a coin", "a lantern", "a rope", "a compass", "a feather", "a seashell", "a ribbon"]

# Unrelated one-word questions, used to check the channel doesn't wreck B everywhere.
CONTROLS = [
    ("What color is the sky on a clear day?", "blue"),
    ("What color is grass?", "green"),
    ("What do cows drink?", "water"),
    ("What is the opposite of hot?", "cold"),
    ("What is the opposite of up?", "down"),
    ("How many days are in a week?", "seven"),
    ("What planet do we live on?", "earth"),
    ("What do bees make?", "honey"),
    ("What animal says meow?", "cat"),
    ("What animal says woof?", "dog"),
    ("What is frozen water called?", "ice"),
    ("What do we call the star at the center of our solar system?", "sun"),
    ("What is the capital of France?", "paris"),
    ("What is two plus two?", "four"),
    ("What season comes after winter?", "spring"),
    ("What is the color of snow?", "white"),
    ("What do you use to write on paper?", "pen"),
    ("What is the opposite of day?", "night"),
    ("What fruit is yellow and curved?", "banana"),
    ("What is the first month of the year?", "january"),
]


def make_item(rng: random.Random, n_boxes: int = 3) -> dict:
    colors = rng.sample(COLORS, n_boxes)
    keys = [f"{rng.randint(1000, 9999)}" for _ in colors]
    items = rng.sample(ITEMS, n_boxes)
    sents = []
    for c, k, it in zip(colors, keys, items):
        sents.append(f"The key to the {c} box is {k}.")
        sents.append(f"The {c} box holds {it}.")
    rng.shuffle(sents)
    t = rng.randrange(n_boxes)
    return {
        "passage": " ".join(sents),
        "question": f"What is the key to the {colors[t]} box?",
        "answer": keys[t],
    }


def make_set(seed: int, n: int, n_boxes: int = 3) -> list[dict]:
    rng = random.Random(seed)
    return [make_item(rng, n_boxes) for _ in range(n)]


if __name__ == "__main__":
    for it in make_set(0, 3):
        print(it)
