# Concept Randomizer

LLMs can't do random. Ask for a "random joke" ten times and you get the same joke about atoms ten times. Cranking temperature just makes the output weirder, not more diverse.

This tool sidesteps the problem. Instead of asking an LLM to be random, we generate a random point in word embedding space (GloVe, 100 dimensions) and find whatever real word is closest. That word becomes the seed for your prompt.

The randomness comes from your OS, not a language model. The embedding space just maps it onto a real concept.

```
random number -> unit vector on 100-dim hypersphere -> nearest word by cosine similarity
```

## Does it work?

We asked Claude Haiku for "a random joke" ten times:

```
1. Why don't scientists trust atoms? Because they make up everything!
2. Why don't scientists trust atoms? Because they make up everything!
3. Why don't scientists trust atoms? Because they make up everything!
...same joke. All 10 times.
```

Then we generated random concepts first and asked for jokes about those:

```
1. (fukuoka) Why did the tourist bring a map to Fukuoka? ...
2. (isolationism) Why did the isolationist refuse to go to the party? ...
3. (parabolic) Why did the parabola go to therapy? ...
...10 different jokes.
```

## Setup

```bash
pip install -r requirements.txt
bash scripts/download_glove.sh   # ~350MB download, one time
```

## Usage

```bash
python -m concept_randomizer.cli -n 5
python -m concept_randomizer.cli -n 5 --seed 42   # reproducible
python -m concept_randomizer.cli -n 5 --show-similarity
```

Or in Python:

```python
from concept_randomizer import ConceptRandomizer

r = ConceptRandomizer()
r.random_concept()       # "stagecoach"
r.random_concepts(5)     # 5 random concepts

# as an LLM seed
prompt = f"Tell me a joke about: {r.random_concept()}"
```

## How it works

GloVe maps 400K words into 100-dimensional vectors, trained on 6 billion tokens of text. Words that mean similar things end up near each other ("cat" near "dog", "quantum" near "physics").

We generate a random unit vector in that space. In 100 dimensions, any two random vectors are nearly orthogonal, so each one points at a different neighborhood of concepts. Find the closest real word by dot product, done. One matrix multiply against ~33K vocabulary entries, instant on anything.

The vocab filtering matters. Raw GloVe is full of typos, numbers, and fragments. We keep the top 50K by frequency, require them to appear in the system dictionary, and drop stopwords. About 33K usable concepts survive.

## Project structure

```
concept_randomizer/
├── concept_randomizer/
│   ├── __init__.py
│   ├── core.py            # ConceptRandomizer class
│   ├── embeddings.py      # GloVe loader, numpy caching
│   ├── vocabulary.py      # Vocabulary filtering
│   └── cli.py             # CLI
├── examples/
│   └── joke_generator.py  # Naive vs seeded comparison
├── scripts/
│   └── download_glove.sh
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.8+
- NumPy
- ~350MB disk for GloVe vectors (downloaded via script, not in the repo)
- For the joke demo: `anthropic` and `python-dotenv`, plus an API key in `.env`

## License

MIT
