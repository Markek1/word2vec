# Word2Vec

Word2vec skip-gram with negative sampling implementation in NumPy.

Trained on the [text8](http://mattmahoney.net/dc/text8.zip) dataset (cleaned Wikipedia, ~100MB).

## Files

- `word2vec.py` — Core implementation. All the math is done with NumPy: forward pass, loss computation, gradient derivation, and SGD parameter updates. Ran in ~6 minutes on my laptop.
- `word2vec_better.py` — Same algorithm but with Numba JIT for the training loop, loss tracking, CLI arguments, and model saving. Also with slightly changed hyperparameters. Ran in ~70 seconds.

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset:

```bash
curl -O http://mattmahoney.net/dc/text8.zip && unzip text8.zip
```

## Usage

Basic version:

```bash
python word2vec.py
```

Optimized version:

```bash
python word2vec_better.py
```

The optimized version saves the model and hyperparameters to `runs/<timestamp>/`. All hyperparameters can be overridden via CLI flags (see `--help`).

## Sample output

`word2vec_better.py` with default hyperparameters (embed_dim=200, window=7, negatives=7, lr=0.05, batch=4096, min_count=5):

```
Vocabulary size: 71290
Total training pairs: 44537010
```

Top 5 nearest neighbors (by cosine similarity) for selected words, after training on text8 for 1 epoch:

```
one -> eight, three, six, seven, four
king -> pretender, kings, anjou, conqueror, prince
france -> spain, alsace, portugal, netherlands, italy
computer -> computers, computing, programmable, eniac, microcomputers
water -> salt, asphalt, saline, evaporation, moisture
city -> town, suburbs, karachi, demolished, conurbation
music -> musical, improvisation, musicians, folk, jazz
cat -> dog, bee, dogs, nest, rabbits
car -> cars, driver, automobile, truck, motorcycle
human -> behavioral, nurture, cloning, behavior, habitus
```

## Implementation details

### Gradients

We use binary cross-entropy loss with sigmoid. The gradient for each dot product is just (prediction - label). For a positive context word the label is 1, for negative samples the label is 0.

Each context/negative vector is updated by its error times the center vector. The center vector is updated by the sum of all errors times their respective context vectors. Standard SGD, no momentum.

### Other notes

- **Subsampling**: frequent words like "the" are probabilistically dropped before window extraction
- **Negative sampling**: drawn from a unigram table where sampling probability is proportional to word frequency raised to the power 0.75
- **Dynamic window**: window size is randomized per position (1 to max), so closer words naturally get more weight
- **Learning rate**: linearly decayed from initial value down to 0.0001
- **Weight init**: W_in is uniform in [-0.5/D, 0.5/D], W_out is zeros
- **Batched updates**: the pure NumPy version uses `np.add.at` for correct gradient accumulation when the same word appears multiple times in a batch
