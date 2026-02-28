"""
Optimized word2vec (skip-gram with negative sampling) using Numba JIT.
Same algorithm as word2vec.py but with:
  - Numba-compiled parallel training loop
  - Loss tracking with running average
  - CLI arguments for all hyperparameters
  - Timestamped output directory with saved model and hyperparameters
  - Wall-clock training time
"""

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime

import math
import numpy as np
from numba import njit, prange
from tqdm import tqdm


def build_vocab_and_table(text, min_count=5, table_size=1e7):
    words = text.split()
    word_counts = Counter(words)

    vocab = {word: count for word, count in word_counts.items() if count >= min_count}
    word_to_id = {word: i for i, word in enumerate(vocab.keys())}
    id_to_word = {i: word for word, i in word_to_id.items()}

    total_words = sum(vocab.values())
    subsample_probs = {}
    threshold = 1e-5
    for word, count in vocab.items():
        freq = count / total_words
        keep_prob = min((math.sqrt(freq / threshold) + 1) * (threshold / freq), 1.0)
        subsample_probs[word_to_id[word]] = keep_prob

    unigram_table = []
    pow_freq = np.array(list(vocab.values())) ** 0.75
    table_ratios = pow_freq / sum(pow_freq)
    counts = np.round(table_ratios * table_size).astype(int)

    for word_id, count in enumerate(counts):
        unigram_table.extend([word_id] * count)

    return (
        word_to_id,
        id_to_word,
        subsample_probs,
        np.array(unigram_table, dtype=np.int32),
        words,
    )


def precompute_training_pairs(words, word_to_id, subsample_probs, window_size):
    print("Subsampling corpus...")
    keep_probs_arr = np.array(
        [subsample_probs.get(word_to_id.get(w, -1), 0.0) for w in words]
    )
    valid_mask = np.array([w in word_to_id for w in words])
    rand_vals = np.random.random(len(words))
    keep_mask = valid_mask & (rand_vals < keep_probs_arr)
    sequence = np.array(
        [word_to_id[w] for w, k in zip(words, keep_mask) if k], dtype=np.int32
    )
    seq_len = len(sequence)
    print(f"Sequence length after subsampling: {seq_len}")

    print("Building (center, target) pairs...")
    dynamic_windows = np.random.randint(1, window_size + 1, size=seq_len)

    centers_list = []
    targets_list = []
    for offset in range(-window_size, window_size + 1):
        if offset == 0:
            continue
        abs_offset = abs(offset)
        eligible = dynamic_windows >= abs_offset
        positions = np.arange(seq_len)
        j = positions + offset
        in_bounds = (j >= 0) & (j < seq_len)
        mask = eligible & in_bounds

        centers_list.append(sequence[positions[mask]])
        targets_list.append(sequence[j[mask]])

    all_centers = np.concatenate(centers_list)
    all_targets = np.concatenate(targets_list)

    perm = np.random.permutation(len(all_centers))
    all_centers = all_centers[perm]
    all_targets = all_targets[perm]

    print(f"Total training pairs: {len(all_centers)}")
    return all_centers, all_targets


@njit
def sigmoid(x):
    if x > 10.0:
        return 1.0
    elif x < -10.0:
        return 0.0
    else:
        return 1.0 / (1.0 + math.exp(-x))


@njit(parallel=True)
def train_batch(W_in, W_out, centers, targets, negatives, lr, losses):
    batch_size = centers.shape[0]
    num_negatives = negatives.shape[1]
    embed_dim = W_in.shape[1]

    for i in prange(batch_size):
        center_id = centers[i]
        target_id = targets[i]
        sample_loss = 0.0

        # Positive pair
        dot = 0.0
        for d in range(embed_dim):
            dot += W_in[center_id, d] * W_out[target_id, d]
        pos_pred = sigmoid(dot)
        pos_error = pos_pred - 1.0
        # -log(sigmoid(dot)) for the positive pair
        if pos_pred > 1e-10:
            sample_loss -= math.log(pos_pred)

        grad_h = np.zeros(embed_dim)
        for d in range(embed_dim):
            grad_h[d] += pos_error * W_out[target_id, d]

        for d in range(embed_dim):
            W_out[target_id, d] -= lr * pos_error * W_in[center_id, d]

        # Negative pairs
        for k in range(num_negatives):
            neg_id = negatives[i, k]
            dot = 0.0
            for d in range(embed_dim):
                dot += W_in[center_id, d] * W_out[neg_id, d]
            neg_pred = sigmoid(dot)
            neg_error = neg_pred
            if (1.0 - neg_pred) > 1e-10:
                sample_loss -= math.log(1.0 - neg_pred)

            for d in range(embed_dim):
                grad_h[d] += neg_error * W_out[neg_id, d]

            for d in range(embed_dim):
                W_out[neg_id, d] -= lr * neg_error * W_in[center_id, d]

        #  Update center vector
        for d in range(embed_dim):
            W_in[center_id, d] -= lr * grad_h[d]

        losses[i] = sample_loss


def evaluate_neighbors(W_in, word_to_id, id_to_word, test_words):
    norms = np.linalg.norm(W_in, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    normalized_W = W_in / norms

    for word in test_words:
        if word not in word_to_id:
            continue
        word_id = word_to_id[word]
        word_vec = normalized_W[word_id]

        similarities = np.dot(normalized_W, word_vec)
        nearest = np.argsort(-similarities)[1:6]

        neighbors = [id_to_word[idx] for idx in nearest]
        print(f"  {word} -> {', '.join(neighbors)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Word2Vec (skip-gram + negative sampling) with Numba JIT"
    )
    parser.add_argument(
        "--data", type=str, default="text8.txt", help="Path to training text file"
    )
    parser.add_argument(
        "--embed-dim", type=int, default=200, help="Embedding dimension"
    )
    parser.add_argument(
        "--window-size", type=int, default=7, help="Max context window size"
    )
    parser.add_argument(
        "--num-negatives",
        type=int,
        default=7,
        help="Number of negative samples per pair",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4096, help="Training batch size"
    )
    parser.add_argument(
        "--epochs", type=int, default=1, help="Number of training epochs"
    )
    parser.add_argument("--lr", type=float, default=0.05, help="Initial learning rate")
    parser.add_argument(
        "--min-count", type=int, default=5, help="Minimum word frequency to keep"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--eval-every", type=int, default=500, help="Evaluate neighbors every N batches"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: runs/<timestamp>)",
    )
    return parser.parse_args()


def train_word2vec(args):
    np.random.seed(args.seed)

    print("Loading data...")
    with open(args.data, "r") as f:
        text = f.read()

    print("Building vocabulary...")
    word_to_id, id_to_word, subsample_probs, unigram_table, raw_words = (
        build_vocab_and_table(text, min_count=args.min_count)
    )
    vocab_size = len(word_to_id)
    print(f"Vocabulary size: {vocab_size}")

    W_in = np.random.uniform(
        -0.5 / args.embed_dim, 0.5 / args.embed_dim, (vocab_size, args.embed_dim)
    )
    W_out = np.zeros((vocab_size, args.embed_dim))

    test_words = [
        "one",
        "king",
        "france",
        "computer",
        "water",
        "city",
        "music",
        "cat",
        "car",
        "human",
    ]

    print("Compiling JIT kernels (first run only)...")
    dummy_c = np.zeros(2, dtype=np.int32)
    dummy_t = np.zeros(2, dtype=np.int32)
    dummy_n = np.zeros((2, args.num_negatives), dtype=np.int32)
    dummy_losses = np.zeros(2)
    dummy_W_in = np.zeros((vocab_size, args.embed_dim))
    dummy_W_out = np.zeros((vocab_size, args.embed_dim))
    train_batch(dummy_W_in, dummy_W_out, dummy_c, dummy_t, dummy_n, 0.0, dummy_losses)
    print("JIT compilation done.")

    print("Starting training...")
    batch_count = 0
    running_loss = 0.0
    loss_count = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}: precomputing training pairs...")
        all_centers, all_targets = precompute_training_pairs(
            raw_words, word_to_id, subsample_probs, args.window_size
        )
        num_pairs = len(all_centers)
        total_batches = (num_pairs + args.batch_size - 1) // args.batch_size

        all_negatives = unigram_table[
            np.random.randint(0, len(unigram_table), (num_pairs, args.num_negatives))
        ]

        losses_buf = np.zeros(args.batch_size, dtype=np.float64)

        for start in tqdm(
            range(0, num_pairs, args.batch_size),
            total=total_batches,
            desc=f"Epoch {epoch+1}",
            leave=False,
        ):
            end = min(start + args.batch_size, num_pairs)
            centers = all_centers[start:end]
            targets = all_targets[start:end]
            negatives = all_negatives[start:end]
            actual_batch = end - start

            progress = batch_count / total_batches
            lr = args.lr * (1.0 - progress)
            if lr < 0.0001:
                lr = 0.0001

            batch_losses = losses_buf[:actual_batch]
            train_batch(W_in, W_out, centers, targets, negatives, lr, batch_losses)

            running_loss += batch_losses.sum()
            loss_count += actual_batch
            batch_count += 1

            if batch_count % args.eval_every == 0:
                avg_loss = running_loss / loss_count
                print(
                    f"\nBatch {batch_count}/{total_batches}, LR: {lr:.5f}, Loss: {avg_loss:.4f}"
                )
                evaluate_neighbors(W_in, word_to_id, id_to_word, test_words)
                running_loss = 0.0
                loss_count = 0

    elapsed = time.time() - t_start
    print(f"\nTraining complete in {elapsed:.1f}s. Final nearest neighbors:")
    evaluate_neighbors(W_in, word_to_id, id_to_word, test_words)

    return W_in, word_to_id, id_to_word, elapsed


if __name__ == "__main__":
    args = parse_args()

    embeddings, word_to_id, id_to_word, elapsed = train_word2vec(args)

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join("runs", timestamp)
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    np.savez(
        os.path.join(output_dir, "model.npz"),
        embeddings=embeddings,
        word_to_id=word_to_id,
        id_to_word=id_to_word,
    )

    info = {
        "seed": args.seed,
        "data": args.data,
        "embed_dim": args.embed_dim,
        "window_size": args.window_size,
        "num_negatives": args.num_negatives,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "initial_lr": args.lr,
        "min_count": args.min_count,
        "training_time_seconds": round(elapsed, 1),
    }
    with open(os.path.join(output_dir, "hyperparams.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nModel and hyperparameters saved to {output_dir}/")
