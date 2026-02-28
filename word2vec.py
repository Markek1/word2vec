import numpy as np
from collections import Counter
import math
from tqdm import tqdm

SEED = 42
np.random.seed(SEED)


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
        keep_prob = (math.sqrt(freq / threshold) + 1) * (threshold / freq)
        subsample_probs[word_to_id[word]] = keep_prob

    unigram_table = []
    pow_freq = np.array(list(vocab.values())) ** 0.75
    table_ratios = pow_freq / sum(pow_freq)
    counts = np.round(table_ratios * table_size).astype(int)

    for word_id, count in enumerate(counts):
        unigram_table.extend([word_id] * count)

    return word_to_id, id_to_word, subsample_probs, np.array(unigram_table), words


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

    print(f"  Total training pairs: {len(all_centers)}")
    return all_centers, all_targets


def generate_batches(
    all_centers,
    all_targets,
    unigram_table,
    num_negatives,
    batch_size,
):
    num_pairs = len(all_centers)
    table_len = len(unigram_table)

    for start in range(0, num_pairs, batch_size):
        end = min(start + batch_size, num_pairs)
        batch_centers = all_centers[start:end]
        batch_targets = all_targets[start:end]
        actual_batch = end - start

        neg_indices = np.random.randint(0, table_len, (actual_batch, num_negatives))
        batch_negatives = unigram_table[neg_indices]

        yield batch_centers, batch_targets, batch_negatives


def sigmoid(x):
    x = np.clip(x, -10, 10)
    return 1 / (1 + np.exp(-x))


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


def train_word2vec():
    embed_dim = 100
    window_size = 5
    num_negatives = 5
    batch_size = 4096
    epochs = 1
    initial_lr = 0.025

    print("Loading data...")
    with open("text8.txt", "r") as f:
        text = f.read()

    print("Building vocabulary...")
    word_to_id, id_to_word, subsample_probs, unigram_table, raw_words = (
        build_vocab_and_table(text)
    )
    vocab_size = len(word_to_id)
    print(f"Vocabulary size: {vocab_size}")

    W_in = np.random.uniform(-0.5 / embed_dim, 0.5 / embed_dim, (vocab_size, embed_dim))
    W_out = np.zeros((vocab_size, embed_dim))

    test_words = ["one", "king", "france", "computer", "water"]

    print("Starting training...")
    batch_count = 0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}: precomputing training pairs...")
        all_centers, all_targets = precompute_training_pairs(
            raw_words, word_to_id, subsample_probs, window_size
        )
        total_batches = (len(all_centers) + batch_size - 1) // batch_size

        data_generator = generate_batches(
            all_centers,
            all_targets,
            unigram_table,
            num_negatives,
            batch_size,
        )

        for centers, targets, negatives in tqdm(
            data_generator, total=total_batches, desc=f"Epoch {epoch+1}", leave=False
        ):
            progress = batch_count / total_batches
            lr = initial_lr * (1.0 - progress)
            if lr < 0.0001:
                lr = 0.0001

            h = W_in[centers]  # (Batch, Dim)
            v_t = W_out[targets]  # (Batch, Dim)
            v_n = W_out[negatives]  # (Batch, K, Dim)

            pos_scores = np.sum(h * v_t, axis=1)
            pos_preds = sigmoid(pos_scores)
            pos_error = pos_preds - 1.0

            neg_scores = np.einsum("bkd,bd->bk", v_n, h)
            neg_preds = sigmoid(neg_scores)
            neg_error = neg_preds

            grad_v_t = pos_error[:, None] * h
            grad_v_n = neg_error[:, :, None] * h[:, None, :]
            grad_h = pos_error[:, None] * v_t + np.sum(
                neg_error[:, :, None] * v_n, axis=1
            )

            np.add.at(W_in, centers, -lr * grad_h)
            np.add.at(W_out, targets, -lr * grad_v_t)
            np.add.at(W_out, negatives.flatten(), -lr * grad_v_n.reshape(-1, embed_dim))

            batch_count += 1

            if batch_count % 500 == 0:
                print(f"\nBatch {batch_count}/{total_batches}, LR: {lr:.5f}")
                evaluate_neighbors(W_in, word_to_id, id_to_word, test_words)

    print("\nTraining complete. Final nearest neighbors:")
    evaluate_neighbors(W_in, word_to_id, id_to_word, test_words)

    return W_in, word_to_id


if __name__ == "__main__":
    embeddings, dictionary = train_word2vec()
    np.savez("word2vec_model.npz", embeddings=embeddings, dictionary=dictionary)
