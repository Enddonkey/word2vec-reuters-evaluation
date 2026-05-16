import torch
from pathlib import Path

def load_pretrained(filename):
    """Load pretrained embeddings from .vec file.

    Returns:
        word2id: dict mapping words to ids
        id2word: dict mapping ids to words
        embeds: Tensor of shape (vocab_size, embedding_dim)
    """
    vec_path = Path(filename)
    if not vec_path.exists():
        raise FileNotFoundError(f"Embedding file not found: {filename}")

    # Try utf-8 first, then fallback to GBK (common on Chinese Windows)
    for encoding in ['utf-8', 'gbk', 'latin-1']:
        words = []
        embeddings = []
        try:
            with open(vec_path, 'r', encoding=encoding) as f:
                first_line = f.readline().strip().split()
                vocab_size = int(first_line[0])
                embed_dim = int(first_line[1])

                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= embed_dim + 1:
                        word = parts[0]
                        vec = [float(x) for x in parts[1:embed_dim+1]]
                        words.append(word)
                        embeddings.append(vec)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UnicodeDecodeError("unknown", b"", 0, 1, f"Cannot decode {filename}")

    if len(words) != vocab_size:
        raise ValueError(
            f"Expected {vocab_size} embeddings in {filename}, loaded {len(words)}"
        )

    word2id = {w: i for i, w in enumerate(words)}
    id2word = {i: w for i, w in enumerate(words)}
    embeds = torch.tensor(embeddings, dtype=torch.float32)

    return word2id, id2word, embeds
