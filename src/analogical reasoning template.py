import torch
import random
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from utils import load_pretrained

'''
The parameters of functions and the implementation of each TODO part are not given and can be modified by yourself.
New functions can also be added if you want.
'''

# Model selection: 'cbow' or 'skipgram'
MODEL = 'sgns'

# Student ID for random selection
STUDENT_ID = 225040254

# Output file
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDING_DIR = PROJECT_ROOT / "embeddings"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "analogy"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / f"{MODEL}_analogy_output.txt"

print(f"Model: {MODEL.upper()}")
print(f"Student ID: {STUDENT_ID}")
print("="*50)
word2id, id2word, embeds = load_pretrained(EMBEDDING_DIR / f"{MODEL}.vec")

with open(DATA_DIR / 'analogical reasoning task.txt','r',encoding='utf-8') as f:
    lines = f.readlines()

def cos(v1, v2):
    return torch.dot(v1, v2) / (torch.norm(v1) * torch.norm(v2) + 1e-9)

def knn(W, x, k, exclude_indices=None):
    similarities = torch.matmul(x, W.transpose(1, 0)) / (torch.norm(W, dim=1) * torch.norm(x) + 1e-9)
    if exclude_indices:
        similarities[exclude_indices] = -float('inf')
    knn_result = similarities.topk(k=k)
    return knn_result.values.tolist(), knn_result.indices.tolist()

num_exist = 0
correct = []
all_examples = []
current_category = "unknown"

for line in lines:
    line_stripped = line.strip()
    if line_stripped.startswith(':'):
        current_category = line_stripped[1:].strip()
        continue
    parts = line_stripped.split()
    if len(parts) >= 4:
        # Format: A B C D (A:B = C:D)
        word_a, word_b, word_c, word_d = parts[0], parts[1], parts[2], parts[3]
        if word_a in word2id and word_b in word2id and word_c in word2id and word_d in word2id:
            num_exist += 1
            # D_pred = vec(B) - vec(A) + vec(C)
            ids = [word2id[word_a], word2id[word_b], word2id[word_c]]
            vecs = embeds[ids]
            query = vecs[1] - vecs[0] + vecs[2]  # B - A + C

            # Get top-1 prediction
            _, indices = knn(embeds, query, k=1, exclude_indices=ids)
            predicted = id2word[indices[0]]
            is_correct = (predicted == word_d)

            if is_correct:
                correct.append(line_stripped)

            all_examples.append({
                'category': current_category,
                'word_a': word_a,
                'word_b': word_b,
                'word_c': word_c,
                'word_d': word_d,
                'predicted': predicted,
                'correct': is_correct,
                'query': query
            })

# Random select 10 examples
random.seed(STUDENT_ID)
display_examples = random.sample(all_examples, min(10, len(all_examples)))

accuracy = len(correct) / num_exist * 100 if num_exist > 0 else 0

# Save to file
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(f"Model: {MODEL.upper()}\n")
    f.write(f"Student ID: {STUDENT_ID}\n")
    f.write("="*50 + "\n\n")
    f.write("--- Random 10 Analogy Examples ---\n")
    for i, ex in enumerate(display_examples):
        f.write(f"\nExample {i+1} [{ex['category']}]:\n")
        f.write(f"  Query: {ex['word_a']} : {ex['word_b']} = {ex['word_c']} : ?\n")
        f.write(f"  Expected: {ex['word_d']}, Predicted: {ex['predicted']}\n")
        f.write(f"  Result: {'Correct' if ex['correct'] else 'Incorrect'}\n")
    f.write("\n" + "="*50 + "\n")
    f.write(f"Total: {num_exist} questions, {len(correct)} correct\n")
    f.write(f"Accuracy: {accuracy:.2f}%\n")
    f.write("\n--- Category Breakdown ---\n")
    cat_count = {}
    cat_correct = {}
    for ex in all_examples:
        cat = ex['category']
        cat_count[cat] = cat_count.get(cat, 0) + 1
        if ex['correct']:
            cat_correct[cat] = cat_correct.get(cat, 0) + 1
    for cat in sorted(cat_count.keys()):
        c = cat_correct.get(cat, 0)
        t = cat_count[cat]
        f.write(f"Category: {cat}, {c}/{t}\n")

print(f"\nResults saved to {OUTPUT_FILE}")
print(f"Total: {num_exist} questions, {len(correct)} correct, Accuracy: {accuracy:.2f}%")

# ============================================
# 64-Dimensional Vector Visualization (Line Plot)
# ============================================
print("\n--- 64-Dimensional Vector Visualization ---")

# Select 5 examples from different categories
categories = ['gram1-adjective-to-adverb', 'gram2-opposite', 'gram3-comparative',
              'gram4-superlative', 'gram7-past-tense']
viz_examples = []
used_categories = set()
for ex in all_examples:
    if ex['category'] in categories and ex['category'] not in used_categories:
        viz_examples.append(ex)
        used_categories.add(ex['category'])
        if len(viz_examples) >= 5:
            break

fig, axes = plt.subplots(5, 1, figsize=(14, 25))
plt.subplots_adjust(hspace=0.4)

for i, ex in enumerate(viz_examples):
    # Get predicted word's vector (search result)
    pred_id = word2id.get(ex['predicted'])
    if pred_id is not None:
        pred_vec = embeds[pred_id].numpy()
    else:
        pred_vec = np.zeros(64)

    # Query vector D_pred = vec(B) - vec(A) + vec(C)
    query_vec = ex['query'].numpy()

    # Take first 64 dimensions
    max_dims = 64
    query_viz = np.zeros(max_dims)
    pred_viz = np.zeros(max_dims)
    query_viz[:min(max_dims, len(query_vec))] = query_vec[:min(max_dims, len(query_vec))]
    pred_viz[:min(max_dims, len(pred_vec))] = pred_vec[:min(max_dims, len(pred_vec))]

    # Line plot with two curves
    x = np.arange(max_dims)
    axes[i].plot(x, query_viz, 'b-', label='D_pred (Query Vector)', linewidth=1.5, alpha=0.8)
    axes[i].plot(x, pred_viz, 'r-', label=f'Search Result: "{ex["predicted"]}"', linewidth=1.5, alpha=0.8)
    axes[i].set_title(f"Example {i+1} [{ex['category']}]: {ex['word_a']} : {ex['word_b']} = {ex['word_c']} : ?\n"
                      f"Expected: '{ex['word_d']}' | Predicted: '{ex['predicted']}' {'O' if ex['correct'] else 'X'}")
    axes[i].set_xlabel("Dimension")
    axes[i].set_ylabel("Value")
    axes[i].set_xlim(0, max_dims)
    axes[i].legend(loc='upper right')
    axes[i].grid(True, alpha=0.3)

plt.suptitle(f"{MODEL.upper()} Model - Analogy Vectors (64D)\n"
             f"Blue: Predicted Query Vector D_pred | Red: Most Similar Word Vector", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
figure_path = FIGURE_DIR / f"{MODEL}_analogy_vectors_64d.png"
plt.savefig(figure_path, dpi=150, bbox_inches='tight')
print(f"Saved visualization to {figure_path}")
plt.close()
