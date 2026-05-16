import torch
import random
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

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
EMBEDDING_DIR = PROJECT_ROOT / "embeddings"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "knn"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / f"{MODEL}_knn_output.txt"

# query word list
word_list = ["july", "reliable", "play", "willing", "good", "very", "patient", "concerned", "important", "powerful", "quickly", "generally", "gradually", "happy", "able", "close", "near",
             "saturday", "friend", "company", "road", "plane", "war", "politics", "building", "student", "university", "realm", "china", "experience", "police",
             "give", "create", "tell", "become", "lack", "win", "help", "gain", "get", "take", "use", "set", "find", "increase",
             "difficult", "go", "man", "ten", "year"]

def cos(v1, v2):
    return torch.dot(v1, v2) / (torch.norm(v1) * torch.norm(v2) + 1e-9)

def knn(W, x, k):
    similarities = torch.matmul(x, W.transpose(1, 0)) / (torch.norm(W, dim=1) * torch.norm(x) + 1e-9)
    knn_result = similarities.topk(k=k)
    return knn_result.values.tolist(), knn_result.indices.tolist()

def evaluate(word, word2id, id2word, embeds):
    knn_words = []
    knn_sims = []
    if word not in word2id:
        return None, None
    word_id = word2id[word]
    word_vec = embeds[word_id]
    sim_values, sim_indices = knn(embeds, word_vec, 11)
    for idx in sim_indices:
        w = id2word[idx]
        if w != word:
            knn_words.append(w)
    knn_sims = [s for s, idx in zip(sim_values, sim_indices) if id2word[idx] != word]
    return knn_words, knn_sims

from utils import load_pretrained

random.seed(STUDENT_ID)
my_four_words = random.sample(word_list, 4)

print(f"Model: {MODEL.upper()}")
print(f"Student ID: {STUDENT_ID}")
print(f"Selected words for detailed analysis: {my_four_words}")
print("="*50)

word2id, id2word, embeds = load_pretrained(EMBEDDING_DIR / f"{MODEL}.vec")

# Calculate overall average similarity
all_sims = []
for word in word_list:
    knn_words, knn_sims = evaluate(word, word2id, id2word, embeds)
    if knn_sims:
        all_sims.extend(knn_sims)
avg_sim_total = np.mean(all_sims) if all_sims else 0

# Save to file
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(f"Model: {MODEL.upper()}\n")
    f.write(f"Student ID: {STUDENT_ID}\n")
    f.write(f"Selected words for detailed analysis: {my_four_words}\n")
    f.write("="*50 + "\n\n")

    f.write(f"Overall Average Similarity: {avg_sim_total:.4f}\n\n")

    f.write("--- All 50 Words KNN Results ---\n")
    for word in word_list:
        knn_words, knn_sims = evaluate(word, word2id, id2word, embeds)
        f.write(f"\nQuery: {word}\n")
        if knn_words:
            for i in range(len(knn_words)):
                f.write(f"The similarity of {knn_words[i]} is {knn_sims[i]}.\n")
            f.write(f"Average similarity for {word}: {np.mean(knn_sims):.4f}\n")
        else:
            f.write("Not in vocabulary\n")

    f.write("\n" + "="*50 + "\n")
    f.write("--- Detailed Analysis for 4 Selected Words ---\n")
    for word in my_four_words:
        f.write(f"\n>>> Detailed analysis for '{word}':\n")
        knn_words, knn_sims = evaluate(word, word2id, id2word, embeds)
        if knn_words:
            for i in range(len(knn_words)):
                f.write(f"The similarity of {knn_words[i]} is {knn_sims[i]}.\n")
            f.write(f"Average similarity for {word}: {np.mean(knn_sims):.4f}\n")

print(f"\nResults saved to {OUTPUT_FILE}")
print(f"Overall Average Similarity: {avg_sim_total:.4f}")

# ============================================
# Generate Visualization for 4 Selected Words
# ============================================
print("\n--- Generating Visualizations ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, word in enumerate(my_four_words):
    knn_words, knn_sims = evaluate(word, word2id, id2word, embeds)
    if knn_words:
        words_to_plot = knn_words[:10]
        sims_to_plot = knn_sims[:10]
        avg_sim = np.mean(sims_to_plot)

        axes[i].barh(range(len(words_to_plot)), sims_to_plot, color='steelblue', alpha=0.8)
        axes[i].set_yticks(range(len(words_to_plot)))
        axes[i].set_yticklabels(words_to_plot)
        axes[i].set_xlabel('Cosine Similarity')
        axes[i].set_title(f"Query: '{word}' (Avg Sim: {avg_sim:.3f})")
        axes[i].set_xlim(0, 1)
        # Add value labels
        for j, v in enumerate(sims_to_plot):
            axes[i].text(v + 0.01, j, f'{v:.3f}', va='center', fontsize=8)

plt.suptitle(f"{MODEL.upper()} Model - KNN Similarity for 4 Selected Words", fontsize=14)
plt.tight_layout(rect=[0, 0, 1, 0.96])
figure_path = FIGURE_DIR / f"{MODEL}_knn_selected_words.png"
plt.savefig(figure_path, dpi=150, bbox_inches='tight')
print(f"Saved visualization to {figure_path}")
plt.close()
