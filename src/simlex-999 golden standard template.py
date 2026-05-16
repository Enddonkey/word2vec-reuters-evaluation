import torch
import torch.nn.functional as F
from scipy import stats
import random
from pathlib import Path
from utils import load_pretrained

'''
Word Similarity Golden Standard Evaluation
Supports CBOW, Skip-Gram and SGNS models
'''

# ---------------- CONFIGURATION ----------------
MODEL = 'sgns'       # 'cbow', 'skipgram', or 'sgns'
STUDENT_ID = 225040254
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDING_DIR = PROJECT_ROOT / "embeddings"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "simlex"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = OUTPUT_DIR / f"{MODEL}_simlex_output.txt"
# -----------------------------------------------

def cos(v1, v2):
    return F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()

print(f"Model: {MODEL.upper()}")
print(f"Student ID: {STUDENT_ID}")
print("="*50)

word2id, id2word, embeds = load_pretrained(EMBEDDING_DIR / f'{MODEL}.vec')

with open(DATA_DIR / 'simlex-999.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

if 'word1' in lines[0].lower():
    lines = lines[1:]

standard = []
calculated = []
evaluated_pairs = []
vocab_set = set(word2id.keys())

random.seed(STUDENT_ID)

for line in lines:
    parts = line.strip().split()
    word1, word2 = parts[0], parts[1]
    std_score = float(parts[2])
    word1, word2 = word1.lower(), word2.lower()

    if word1 in vocab_set and word2 in vocab_set:
        id1 = word2id[word1]
        id2 = word2id[word2]
        raw_cos = cos(embeds[id1], embeds[id2])
        cal = (raw_cos + 1) * 5
        standard.append(std_score)
        calculated.append(cal)
        evaluated_pairs.append((word1, word2, std_score, cal))

print(f"Evaluated {len(evaluated_pairs)} pairs.")

random.seed(STUDENT_ID)
display_pairs = random.sample(evaluated_pairs, min(20, len(evaluated_pairs)))

spearman_result = stats.spearmanr(standard, calculated)[0]

# Save to file
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    f.write(f"Model: {MODEL.upper()}\n")
    f.write(f"Student ID: {STUDENT_ID}\n")
    f.write("="*50 + "\n\n")
    f.write(f"Total evaluated pairs: {len(evaluated_pairs)}\n\n")
    f.write("--- Random 20 Word Pairs ---\n")
    for word1, word2, std, cal in display_pairs:
        f.write(f"\nWord pair: {word1} and {word2}\n")
        f.write(f"The standard similarity is {std} and the one calculated by embeddings is {cal:.2f}\n")
    f.write("\n" + "="*50 + "\n")
    f.write(f"The spearman correlation between the standard and calculated similarity is: {spearman_result}\n")

print(f"Results saved to {OUTPUT_FILE}")
print(f"The spearman correlation is: {spearman_result}")
