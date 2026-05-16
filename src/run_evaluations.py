import subprocess
import os
from pathlib import Path

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

SCRIPTS = {
    'simlex': SRC_DIR / 'simlex-999 golden standard template.py',
    'knn': SRC_DIR / 'K-Nearest Neighbour template.py',
    'analogy': SRC_DIR / 'analogical reasoning template.py',
}
MODELS = ['cbow', 'skipgram', 'sgns']

def run_evaluation(model):
    print(f"\n{'='*50}")
    print(f"  Model: {model.upper()}")
    print('='*50)

    for task, script in SCRIPTS.items():
        # Read script
        with open(script, 'r', encoding='utf-8') as f:
            content = f.read()

        # Replace MODEL assignment
        content_new = content
        for line in content.splitlines():
            if line.strip().startswith("MODEL = "):
                content_new = content.replace(line, f"MODEL = '{model}'")
                break

        tmp_file = SRC_DIR / f'_eval_tmp_{model}_{task}.py'
        with open(tmp_file, 'w', encoding='utf-8') as f:
            f.write(content_new)

        print(f"\n--- {task}: {model.upper()} ---")
        result = subprocess.run(
            ['python', str(tmp_file)],
            capture_output=True, text=True, encoding='utf-8'
        )
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)

        os.remove(tmp_file)

if __name__ == '__main__':
    for model in MODELS:
        run_evaluation(model)
    print(f"\n{'='*50}")
    print("  All evaluations complete!")
    print('='*50)
