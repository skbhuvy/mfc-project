# generate_cards.py
# Scrapes websites, generates draft flashcards, and exports them.

import torch, os, re, argparse, json
from torch.nn import functional as F
import sentencepiece as spm
import requests
from bs4 import BeautifulSoup

# --- Bring in necessary components from the training script ---
# You can also put these in a shared `model.py` file and import them
from train_model import TinyGPT, TrainConfig

# -----------------------------
# Web Scraper
# -----------------------------
def scrape_wikipedia_article(url: str) -> str:
    """
    Scrapes the main text content (headings and paragraphs) from a Wikipedia URL.
    """
    try:
        response = requests.get(url, headers={'User-Agent': 'MyCoolScraper/1.0'})
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not fetch URL: {e}")
        return ""

    soup = BeautifulSoup(response.content, 'html.parser')
    content_div = soup.find(id='mw-content-text')
    if not content_div: return ""
        
    elements = content_div.find_all(['h2', 'h3', 'p'])
    texts = [el.get_text(strip=True) for el in elements]
    full_text = "\n".join(texts)
    
    full_text = re.sub(r'\[\d+\]|\[edit\]', '', full_text)
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)
    
    print(f"[INFO] Scraped {len(full_text)} characters from {url}")
    return full_text

# -----------------------------
# Generation Function
# -----------------------------
@torch.no_grad()
# In generate_cards.py

@torch.no_grad()
def generate(sp, model, prompt, max_new_tokens=300, temperature=0.7, top_p=0.9):
    # CFG = TrainConfig()  # <-- REMOVE THIS LINE
    model.eval()
    
    # Get the device directly from the model object
    device = next(model.parameters()).device
    
    # Use the device variable we just created
    ids = torch.tensor([sp.encode(prompt, out_type=int)], device=device).long()
    
    for _ in range(max_new_tokens):
        # Also get context_len from the model attribute, not a local CFG
        idx_cond = ids[:, -model.context_len:] 
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        probs = F.softmax(logits, dim=-1)
        
        # Top-p (nucleus) sampling
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        mask = cumsum > top_p
        mask[..., 0] = False
        sorted_probs[mask] = 0
        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
        next_id = torch.multinomial(sorted_probs, num_samples=1)
        next_token = sorted_idx.gather(-1, next_id)
        
        ids = torch.cat([ids, next_token], dim=1)
        if next_token.item() == sp.eos_id(): break
        
    return sp.decode(ids[0].tolist())
def extract_cards(text):
    cards = []
    # A more robust regex to find Q/A pairs
    pattern = re.compile(r"Q:\s*(.*?)\s*\nA:\s*(.*?)(?=\nQ:|\Z)", re.DOTALL)
    for match in pattern.finditer(text):
        q = match.group(1).strip()
        a = match.group(2).strip()
        if q and a:
            cards.append({"question": q, "answer": a})
    return cards

# -----------------------------
# Main CLI
# -----------------------------
# In generate_cards.py

 # In generate_cards.py

# In generate_cards.py

def main():
    parser = argparse.ArgumentParser(description="Generate draft flashcards from a URL or text.")
    parser.add_argument("--url", type=str, help="Wikipedia URL to scrape.")
    parser.add_argument("--topic", type=str, required=True, help="Name of the topic (e.g., 'Binary Search Tree').")
    parser.add_argument("--model_path", type=str, default="model_out/sft.pt", help="Path to the trained model checkpoint (.pt file).")
    parser.add_argument("--output_file", type=str, default="data/draft_flashcards.txt", help="File to save the generated draft cards.")
    args = parser.parse_args()

    CFG = TrainConfig()
    
    CFG.device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    print(f"[INFO] Using device: {CFG.device}")

    # 1. Load Tokenizer
    spm_model_file = f"{CFG.model_dir}/{CFG.spm_model}.model"
    if not os.path.exists(spm_model_file):
        print(f"[ERROR] Tokenizer model not found at {spm_model_file}. Run training first.")
        return
    sp = spm.SentencePieceProcessor(); sp.load(spm_model_file)

    # 2. Load Model
    if not os.path.exists(args.model_path):
        print(f"[ERROR] Trained model not found at {args.model_path}. Please train a model first.")
        return
    ckpt = torch.load(args.model_path, map_location=CFG.device, weights_only=True)
    model = TinyGPT(sp.get_piece_size()).to(CFG.device)
    model.load_state_dict(ckpt["model"])

    # 3. Get Source Text
    source_text = ""
    if args.url:
        source_text = scrape_wikipedia_article(args.url)
        if not source_text: return
    
    source_text_path = f"data/source_{args.topic.replace(' ', '_')}.txt"
    with open(source_text_path, "w", encoding="utf-8") as f:
        f.write(source_text)
    print(f"[INFO] Saved source text to {source_text_path}")

    # --- THIS IS THE NEW, IMPROVED PROMPT ---
    prompt = (
        "You are an expert at creating flashcards from a text. "
        "Here is an example:\n\n"
        "--- TEXT ---\n"
        "An array stores items at contiguous memory locations. This allows for O(1) random access but makes insertions and deletions O(n).\n\n"
        "--- FLASHCARDS ---\n"
        "Q: What is an array?\n"
        "A: A data structure that stores items at contiguous memory locations.\n"
        "Q: What is the time complexity for random access in an array?\n"
        "A: O(1) or constant time.\n\n"
        "Now, create flashcards for the following text:\n\n"
        f"--- TEXT ---\n{source_text[:2000]}\n\n"
        f"--- FLASHCARDS ---\n"
        "Q:" # We give the model the first "Q:" to get it started
    )
    # --- END OF PROMPT CHANGE ---
    
    generated_output = generate(sp, model, prompt, max_new_tokens=500)
    
    # 5. Save the output
    # We add the "Q:" back to the output since we used it in the prompt
    full_output = "Q:" + generated_output

    with open(args.output_file, "w", encoding="utf-8") as f:
        f.write("# Source URL: " + (args.url or "N/A") + "\n")
        f.write("# Topic: " + args.topic + "\n\n")
        f.write(full_output)
    
    print(f"[INFO] Saved generated draft flashcards to {args.output_file}")
    print("\n[NEXT STEP] Now, try running the convert_for_anki.py script again on the new output file.")
if __name__ == "__main__":
    main()