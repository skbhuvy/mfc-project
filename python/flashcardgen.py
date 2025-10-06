# dsa_flashcards_llm.py
# Tiny-from-scratch GPT for DSA flashcards + Anki export (with fixes).
# Put plain text files in ./data/raw/*.txt (convert HTML/PDF to .txt beforehand).

import os, math, random, re, json, argparse
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm

# -----------------------------
# Config
# -----------------------------
@dataclass
class TrainConfig:
    model_dir: str = "model_out"
    data_dir: str = "data"
    spm_vocab_size: int = 16000        # will auto-adjust downward if corpus is small
    spm_model: str = "spm_bpe"
    context_len: int = 512
    dim: int = 384                     # raise to 768/1024 if you have a strong GPU
    n_layers: int = 6
    n_heads: int = 6
    dropout: float = 0.1
    batch_size: int = 16
    lr: float = 3e-4
    warmup_steps: int = 200
    train_steps: int = 5000            # bump to 50k+ for quality
    seed: int = 42

CFG = TrainConfig()
CFG.device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")

os.makedirs(CFG.model_dir, exist_ok=True)
os.makedirs(CFG.data_dir, exist_ok=True)
os.makedirs(f"{CFG.data_dir}/raw", exist_ok=True)

random.seed(CFG.seed); np.random.seed(CFG.seed); torch.manual_seed(CFG.seed)

print(f"[INFO] Device: {CFG.device}")

# -----------------------------
# 0) Load corpus
# -----------------------------
def load_corpus_txt(globpat="data/raw/*.txt"):
    import glob
    texts = []
    for f in glob.glob(globpat):
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            t = fh.read()
            # basic cleanup
            t = re.sub(r"[ \t]+", " ", t)
            t = re.sub(r"\n{3,}", "\n\n", t)
            texts.append(t)
    return "\n\n".join(texts)

# -----------------------------
# 1) Train tokenizer (SentencePiece BPE) with auto vocab fallback
# -----------------------------
def ensure_tokenizer(corpus_txt, cfg=CFG):
    spm_prefix = f"{cfg.model_dir}/{cfg.spm_model}"
    spm_model_file = f"{spm_prefix}.model"
    if Path(spm_model_file).exists():
        sp = spm.SentencePieceProcessor()
        sp.load(spm_model_file)
        print(f"[INFO] Loaded tokenizer from {spm_model_file} (vocab={sp.get_piece_size()})")
        return sp

    tmp_file = f"{cfg.model_dir}/_corpus.txt"
    with open(tmp_file, "w", encoding="utf-8") as f:
        f.write(corpus_txt)

    # Try decreasing vocab sizes until training succeeds
    tried = []
    for vs in [cfg.spm_vocab_size, 12000, 10000, 8000, 6000, 5000, 4000, 3200, 2400, 2000, 1500, 1200, 1000, 800]:
        try:
            print(f"[INFO] Training SentencePiece vocab_size={vs} ...")
            spm.SentencePieceTrainer.Train(
                input=tmp_file,
                model_prefix=spm_prefix,
                vocab_size=vs,
                model_type="bpe",
                character_coverage=0.9995,
                input_sentence_size=2000000,
                shuffle_input_sentence=True,
                train_extremely_large_corpus=True
            )
            sp = spm.SentencePieceProcessor()
            sp.load(spm_model_file)
            print(f"[INFO] Tokenizer trained. Final vocab_size={sp.get_piece_size()}")
            return sp
        except Exception as e:
            tried.append(vs)
            print(f"[WARN] vocab_size={vs} failed: {e}")
    raise RuntimeError(f"SentencePiece training failed; tried vocab sizes: {tried}")

# -----------------------------
# 2) Tiny GPT model (fixed attention mask)
# -----------------------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * x * norm

class RoPEMultiheadAttention(nn.Module):
    """Causal MHA with rotary embeddings (fixed mask slicing)."""
    def __init__(self, d, n_heads, dropout=0.0, context_len=CFG.context_len):
        super().__init__()
        assert d % n_heads == 0
        self.nh = n_heads
        self.dk = d // n_heads
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.dropout = nn.Dropout(dropout)

        # Big mask once; always slice [:T, :T]
        mask = torch.tril(torch.ones(context_len, context_len))
        self.register_buffer("mask", mask.view(1, 1, context_len, context_len))

    def _rope(self, x):
        # x: (B, T, H, D)
        b,t,h,d = x.shape
        half = d//2
        freqs = torch.arange(half, device=x.device, dtype=torch.float32)
        theta = 10000 ** (-2*freqs/ d)
        pos = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(1)
        angles = pos * theta
        cos = torch.cos(angles)[None, :, None, :]
        sin = torch.sin(angles)[None, :, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        xr = torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)
        return xr

    def forward(self, x):
        B,T,D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nh, self.dk).permute(0,3,1,2,4)  # (B, H, T, 3, dk)
        q = qkv[:,:,:,0,:]  # (B,H,T,dk)
        k = qkv[:,:,:,1,:]
        v = qkv[:,:,:,2,:]

        # (B,T,H,dk) for rope -> transpose/reshape accordingly
        q = q.permute(0,2,1,3)  # (B,T,H,dk)
        k = k.permute(0,2,1,3)
        v = v.permute(0,2,1,3)

        q = self._rope(q)
        k = self._rope(k)

        # back to (B,H,T,dk)
        q = q.permute(0,2,1,3)
        k = k.permute(0,2,1,3)
        v = v.permute(0,2,1,3)

        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.dk)   # (B,H,T,T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))  # <-- fixed
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        y = att @ v                                            # (B,H,T,dk)
        y = y.transpose(1,2).contiguous().view(B,T,D)          # (B,T,D)
        y = self.proj(y)
        return y

class TransformerBlock(nn.Module):
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.attn = RoPEMultiheadAttention(d, n_heads, dropout, CFG.context_len)
        self.norm2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4*d),
            nn.GELU(),
            nn.Linear(4*d, d),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=CFG.dim, n_layers=CFG.n_layers, n_heads=CFG.n_heads,
                 context_len=CFG.context_len, dropout=CFG.dropout):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Parameter(torch.zeros(1, context_len, d))
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.context_len = context_len
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.tok(idx) + self.pos[:, :T, :]
        for blk in self.blocks: x = blk(x)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

# -----------------------------
# 3) Helpers
# -----------------------------
def encode(sp, text):
    return np.array(sp.encode(text, out_type=int), dtype=np.int64)

def decode(sp, ids):
    return sp.decode(ids.tolist())

def batchify(np_ids, ctx=CFG.context_len, bs=CFG.batch_size):
    """Yield batches of (x,y) sequences with NumPy stacking (fast, no warnings)."""
    n = len(np_ids) - ctx - 1
    if n <= 0:
        raise ValueError(f"Corpus too small for context_len={ctx}. Add more text or reduce context_len.")
    while True:
        ix = np.random.randint(0, n, size=bs)
        X = np.stack([np_ids[i:i+ctx] for i in ix], axis=0)
        Y = np.stack([np_ids[i+1:i+ctx+1] for i in ix], axis=0)
        yield torch.from_numpy(X).long(), torch.from_numpy(Y).long()

# -----------------------------
# 4) Train base model
# -----------------------------
def train_base(sp, corpus_txt, cfg=CFG):
    ids = encode(sp, corpus_txt)
    model = TinyGPT(sp.get_piece_size(), d=cfg.dim, n_layers=cfg.n_layers,
                    n_heads=cfg.n_heads, context_len=cfg.context_len,
                    dropout=cfg.dropout).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train_steps)
    gen = batchify(ids, cfg.context_len, cfg.batch_size)
    model.train()
    pbar = tqdm(range(cfg.train_steps), desc="Pretrain")
    for step in pbar:
        x,y = next(gen)
        x,y = x.to(cfg.device), y.to(cfg.device)
        _, loss = model(x,y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step+1) % 250 == 0:
            pbar.set_postfix(loss=float(loss))
    torch.save({"model": model.state_dict(),
                "cfg": cfg.__dict__,
                "spm_model": f"{cfg.model_dir}/{cfg.spm_model}.model"},
               f"{cfg.model_dir}/base.pt")
    print(f"[INFO] Saved base model to {cfg.model_dir}/base.pt")
    return model

# -----------------------------
# 5) SFT dataset (flashcard style)
# -----------------------------
FLASH_PROMPT = (
"Generate short DSA flashcards as lines in the format:\n"
"Q: <question>\nA: <answer>\n"
"Guidelines: Prefer definitions, properties, time/space complexity, use-cases, edge-cases. Keep answers crisp.\n"
"Topic: {topic}\n---\n"
)

def make_sft_pairs(corpus_txt, topics=("Arrays", "Linked List", "Stacks", "Queues", "Trees", "Binary Search Tree", "Heaps", "Hashing", "Graphs", "Dynamic Programming", "Sorting", "Searching")):
    pairs = []
    for t in topics:
        prompt = FLASH_PROMPT.format(topic=t)
        bullets = re.findall(rf"(?:{t}.*?)(?:\.\s|\n)", corpus_txt, flags=re.IGNORECASE)[:20]
        if not bullets:
            bullets = [f"{t}: definition, operations, time complexity, use cases."]
        answers = []
        for i, b in enumerate(bullets[:10]):
            q = re.sub(r"\s+", " ", f"What is {t}?") if i == 0 else f"{t}: common operations and time?"
            a = re.sub(r"\s+", " ", b.strip())[:200]
            answers.append(f"Q: {q}\nA: {a}")
        target = "\n".join(answers) + "\n"
        pairs.append((prompt, target))
    random.shuffle(pairs)
    return pairs

def pack_sft(sp, pairs):
    BOS = sp.bos_id() if sp.bos_id() != -1 else sp.piece_to_id("<s>")
    EOS = sp.eos_id() if sp.eos_id() != -1 else sp.piece_to_id("</s>")
    if BOS == -1: BOS = 1
    if EOS == -1: EOS = 2
    ids = []
    for prompt, target in pairs:
        ids += [BOS] + sp.encode(prompt, out_type=int) + sp.encode(target, out_type=int) + [EOS]
    return np.array(ids, dtype=np.int64)

def sft_train(sp, base_model, pairs, steps=1500):
    ids = pack_sft(sp, pairs)
    gen = batchify(ids, CFG.context_len, CFG.batch_size)
    model = base_model
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    pbar = tqdm(range(steps), desc="SFT")
    model.train()
    for i in pbar:
        x,y = next(gen); x,y = x.to(CFG.device), y.to(CFG.device)
        _, loss = model(x,y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i+1) % 200 == 0:
            pbar.set_postfix(loss=float(loss))
    torch.save({"model": model.state_dict()}, f"{CFG.model_dir}/sft.pt")
    print(f"[INFO] Saved SFT model to {CFG.model_dir}/sft.pt")
    return model

# -----------------------------
# 6) Generation + parsing to Q/A + Anki export
# -----------------------------
@torch.no_grad()
def generate(sp, model, prompt, max_new_tokens=300, temperature=0.8, top_p=0.9):
    model.eval()
    ids = torch.tensor([sp.encode(prompt, out_type=int)], device=CFG.device).long()
    for _ in range(max_new_tokens):
        idx_cond = ids[:, -CFG.context_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        probs = F.softmax(logits, dim=-1)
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
    for m in re.finditer(r"Q:\s*(.+?)\nA:\s*(.+?)(?:\n|$)", text, flags=re.IGNORECASE|re.DOTALL):
        q = m.group(1).strip()
        a = m.group(2).strip()
        if q and a:
            cards.append((q, a))
    return cards

def export_anki(cards, out_path="anki_dsa.txt", tag="DSA"):
    with open(out_path, "w", encoding="utf-8") as f:
        for q,a in cards:
            a = a.replace("\t"," ").replace("\n","<br>")
            q = q.replace("\t"," ").replace("\n"," ")
            f.write(f"{q}\t{a}\t{tag}\n")
    print(f"[INFO] Wrote {out_path} with {len(cards)} cards")

# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, default="all", choices=["all","tokenize","pretrain","sft","gen"])
    parser.add_argument("--topics", type=str, default="Arrays,Linked List,Stacks,Queues,Trees,Graphs,Dynamic Programming,Hashing,Heaps,Binary Search,Sorting")
    args = parser.parse_args()

    # Load/prepare corpus
    corpus = load_corpus_txt()
    if len(corpus) < 10000:
        print("[ERROR] Not enough text. Convert PDF/HTML to .txt and drop into ./data/raw/*.txt (at least ~10k characters).")
        return

    # Tokenizer
    sp = ensure_tokenizer(corpus)

    # Model (load or train)
    model_path_base = f"{CFG.model_dir}/base.pt"
    model_path_sft  = f"{CFG.model_dir}/sft.pt"

    if args.phase in ("all","pretrain","tokenize"):
        model = train_base(sp, corpus)
    else:
        ckpt = torch.load(model_path_base, map_location=CFG.device)
        model = TinyGPT(sp.get_piece_size(), d=CFG.dim, n_layers=CFG.n_layers, n_heads=CFG.n_heads,
                        context_len=CFG.context_len, dropout=CFG.dropout).to(CFG.device)
        model.load_state_dict(ckpt["model"])

    if args.phase in ("all","sft"):
        topics = [t.strip() for t in args.topics.split(",") if t.strip()]
        pairs = make_sft_pairs(corpus, topics)
        model = sft_train(sp, model, pairs, steps=1500)

    if args.phase in ("all","gen"):
        topics = [t.strip() for t in args.topics.split(",") if t.strip()]
        all_cards = []
        for t in topics:
            prompt = FLASH_PROMPT.format(topic=t) + "---\n"
            out = generate(sp, model, prompt, max_new_tokens=400)
            cards = extract_cards(out)
            if not cards:
                cards = [
                    (f"What is {t}?", f"A brief definition and key operations of {t}."),
                    (f"{t}: typical time complexities?", "Summarize insert/search/delete; best/avg/worst if relevant."),
                ]
            trimmed = []
            for q,a in cards:
                a = re.sub(r"\s+", " ", a)
                if len(a) > 400: a = a[:400] + "..."
                trimmed.append((q,a))
            tag = "DSA_" + re.sub(r"[^A-Za-z0-9]+","_", t)
            export_anki(trimmed, out_path=f"anki_{tag}.txt", tag=tag)
            all_cards.extend(trimmed)
        export_anki(all_cards, out_path="anki_dsa.txt", tag="DSA")

if __name__ == "__main__":
    main()
