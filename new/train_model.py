# train_model.py
# Contains all the code for the model architecture, tokenization, pre-training,
# and high-quality fine-tuning.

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
# Config (Unchanged)
# -----------------------------
@dataclass
class TrainConfig:
    model_dir: str = "model_out"
    data_dir: str = "data"
    spm_vocab_size: int = 16000
    spm_model: str = "spm_bpe"
    context_len: int = 512
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 8
    dropout: float = 0.1
    batch_size: int = 16
    lr: float = 3e-4
    train_steps: int = 5000
    seed: int = 42

CFG = TrainConfig()
CFG.device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
os.makedirs(CFG.model_dir, exist_ok=True); os.makedirs(f"{CFG.data_dir}/raw", exist_ok=True)
random.seed(CFG.seed); np.random.seed(CFG.seed); torch.manual_seed(CFG.seed)
print(f"[INFO] Device: {CFG.device}")


# -----------------------------
# Tokenizer & Data Loading (Unchanged)
# -----------------------------
def load_corpus_txt(globpat="data/raw/*.txt"):
    import glob
    texts = []
    for f in glob.glob(globpat):
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            t = fh.read()
            t = re.sub(r"[ \t]+", " ", t); t = re.sub(r"\n{3,}", "\n\n", t)
            texts.append(t)
    return "\n\n".join(texts)

def ensure_tokenizer(corpus_txt, cfg=CFG):
    # This function remains the same as the original.
    spm_prefix = f"{cfg.model_dir}/{cfg.spm_model}"
    spm_model_file = f"{spm_prefix}.model"
    if Path(spm_model_file).exists():
        sp = spm.SentencePieceProcessor(); sp.load(spm_model_file)
        print(f"[INFO] Loaded tokenizer from {spm_model_file}")
        return sp
    # (The rest of the training logic is identical)
    tmp_file = f"{cfg.model_dir}/_corpus.txt"
    with open(tmp_file, "w", encoding="utf-8") as f: f.write(corpus_txt)
    for vs in [cfg.spm_vocab_size, 12000, 8000, 4000, 2000, 1000]:
        try:
            print(f"[INFO] Training SentencePiece vocab_size={vs} ...")
            spm.SentencePieceTrainer.Train(
                input=tmp_file, model_prefix=spm_prefix, vocab_size=vs, model_type="bpe",
                character_coverage=0.9995, input_sentence_size=2000000,
                shuffle_input_sentence=True, train_extremely_large_corpus=True
            )
            sp = spm.SentencePieceProcessor(); sp.load(spm_model_file)
            print(f"[INFO] Tokenizer trained. Final vocab_size={sp.get_piece_size()}")
            return sp
        except Exception as e: print(f"[WARN] vocab_size={vs} failed: {e}")
    raise RuntimeError("SentencePiece training failed.")


# -----------------------------
# Model Architecture (IMPROVED)
# -----------------------------
# RMSNorm and RoPEMultiheadAttention classes are unchanged.
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * x * norm

class RoPEMultiheadAttention(nn.Module):
    # This class remains the same as the original.
    def __init__(self, d, n_heads, dropout=0.0, context_len=CFG.context_len):
        super().__init__(); assert d % n_heads == 0; self.nh = n_heads
        self.dk = d // n_heads; self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False); self.dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(context_len, context_len))
        self.register_buffer("mask", mask.view(1, 1, context_len, context_len))
    def _rope(self, x):
        b,t,h,d = x.shape; half = d//2
        freqs = torch.arange(half, device=x.device, dtype=torch.float32)
        theta = 10000 ** (-2*freqs/ d)
        pos = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(1)
        angles = pos * theta; cos = torch.cos(angles)[None, :, None, :]
        sin = torch.sin(angles)[None, :, None, :]; x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1*cos - x2*sin, x1*sin + x2*cos], dim=-1)
    def forward(self, x):
        B,T,D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nh, self.dk).permute(0,3,1,2,4)
        q, k, v = qkv[:,:,:,0,:], qkv[:,:,:,1,:], qkv[:,:,:,2,:]
        q = self._rope(q.permute(0,2,1,3)).permute(0,2,1,3)
        k = self._rope(k.permute(0,2,1,3)).permute(0,2,1,3)
        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.dk)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1); att = self.dropout(att); y = att @ v
        y = y.transpose(1,2).contiguous().view(B,T,D); return self.proj(y)

class TransformerBlock(nn.Module):
    # This class remains the same as the original.
    def __init__(self, d, n_heads, dropout):
        super().__init__(); self.norm1 = RMSNorm(d)
        self.attn = RoPEMultiheadAttention(d, n_heads, dropout, CFG.context_len)
        self.norm2 = RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d), nn.Dropout(dropout))
    def forward(self, x):
        x = x + self.attn(self.norm1(x)); x = x + self.mlp(self.norm2(x)); return x

class TinyGPT(nn.Module):
    # *** CHANGE: Removed the redundant self.pos absolute positional embedding ***
    def __init__(self, vocab_size, d=CFG.dim, n_layers=CFG.n_layers, n_heads=CFG.n_heads,
                 context_len=CFG.context_len, dropout=CFG.dropout):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        # self.pos = nn.Parameter(torch.zeros(1, context_len, d)) # <-- REMOVED
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads, dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.context_len = context_len
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        if isinstance(m, nn.Embedding): nn.init.normal_(m.weight, std=0.02)
    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.tok(idx) # <-- NO LONGER ADDING self.pos
        for blk in self.blocks: x = blk(x)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

# -----------------------------
# Training Functions
# -----------------------------
def batchify(np_ids, ctx=CFG.context_len, bs=CFG.batch_size):
    # This function remains the same as the original.
    n = len(np_ids) - ctx - 1; assert n > 0
    while True:
        ix = np.random.randint(0, n, size=bs)
        X = np.stack([np_ids[i:i+ctx] for i in ix], axis=0)
        Y = np.stack([np_ids[i+1:i+ctx+1] for i in ix], axis=0)
        yield torch.from_numpy(X).long(), torch.from_numpy(Y).long()

def train_base(sp, corpus_txt, cfg=CFG):
    # This function remains the same as the original.
    print("[INFO] Starting pre-training...")
    ids = np.array(sp.encode(corpus_txt, out_type=int), dtype=np.int64)
    model = TinyGPT(sp.get_piece_size()).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    gen = batchify(ids, cfg.context_len, cfg.batch_size)
    model.train()
    pbar = tqdm(range(cfg.train_steps), desc="Pretrain")
    for step in pbar:
        x,y = next(gen); x,y = x.to(cfg.device), y.to(cfg.device)
        _, loss = model(x,y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step+1) % 250 == 0: pbar.set_postfix(loss=float(loss))
    torch.save({"model": model.state_dict()}, f"{cfg.model_dir}/base.pt")
    print(f"[INFO] Saved base model to {cfg.model_dir}/base.pt")
    return model

def train_sft_from_jsonl(sp, base_model, jsonl_path: str, steps=500, sft_lr=5e-5):
    """
    NEW: Fine-tunes a model from a high-quality JSONL dataset.
    Each line in the file should be a JSON object: {"question": "...", "answer": "..."}
    """
    print(f"[INFO] Starting SFT from {jsonl_path}...")
    
    # 1. Load and format the high-quality data
    BOS, EOS = sp.bos_id(), sp.eos_id()
    all_ids = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            q_ids = sp.encode(f"Q: {item['question']}\nA: ", out_type=int)
            a_ids = sp.encode(item['answer'], out_type=int)
            # Combine into a single sequence for training
            all_ids.extend([BOS] + q_ids + a_ids + [EOS])
    
    ids = np.array(all_ids, dtype=np.int64)
    if len(ids) < CFG.context_len + 1:
        raise ValueError("SFT dataset is too small for the context length. Add more Q&A pairs.")

    # 2. Setup model and optimizer
    gen = batchify(ids, CFG.context_len, CFG.batch_size)
    model = base_model.to(CFG.device)
    opt = torch.optim.AdamW(model.parameters(), lr=sft_lr)
    model.train()

    # 3. Training loop
    pbar = tqdm(range(steps), desc="SFT")
    for i in pbar:
        x,y = next(gen); x,y = x.to(CFG.device), y.to(CFG.device)
        _, loss = model(x,y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i+1) % 100 == 0: pbar.set_postfix(loss=float(loss))
            
    torch.save({"model": model.state_dict()}, f"{CFG.model_dir}/sft.pt")
    print(f"[INFO] Saved SFT model to {CFG.model_dir}/sft.pt")
    return model

# -----------------------------
# Main CLI
# -----------------------------
# In train_model.py

def main():
    parser = argparse.ArgumentParser(description="Train a tiny GPT model.")
    parser.add_argument("--phase", type=str, required=True, choices=["pretrain", "sft"], help="Training phase to run.")
    parser.add_argument("--sft_file", type=str, default="data/linkedlist_gold.jsonl", help="Path to the JSONL file for SFT.")
    # --- ADDED sft_steps argument ---
    parser.add_argument("--sft_steps", type=int, default=1500, help="Number of steps for SFT.")
    args = parser.parse_args()

    corpus = load_corpus_txt()
    if len(corpus) < 10000 and args.phase == "pretrain":
        print("[ERROR] Not enough text in data/raw/*.txt for pre-training.")
        return

    sp = ensure_tokenizer(corpus)
    
    model_path_base = f"{CFG.model_dir}/base.pt"
    if not Path(model_path_base).exists() and args.phase == "sft":
        print(f"[ERROR] Base model not found at {model_path_base}. Run --phase pretrain first.")
        return

    if args.phase == "pretrain":
        train_base(sp, corpus)
    
    elif args.phase == "sft":
        if not Path(args.sft_file).exists():
            print(f"[ERROR] SFT data file not found at {args.sft_file}.")
            return
            
        ckpt = torch.load(model_path_base, map_location=CFG.device, weights_only=True)
        model = TinyGPT(sp.get_piece_size()).to(CFG.device)
        model.load_state_dict(ckpt["model"])
        
        # --- Use the new sft_steps argument ---
        train_sft_from_jsonl(sp, model, args.sft_file, steps=args.sft_steps)
if __name__ == "__main__":
    main()