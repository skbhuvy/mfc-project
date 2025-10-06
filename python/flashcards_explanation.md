# Custom Flashcard Generator with GPT: Technical Overview

## Introduction

This Python script implements a complete pipeline for generating educational flashcards using a custom-trained GPT model. The system takes raw text files containing educational content, trains a small language model from scratch, fine-tunes it for flashcard generation, and exports the results in Anki-compatible format.

## Architecture Overview

The system follows a four-phase approach:
1. **Tokenization** - Prepares text for model consumption
2. **Pretraining** - Trains a base language model on the provided content
3. **Supervised Fine-tuning (SFT)** - Specializes the model for flashcard generation
4. **Generation** - Produces flashcards and exports them for study apps

## Configuration

The `TrainConfig` class centralizes all hyperparameters:
- **Model size**: 6 layers, 6 attention heads, 384 dimensions (relatively small for efficiency)
- **Training**: 5000 pretraining steps, 1500 fine-tuning steps
- **Context length**: 512 tokens maximum
- **Hardware detection**: Automatically uses CUDA/MPS/CPU as available

## Phase 1: Data Preparation

### Text Loading
- Reads all `.txt` files from the `./data/raw/` directory
- Performs basic cleanup (normalizing whitespace, removing excessive line breaks)
- Combines all texts into a single training corpus

### Tokenization with SentencePiece
The system uses **SentencePiece BPE** (Byte-Pair Encoding) with adaptive vocabulary sizing:
- Starts with 16,000 vocabulary size
- If training fails due to insufficient data, automatically reduces vocabulary
- Uses fallback sequence: 16K → 12K → 10K → 8K → down to 800 tokens
- BPE handles subword tokenization effectively for smaller datasets

## Phase 2: Model Architecture

### Transformer Components

**RMSNorm (Root Mean Square Normalization)**
- Simpler alternative to standard LayerNorm
- More computationally efficient while maintaining performance

**RoPE Multi-head Attention**
- **Rotary Position Embedding**: Encodes position information directly into attention weights
- **Causal masking**: Ensures proper autoregressive generation (left-to-right)
- **Multiple attention heads**: Allows the model to focus on different patterns simultaneously

**Feed-forward Networks**
- Standard MLP blocks with GELU activation
- 4x expansion ratio (384 → 1536 → 384 dimensions)

### TinyGPT Model
The complete model combines:
- Token embeddings + learned positional embeddings
- Stack of 6 transformer blocks
- Final normalization and language modeling head
- Approximately 10-50M parameters (much smaller than commercial models)

## Phase 3: Training Process

### Pretraining
- **Objective**: Next-token prediction on the raw corpus
- **Data preparation**: Creates overlapping sequences of 512 tokens
- **Optimization**: AdamW optimizer with cosine annealing schedule
- **Duration**: 5000 steps (adjustable based on corpus size)

This phase teaches the model general language understanding and domain knowledge from the provided texts.

### Supervised Fine-tuning (SFT)
- **Format**: Trains on prompt-completion pairs for flashcard generation
- **Template**: Uses a specific format to generate "Q: question\nA: answer" pairs
- **Topics**: Automatically extracts topics from the corpus content
- **Duration**: 1500 steps with lower learning rate (1e-4)

The fine-tuning specializes the general language model for the specific task of creating educational flashcards.

## Phase 4: Generation and Export

### Text Generation
- **Sampling strategy**: Uses temperature (0.8) and top-p (0.9) sampling for variety
- **Length control**: Generates up to 300 new tokens per prompt
- **Format**: Produces structured Q&A pairs following the trained template

### Flashcard Extraction
- **Parsing**: Uses regular expressions to extract Q&A pairs from generated text
- **Validation**: Ensures both question and answer content exist
- **Fallback**: Creates basic cards if generation fails

### Anki Export
- **Format**: Tab-separated values compatible with Anki import
- **Structure**: Question, Answer, Tags columns
- **File output**: Creates separate files per topic and combined file
- **HTML support**: Converts newlines to `<br>` tags for proper display

## Usage Modes

The script supports different execution phases:
- `--phase tokenize`: Only prepare the tokenizer
- `--phase pretrain`: Train the base model
- `--phase sft`: Fine-tune for flashcards
- `--phase gen`: Generate flashcards
- `--phase all`: Complete pipeline (default)

## Technical Considerations

**Memory Management**: The model is designed to run on consumer hardware with moderate GPU memory requirements.

**Scalability**: Vocabulary size automatically adjusts based on corpus size, making it suitable for small to medium datasets.

**Customization**: Topics can be specified via command line, allowing focus on specific subject areas.

**File Handling**: Requires manual conversion of PDFs/HTML to plain text files before processing.

This system demonstrates how to build a complete NLP pipeline from data preparation through model deployment, specifically tailored for educational content generation.