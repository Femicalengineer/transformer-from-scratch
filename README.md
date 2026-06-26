# Transformer-Based Chatbot from Scratch

**A portfolio project demonstrating deep understanding of the Transformer architecture and advanced PyTorch usage.**

This project is a complete, ground-up implementation of a Transformer-based sequence-to-sequence chatbot. Rather than using high-level libraries like Hugging Face, every component is built from first principles—including multi-head attention, positional encoding, layer normalization, and residual connections. This demonstrates not just knowledge of deep learning concepts, but the ability to implement them correctly.

## Overview

This project showcases a conversational AI system trained on the Cornell Movie Dialogs corpus, where a Transformer encoder-decoder architecture learns to generate contextual responses. The implementation covers:

- **Multi-Head Self-Attention**: Scaled dot-product attention with multiple parallel heads
- **Positional Encoding**: Sinusoidal/cosine encoding to preserve word order in sequences
- **Encoder-Decoder Architecture**: Encoder (self-attention) and decoder (self + cross-attention) stacks
- **Masked Attention**: Masking in decoder to prevent information leakage during training
- **Residual Connections & Layer Norm**: Stabilizing deep network training

## Skills Demonstrated

- ✅ **Transformer Architecture Mastery**: Complete understanding of attention mechanisms, encoder-decoder design, and attention scaling
- ✅ **Advanced PyTorch**: Custom `nn.Module` implementations, efficient tensor operations, gradient flow management
- ✅ **Deep Learning Theory**: Positional encoding, masking strategies, layer normalization, residual learning
- ✅ **Production-Quality Code**: Clean implementation, configurable hyperparameters
- ✅ **Data Engineering**: Text preprocessing, tokenization, vocabulary building, batch processing
- ✅ **Model Training**: Training loops, checkpointing, hyperparameter tuning, inference pipelines

## Why Build From Scratch?

While production systems use optimized libraries, building from scratch demonstrates:
- Deep understanding of how Transformers actually work internally
- Ability to debug and optimize complex neural architectures
- Knowledge to adapt models for novel use cases
- Problem-solving skills with mathematical concepts



## Project Structure

```
transformer-from-scratch/
├── README.md                          # This file
├── chatbot_script.ipynb              # Complete implementation with detailed explanations
├── cornell movie-dialogs corpus/     # Real-world conversational dataset
│   ├── movie_conversations.txt       # 220K conversation exchanges
│   └── movie_lines.txt               # Movie dialogue
├── pairs_encoded.json                # Preprocessed question-answer pairs
├── WORDMAP_corpus.json               # Vocabulary mapping
└── checkpoint_0.tar                  # Trained model weights
```

## Architecture Deep Dive

### Core Components

**1. Embeddings Layer**
   - Word embeddings (learned parameters) for vocabulary representation
   - Positional encoding (sin/cosine function) to inject sequence order information
   - Embedding dimension: 512 (matching attention head concatenation)

**2. Multi-Head Attention**
   - Implements scaled dot-product attention: `Attention(Q,K,V) = softmax(QK^T/√d_k)V`
   - 8 parallel attention heads to capture different representation subspaces
   - Linear projections to project queries, keys, values to lower dimensions

**3. Encoder Stack**
   - 6 identical layers (configurable)
   - Each layer: Multi-head self-attention → Feed-forward network
   - Residual connections
   - Layer normalization for training stability

**4. Decoder Stack**
   - 6 identical layers (configurable)
   - Each layer: Masked self-attention → Source-attention (attends to encoder) → Feed-forward
   - Future mask prevents attending to future positions during generation
   - Source-attention allows decoder to use encoder representations

**5. Feed-Forward Networks**
   - Expands to 2048 dimensions, then projects back to 512
   - ReLU activation function
   - Dropout for regularization


## References

- **Original Paper**: "Attention Is All You Need" - Vaswani et al. (2017) - https://arxiv.org/abs/1706.03762
- **Dataset**: Cornell Movie Dialogs Corpus - https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html
- **Framework**: PyTorch Documentation - https://pytorch.org/docs/stable/index.html
- **Tutorial Followed**: Udemy: The Complete Neural Networks Bootcamp - https://www.udemy.com/course/the-complete-neural-networks-bootcamp-theory-applications/
