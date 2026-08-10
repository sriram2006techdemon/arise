# ARISE

**Your own AI. Every layer written from scratch. Fully offline.**

ARISE is a complete, self-contained AI assistant that lives entirely on your
machine. There is no API key, no cloud, no telemetry, no pretrained weights
downloaded from anywhere. The autograd engine, the transformer, the tokenizer,
the trainer, the memory, the skills — all of it is plain Python you can read
in an afternoon. You train the brain on your own laptop, talk to it, teach it,
and watch it grow.

## The from-scratch inventory

| Layer | What it is |
|---|---|
| **Autograd engine** | A NumPy float32 reverse-mode automatic differentiation engine (`arise/autograd.py`) — the same idea that powers PyTorch, in one readable file. |
| **GPT transformer** | A decoder-only GPT (multi-head causal self-attention, MLP blocks, layernorm) built on that autograd engine (`arise/nn.py`). |
| **BPE tokenizer** | A byte-pair-encoding tokenizer trained on your own corpus — no tiktoken, no vocab files from the internet (`arise/tokenizer.py`). |
| **Adam trainer** | A hand-rolled Adam optimizer with a training loop, checkpointing, and resume support (`arise/train.py`). |
| **TF-IDF memory** | A pure-stdlib long-term memory that recalls facts you teach it, ranked by TF-IDF similarity. |
| **Skill router** | A deterministic skills layer (calculator with a hand-written parser, time/date, notes, and more) that answers reliably even before the neural net is trained. |
| **RAG loop** | Retrieval-augmented prompting: relevant memories are pulled into the GPT's context before it generates a reply. |

## Architecture

```
                 +---------------------+
   You --------> |   cli  /  ui        |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 |      Assistant      |
                 +----+------+----+----+
                      |      |    |
            +---------+   +--+--+ +---------+
            v             v     v           v
     +-------------+ +--------+ +---------------+
     | SkillRouter | | Memory | |   GPT brain   |
     | (stdlib)    | | TF-IDF | | (transformer) |
     +-------------+ +--------+ +-------+-------+
                                        |
                                        v
                                 +-------------+
                                 |  autograd   |
                                 | (NumPy AD)  |
                                 +-------------+
```

## Quickstart on Windows

**Easiest:** double-click `start.bat` (or run it in a terminal). It installs
numpy, builds the corpus, trains a first brain, and opens the chat UI — one
command, and every step is skipped if already done.

Prefer to drive it yourself? Do it in three steps:

1. Build the training corpus:

   ```bat
   python data/make_corpus.py
   ```

2. Train the brain (tokenizer + GPT, saved to `models/`):

   ```bat
   train.bat
   ```

3. Talk to it — terminal or browser:

   ```bat
   run.bat
   ```

   or

   ```bat
   ui.bat
   ```

The skills layer (calculator, time, notes, memory) works immediately, even
before step 2 finishes — the neural brain just joins the conversation once a
checkpoint exists in `models/`.

## How it learns over time

- **Chat, then teach.** Every conversation is logged. When you type `/learn`,
  your recent chats are folded into the corpus, and `train.bat --resume`
  continues training from the latest checkpoint — so the model keeps
  absorbing how *you* talk.
- **Tell it to remember.** Say `remember <fact>` and the fact goes straight
  into TF-IDF memory (`data/memory.json`). It is recalled instantly in future
  chats — no retraining needed.

## Honest scale notes

Let's be real: a model trained on a laptop with ~1M parameters chats simply.
It will form short sentences in the style of its corpus, follow the dialog
format, and surprise you occasionally — but it is **not GPT-4**, and nothing
trained in minutes on a CPU will be.

The path from "neat" to "greatest" is well understood, and every step of it
is open to you here:

1. **More corpus** — quality dialog data is the single biggest lever.
2. **Bigger `GPTConfig`** — raise `n_layer`, `n_embd`, and `block_size`.
3. **More steps** — longer training runs, resumed with `--resume`.
4. **GPU later** — the autograd engine is NumPy today; swapping in a GPU
   array backend is the natural next chapter.

## Config knobs

`train.bat` passes all flags through to the trainer:

| Flag | Meaning |
|---|---|
| `--steps` | Number of training steps to run. |
| `--dim` | Embedding width (`n_embd`). |
| `--layers` | Number of transformer layers (`n_layer`). |
| `--heads` | Number of attention heads (`n_head`). |
| `--block` | Context window length (`block_size`). |
| `--batch` | Batch size per step. |
| `--minutes` | Time budget — stop cleanly after this many minutes. |
| `--resume` | Continue from the latest checkpoint in `models/`. |

Example:

```bat
train.bat --layers 6 --dim 256 --block 256 --minutes 30 --resume
```

## Requirements

- **Python 3.10+** on Windows.
- **numpy** — the ONLY dependency. Everything else is the Python standard
  library.

```bat
pip install numpy
```

That's the whole stack. Now go train your AI.
