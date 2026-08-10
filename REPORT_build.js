// Build the ARISE micro-project report (.docx).
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, TabStopType, TabStopPosition,
  TableOfContents, HeadingLevel, BorderStyle, WidthType, ShadingType,
  VerticalAlign, PageNumber, PageBreak,
} = require("docx");

const CONTENT_W = 9360;            // US Letter, 1" margins
const ACCENT = "5B2A86";           // violet
const CODE_BG = "F4F2F8";
const HEAD_BG = "5B2A86";

// ---- helpers ---------------------------------------------------------------
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const h3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });

function p(text, opts = {}) {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({
    children: runs,
    alignment: opts.center ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
    spacing: { after: 140, line: 276 },
  });
}
const bold = (t) => new TextRun({ text: t, bold: true });
const ital = (t) => new TextRun({ text: t, italics: true });

function bullet(text, level = 0) {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ numbering: { reference: "bullets", level }, children: runs,
    spacing: { after: 60, line: 264 }, alignment: AlignmentType.JUSTIFIED });
}
function numItem(text, ref = "nums") {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs,
    spacing: { after: 60, line: 264 } });
}

// code block: a single-cell bordered table of shaded Consolas lines
function code(src) {
  const lines = src.replace(/\t/g, "    ").split("\n");
  const paras = lines.map((ln) => new Paragraph({
    children: [new TextRun({ text: ln === "" ? " " : ln, font: "Consolas", size: 16 })],
    shading: { type: ShadingType.CLEAR, fill: CODE_BG },
    spacing: { after: 0, line: 240 },
  }));
  const leftB = { style: BorderStyle.SINGLE, size: 18, color: ACCENT };
  const thin = { style: BorderStyle.SINGLE, size: 2, color: "DDDDDD" };
  return [new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: [CONTENT_W],
    borders: { top: thin, bottom: thin, right: thin, left: leftB,
      insideHorizontal: thin, insideVertical: thin },
    rows: [new TableRow({ children: [new TableCell({
      width: { size: CONTENT_W, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: CODE_BG },
      margins: { top: 60, bottom: 60, left: 160, right: 100 },
      children: paras,
    })] })],
  })];
}
function caption(t) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
    children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })] });
}

function cell(content, { w, head = false, fill, bold: b = false, align } = {}) {
  const paras = (Array.isArray(content) ? content : [content]).map((c) =>
    new Paragraph({
      alignment: align || (head ? AlignmentType.CENTER : AlignmentType.LEFT),
      spacing: { after: 0, line: 252 },
      children: [new TextRun({ text: String(c), bold: head || b, color: head ? "FFFFFF" : "000000", size: 19 })],
    }));
  return new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: head ? HEAD_BG : (fill || "FFFFFF") },
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    verticalAlign: VerticalAlign.CENTER,
    children: paras,
  });
}
function table(headers, rows, widths) {
  const border = { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" };
  const borders = { top: border, bottom: border, left: border, right: border,
    insideHorizontal: border, insideVertical: border };
  const headRow = new TableRow({ tableHeader: true,
    children: headers.map((hh, i) => cell(hh, { w: widths[i], head: true })) });
  const bodyRows = rows.map((r, ri) => new TableRow({
    children: r.map((c, i) => cell(c, { w: widths[i], fill: ri % 2 ? "F6F4FA" : "FFFFFF",
      align: i === 0 ? AlignmentType.LEFT : undefined })),
  }));
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths,
    borders, rows: [headRow, ...bodyRows] });
}
const space = (after = 120) => new Paragraph({ text: "", spacing: { after } });

// ===========================================================================
//  FRONT MATTER
// ===========================================================================
const titlePage = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 60 },
    children: [new TextRun({ text: "MICRO-PROJECT REPORT", bold: true, size: 32, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 },
    children: [new TextRun({ text: "Submitted in partial fulfilment of the course requirements", size: 20, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 },
    children: [new TextRun({ text: "ARISE", bold: true, size: 72, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "A Fully-Offline AI Assistant Built From Scratch", bold: true, size: 30 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 480 },
    children: [new TextRun({ text: "An autograd engine, a GPT transformer, and a BPE tokenizer\nimplemented in pure Python + NumPy, with no pre-trained weights and no internet", size: 22, italics: true, color: "444444" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 },
    border: { top: { style: BorderStyle.SINGLE, size: 6, color: ACCENT, space: 8 } },
    children: [new TextRun({ text: "", size: 2 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 40 },
    children: [new TextRun({ text: "Submitted by", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "Sriram", bold: true, size: 26 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: "Department of Computer Science & Engineering", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "Academic Year 2025 - 2026", size: 22 })] }),
  new Paragraph({ children: [new PageBreak()] }),
];

const declaration = [
  h1("Abstract"),
  p([bold("ARISE"), new TextRun(" (a recursive nod to “ARISE: a Reasoning Intelligence, Self-grown Entirely”) is a complete, self-contained conversational AI system that runs entirely on a personal laptop with no internet connection, no API key, no cloud service, and no pre-trained model downloaded from anywhere. Every layer of the machine-learning stack normally supplied by a framework such as PyTorch or TensorFlow has instead been re-implemented by hand on top of nothing but NumPy arrays.")]),
  p([new TextRun("The system contains a reverse-mode automatic-differentiation engine, a decoder-only GPT transformer (multi-head causal self-attention, GELU feed-forward blocks, layer normalisation and a weight-tied language-model head), a byte-level Byte-Pair-Encoding tokenizer, a hand-written Adam optimiser with a warm-up / cosine learning-rate schedule and gradient clipping, a checkpointing subsystem, a TF-IDF long-term memory, a deterministic skills layer (including a hand-written arithmetic-expression parser that uses no "), ital("eval"), new TextRun("), and a retrieval-augmented orchestrator that ties them together behind both a command-line and a web user interface.")]),
  p([new TextRun("The neural core was verified by numerical gradient-checking of all eight differentiable operations, by an overfitting sanity test (training loss driven from 3.708 to 0.0045), and by an end-to-end training run on a synthetically-generated 1.7 MB conversational corpus of 595,001 tokens, producing a ≈2.0-million-parameter model that converses in its persona, follows the dialogue format, and is taught new facts at runtime. The full implementation is approximately 3,070 lines of original Python across thirteen modules. This report documents the motivation, design, implementation and evaluation of the system.")]),
  space(60),
  p([bold("Keywords: "), new TextRun("automatic differentiation, transformer, GPT, byte-pair encoding, language model, Adam optimiser, retrieval-augmented generation, offline AI, NumPy, from scratch.")]),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Table of Contents")] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  CHAPTER 1 — INTRODUCTION
// ===========================================================================
const ch1 = [
  h1("1. Introduction"),
  h2("1.1 Overview"),
  p("Artificial intelligence has, in the space of a few years, become something most people interact with daily — yet almost always through a browser tab pointed at a giant data centre owned by a handful of companies. The model weights are secret, the training data is secret, the computation happens on hardware the user will never see, and the moment the network connection drops, the “intelligence” vanishes. For a student trying to actually understand how these systems work, this is the worst possible situation: the most important technology of the era is also the most opaque."),
  p("ARISE is a direct response to that opacity. It is a small but genuinely complete AI assistant in which every single component — from the multiplication of two matrices and the calculus that flows gradients back through them, all the way up to the chat window in the browser — is code that lives in this project and can be read in an afternoon. Nothing is imported from a machine-learning framework. There is no call to a remote model. The system is trained, stored and run on one laptop."),
  p([new TextRun("The name reflects the goal: a small intelligence that "), ital("arises"), new TextRun(" from raw arrays, and that the user can grow over time by talking to it and retraining. The project deliberately favours understandability over raw capability — it is far more valuable, pedagogically, to own a tiny model you completely understand than to rent a huge one you cannot inspect.")]),
  h2("1.2 Problem Statement"),
  p("Mainstream conversational AI is powerful but suffers from four structural limitations for a learner or a privacy-conscious user:"),
  bullet([bold("Opacity — "), new TextRun("the model is a black box; its internals cannot be studied, modified, or even seen.")]),
  bullet([bold("Dependence — "), new TextRun("it requires constant internet access, an account, and usually payment; it stops working offline.")]),
  bullet([bold("Privacy — "), new TextRun("every message is transmitted to and processed by a third party.")]),
  bullet([bold("Non-ownership — "), new TextRun("the user can never truly possess, archive, or personalise the underlying model.")]),
  p("The problem this project addresses is therefore: Is it possible to build a working, end-to-end conversational AI — tokenizer, neural network, training, inference and user interface — entirely from first principles, using only a general-purpose numerical library, such that it runs offline on commodity hardware and is completely transparent and owned by its user?"),
  h2("1.3 Objectives"),
  numItem("To implement a reverse-mode automatic-differentiation engine over NumPy capable of training neural networks, and to verify its correctness against numerical gradients."),
  numItem("To implement a decoder-only GPT transformer (self-attention, MLP, layer-norm, weight-tied head) on top of that engine."),
  numItem("To implement a byte-level Byte-Pair-Encoding tokenizer that is lossless on arbitrary input and trains on a user-supplied corpus."),
  numItem("To implement a training pipeline — Adam optimiser, learning-rate schedule, gradient clipping, batching, checkpointing and resuming."),
  numItem("To provide useful, reliable functionality immediately via a deterministic skills layer and a long-term memory, independent of the neural model."),
  numItem("To integrate everything behind a single orchestrator with command-line and browser interfaces, and to make the system improve over time from its own conversations."),
  numItem("To accomplish all of the above with exactly one third-party dependency (NumPy) and zero network access."),
  h2("1.4 Scope"),
  p("The project covers the entire lifecycle of a small language model: data synthesis, tokenization, model definition, training, checkpointing, inference/generation, and a conversational front end, plus auxiliary non-neural capabilities (arithmetic, memory, notes, file search, system information). It is explicitly scoped to a model size that trains in minutes on a CPU (on the order of one to two million parameters); it is not, and does not claim to be, competitive with billion-parameter commercial models. The value is in completeness and transparency across the whole stack, not in raw benchmark performance."),
  h2("1.5 Organisation of the Report"),
  p("The remainder of this report is organised as follows. Chapter 2 surveys the relevant background and existing systems and contrasts them with ARISE. Chapter 3 presents the requirements, the overall architecture and the design of each module. Chapter 4 details the implementation with key code and algorithms. Chapter 5 describes the testing methodology and presents results. Chapter 6 concludes and outlines future scope."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  CHAPTER 2 — LITERATURE SURVEY
// ===========================================================================
const ch2 = [
  h1("2. Literature Survey"),
  p("This chapter reviews the key ideas ARISE builds upon, surveys representative existing systems across the spectrum from cloud giants to educational projects, and positions ARISE relative to them."),
  h2("2.1 Background Concepts"),
  h3("2.1.1 Automatic Differentiation"),
  p("Training a neural network means minimising a loss by gradient descent, which requires the gradient of the loss with respect to every parameter. Reverse-mode automatic differentiation (back-propagation) computes all these gradients in a single backward pass over the computation graph by repeatedly applying the chain rule. Frameworks such as PyTorch and TensorFlow are, at their core, automatic-differentiation engines. ARISE re-implements this idea in roughly 330 lines: each operation records how to push a gradient to its inputs, and a topological traversal of the graph runs them in reverse."),
  h3("2.1.2 The Transformer and GPT"),
  p("The Transformer architecture (Vaswani et al., 2017, “Attention Is All You Need”) replaced recurrence with self-attention, allowing every position in a sequence to attend to every other position. The GPT family (Radford et al.) uses a decoder-only, causally-masked variant trained to predict the next token. This single objective — next-token prediction — is what ARISE’s neural core implements, at miniature scale."),
  h3("2.1.3 Sub-word Tokenization (BPE)"),
  p("Language models operate on integer token ids, not raw text. Byte-Pair Encoding starts from a base alphabet and greedily merges the most frequent adjacent pair repeatedly, learning a vocabulary of sub-word units. Operating at the byte level (256 base symbols) guarantees that any input — any language, any emoji, any binary — can be encoded with no “unknown” token. ARISE implements byte-level BPE training and encoding from scratch."),
  h3("2.1.4 Retrieval-Augmented Generation"),
  p("A small model cannot memorise facts reliably. Retrieval-Augmented Generation (RAG) addresses this by retrieving relevant information from an external store and injecting it into the model’s context before generation. ARISE implements a lightweight RAG loop: a from-scratch TF-IDF memory surfaces facts the user has taught it, and these are prepended to the prompt."),
  h2("2.2 Existing Systems"),
  p("Existing conversational AI systems can be grouped into three tiers, each with characteristic trade-offs."),
  h3("2.2.1 Cloud-scale commercial models"),
  p([new TextRun("Systems such as OpenAI’s GPT-4, Anthropic’s Claude and Google’s Gemini are extraordinarily capable. They are, however, closed-weight, run only in remote data centres, require continuous connectivity and an account, and are impossible to inspect or own. They represent the opposite end of the design space from ARISE on every axis except capability.")]),
  h3("2.2.2 Local open-weight runners"),
  p([new TextRun("Tools such as Ollama, llama.cpp and LM Studio run open-weight models (Llama, Mistral, Qwen, etc.) locally and offline, which solves privacy and dependence. However, the model weights are still pre-trained by a large organisation on undisclosed data and downloaded as opaque multi-gigabyte binaries; the user runs the model but neither builds nor understands it, and cannot train one from nothing. The inference engines themselves are large C++/CUDA code-bases.")]),
  h3("2.2.3 Educational from-scratch projects"),
  p([new TextRun("Projects such as Andrej Karpathy’s "), ital("micrograd"), new TextRun(" (a tiny scalar autograd engine), "), ital("nanoGPT"), new TextRun(" (a minimal but PyTorch-based GPT) and "), ital("minBPE"), new TextRun(" (a clean BPE implementation) are the closest in spirit to ARISE and were a conceptual inspiration. Each, however, isolates one piece: micrograd does autograd but not a real transformer; nanoGPT is a full GPT but depends entirely on PyTorch for its tensors and autograd; minBPE is only the tokenizer. None is a complete, integrated, framework-free assistant with training, memory, skills and a UI.")]),
  h2("2.3 Comparison: Existing Systems vs. ARISE"),
  table(
    ["Dimension", "Cloud models (GPT-4/Claude)", "Local runners (Ollama)", "ARISE (this project)"],
    [
      ["Runs offline", "No", "Yes", "Yes"],
      ["Pre-trained weights", "Yes (secret)", "Yes (downloaded)", "No — trained by user"],
      ["Framework dependency", "Massive", "Large (C++/CUDA)", "NumPy only"],
      ["Autograd written here", "No", "No", "Yes"],
      ["Transformer written here", "No", "No", "Yes"],
      ["Tokenizer written here", "No", "No", "Yes"],
      ["User can inspect all code", "No", "Partly", "Yes (≈3,070 lines)"],
      ["User owns the model", "No", "Partly", "Fully"],
      ["Raw capability", "Very high", "High", "Modest (by design)"],
      ["Privacy", "Low", "High", "Total (local)"],
    ],
    [2200, 2520, 2320, 2320]
  ),
  caption("Table 2.1 — ARISE trades raw capability for total transparency, ownership and independence."),
  h2("2.4 Identified Gap and Motivation"),
  p("The survey reveals a clear gap. Capability and transparency are, in practice, inversely correlated across existing systems: the most capable systems are the least transparent, and the most transparent educational projects are fragmentary rather than complete. There is no widely-known system that is simultaneously (a) complete and integrated, (b) entirely framework-free, and (c) trainable from zero on a laptop. ARISE occupies exactly this gap. Its motivation is pedagogical and philosophical rather than competitive: to demonstrate that the full modern language-model stack can be understood and owned, end to end, by one student on one machine."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  CHAPTER 3 — SYSTEM ANALYSIS & DESIGN
// ===========================================================================
const ch3 = [
  h1("3. System Analysis & Design"),
  h2("3.1 Requirement Analysis"),
  h3("3.1.1 Functional Requirements"),
  numItem("The system shall train a tokenizer and a language model from a plain-text corpus with no external data."),
  numItem("The system shall generate text continuations / chat replies from a trained model."),
  numItem("The system shall save and resume training from checkpoints."),
  numItem("The system shall answer arithmetic, time/date, system-information and file-search queries deterministically, without the model."),
  numItem("The system shall store and recall user-taught facts (long-term memory) and notes."),
  numItem("The system shall fold a user’s own conversations back into the training corpus on request."),
  numItem("The system shall expose all functionality through both a command-line REPL and a local web interface."),
  h3("3.1.2 Non-Functional Requirements"),
  bullet([bold("Self-containment: "), new TextRun("exactly one third-party dependency (NumPy); everything else from the Python standard library; zero network calls.")]),
  bullet([bold("Portability: "), new TextRun("runs on a standard Windows laptop with CPU only; no GPU required.")]),
  bullet([bold("Transparency: "), new TextRun("all code original and readable; no opaque binaries.")]),
  bullet([bold("Robustness: "), new TextRun("the skills layer must function even if NumPy is absent or the model is untrained; corrupt data files must be tolerated.")]),
  bullet([bold("Safety: "), new TextRun("no use of eval/exec; all file operations confined and UTF-8 safe.")]),
  h2("3.2 System Architecture"),
  p("ARISE is organised as a layered architecture. The user interacts through a thin interface layer (CLI or web UI). All input flows into a single orchestrator, the Assistant, which decides whether a deterministic skill, the long-term memory, or the neural brain should handle each utterance. The neural brain is itself a stack: the GPT model is expressed entirely in terms of the autograd engine, which sits directly on NumPy. This separation means the deterministic, always-reliable features are cleanly decoupled from the probabilistic neural features."),
  ...code(
`                 +-------------------------+
   User  ----->  |     CLI    /    Web UI   |   interface layer
                 +------------+------------+
                              |
                              v
                 +-------------------------+
                 |        Assistant        |   orchestration layer
                 |  (routing + RAG loop)   |
                 +---+---------+---------+--+
                     |         |         |
            +--------+   +-----+----+   +----------+
            v            v          v              v
     +-------------+ +--------+ +-----------+ +-----------+
     | SkillRouter | | Memory | | Tokenizer | | GPT model |   capability layer
     | (calc,notes | | TF-IDF | |  (BPE)    | | (transf.) |
     |  files,...) | +--------+ +-----------+ +-----+-----+
     +-------------+                                |
                                                    v
                                          +-------------------+
                                          |  Autograd engine  |   math layer
                                          |   (NumPy arrays)   |
                                          +-------------------+`),
  caption("Figure 3.1 — Layered architecture of ARISE."),
  h2("3.3 Module Design"),
  p("The implementation is decomposed into thirteen modules. Each has a single, well-defined responsibility, listed below with its size."),
  table(
    ["Module", "Lines", "Responsibility"],
    [
      ["autograd.py", "333", "Reverse-mode AD: Tensor type, ops, backward()"],
      ["tokenizer.py", "146", "Byte-level BPE: train, encode, decode, save/load"],
      ["nn.py", "189", "GPTConfig + GPT: attention, MLP, forward, generate"],
      ["train.py", "220", "Adam, LR schedule, batching, checkpoint loop"],
      ["ckpt.py", "73", "Save / load model + tokenizer + step"],
      ["memory.py", "138", "TF-IDF long-term memory over a JSON store"],
      ["skills.py", "518", "Deterministic skills incl. expression parser"],
      ["assistant.py", "330", "Orchestrator: routing, RAG, logging, learn()"],
      ["cli.py", "139", "Terminal REPL front end"],
      ["ui.py", "251", "Stdlib HTTP server + embedded web chat"],
      ["make_corpus.py", "713", "Synthetic training-corpus generator"],
      ["__init__/__main__", "20", "Package entry points"],
    ],
    [1900, 900, 6560]
  ),
  caption("Table 3.1 — Module breakdown (≈3,070 lines total)."),
  h2("3.4 Data-Flow Design"),
  h3("3.4.1 Training data flow"),
  p([new TextRun("corpus.txt → BPE tokenizer training → token-id stream (cached as ids.npy) → random batching into (x, y) next-token pairs → GPT forward pass producing logits and a cross-entropy loss → backward() populating every parameter gradient → Adam update → periodic checkpoint to models/.")]),
  h3("3.4.2 Inference / chat data flow"),
  p([new TextRun("user text → Assistant → SkillRouter (if a skill matches, return deterministically) → otherwise Memory.search retrieves relevant facts → prompt assembled (facts + recent turns + current turn) → tokenizer.encode → GPT.generate samples tokens until a newline → tokenizer.decode → reply returned and the turn appended to chat_log.txt.")]),
  h2("3.5 Data Design"),
  h3("3.5.1 Conversational corpus format"),
  p([new TextRun("Dialogues are stored as alternating lines prefixed "), ital("U:"), new TextRun(" (user) and "), ital("A:"), new TextRun(" (assistant), one turn per line, with a blank line between separate dialogues. This exact format is used uniformly by the corpus generator, the prompt builder and the chat logger, so that conversations the user has can be folded straight back into training.")]),
  h3("3.5.2 Checkpoint format"),
  p("A checkpoint comprises three files under models/: arise.npz (all parameter arrays, stored in insertion order as p0..pN), arise.meta.json (the model configuration, the training step, and the ordered parameter-name list), and tokenizer.json (the learned BPE merges). The name list is stored separately because parameter names contain dots, which are not valid NumPy archive keyword keys."),
  h3("3.5.3 Memory and notes stores"),
  p("Long-term memory is a JSON list of {text, time} records; notes are a JSON list of strings. Both are tolerant of a missing or corrupt file (they start empty rather than crashing)."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  CHAPTER 4 — IMPLEMENTATION DETAILS
// ===========================================================================
const ch4 = [
  h1("4. Implementation Details"),
  h2("4.1 Technology Stack"),
  bullet([bold("Language: "), new TextRun("Python 3.10.")]),
  bullet([bold("Numerical library: "), new TextRun("NumPy (the only third-party dependency).")]),
  bullet([bold("Standard library: "), new TextRun("json, re, pathlib, argparse, http.server, collections, etc.")]),
  bullet([bold("No frameworks: "), new TextRun("no PyTorch, TensorFlow, JAX, scikit-learn, tiktoken, or any AI/ML/HTTP package.")]),
  h2("4.2 The Autograd Engine"),
  p([new TextRun("The heart of the system is the "), ital("Tensor"), new TextRun(" class. Each Tensor wraps a float32 NumPy array, holds a gradient buffer, and stores a closure describing how to propagate a gradient to the tensors that produced it. Operations build the graph; "), ital("backward()"), new TextRun(" runs it in reverse topological order. Broadcasting is handled by an un-broadcast helper that sums a gradient back down to its operand’s shape.")]),
  ...code(
`def __matmul__(self, other):
    other = self._as_tensor(other)
    out_data = self.data @ other.data
    def _backward():
        da = out.grad @ np.swapaxes(other.data, -1, -2)
        db = np.swapaxes(self.data, -1, -2) @ out.grad
        self.grad  += _unbroadcast(da, self.data.shape)
        other.grad += _unbroadcast(db, other.data.shape)
    out = self._make(out_data, (self, other), "@", _backward)
    return out`),
  caption("Listing 4.1 — Matrix multiplication with its analytic backward pass."),
  p([new TextRun("The reverse pass itself is a textbook topological sort followed by a reversed traversal, seeding the output gradient with ones:")]),
  ...code(
`def backward(self):
    topo, visited = [], set()
    def build(node):
        if id(node) in visited: return
        visited.add(id(node))
        for child in node._prev: build(child)
        topo.append(node)
    build(self)
    self.grad = np.ones_like(self.data)
    for node in reversed(topo):
        node._backward()`),
  caption("Listing 4.2 — Reverse-mode back-propagation over the graph."),
  p([new TextRun("On top of these primitives the engine provides the functions a transformer needs — "), ital("softmax"), new TextRun(" (with a numerically-stable, analytic Jacobian-vector backward), "), ital("layernorm"), new TextRun(", "), ital("gelu"), new TextRun(", "), ital("embedding"), new TextRun(" (gather with scatter-add backward) and a fused "), ital("softmax_cross_entropy"), new TextRun(" whose backward is the clean (softmax − one-hot)/N. A global "), ital("no_grad()"), new TextRun(" context manager skips graph construction during generation.")]),
  h2("4.3 The BPE Tokenizer"),
  p("Training counts adjacent byte-pair frequencies over the corpus (pre-split into word/whitespace chunks for speed, weighted by chunk frequency), repeatedly merges the most frequent pair, and records each merge. Encoding greedily applies the learned merges in the order they were learned."),
  ...code(
`while next_id < vocab_size:
    pair_counts = Counter()
    for word, c in zip(words, counts):
        for a, b in zip(word, word[1:]):
            pair_counts[(a, b)] += c
    if not pair_counts: break
    (a, b), best = pair_counts.most_common(1)[0]
    if best < 2: break
    self.merges[(a, b)] = next_id
    self.vocab[next_id] = self.vocab[a] + self.vocab[b]
    words = [self._merge_word(w, a, b, next_id) for w in words]
    next_id += 1`),
  caption("Listing 4.3 — The BPE merge-learning loop."),
  p("Because the base alphabet is all 256 bytes, encoding is lossless for any input; this was verified on mixed Unicode text including accented characters and emoji."),
  h2("4.4 The GPT Transformer"),
  p("The model is a stack of pre-norm blocks. Each block applies layer-norm, then causal multi-head self-attention with a residual connection, then layer-norm and a GELU MLP with a second residual. The attention computes query/key/value projections, reshapes into heads, forms scaled dot-product scores, adds a causal mask, soft-maxes, and recombines."),
  ...code(
`q, k, v = proj("q"), proj("k"), proj("v")       # each (B, nh, T, hd)
att = (q @ k.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(hd))
att = att + Tensor(self._causal[:T, :T])        # additive causal mask
att = softmax(att, axis=-1)
y = att @ v                                     # (B, nh, T, hd)
y = y.transpose(0, 2, 1, 3).reshape(B, T, n_embd)
y = y @ Wproj + bproj`),
  caption("Listing 4.4 — Causal multi-head self-attention."),
  p("The language-model head is weight-tied to the token-embedding matrix (the logits are the final hidden state multiplied by the transpose of the embedding table), which saves parameters and is standard practice. Generation samples autoregressively with temperature and top-k filtering, stopping at a newline token so each reply is a single turn."),
  h2("4.5 Training: Adam, Schedule and Checkpointing"),
  p("The optimiser is a hand-written Adam with bias correction and global-norm gradient clipping. The learning rate follows a linear warm-up then a cosine decay to ten per cent of its peak. Training samples random contiguous windows from the token stream, and checkpoints both on a step cadence and at least every few minutes so a long run never loses much progress."),
  ...code(
`self.t += 1
bc1, bc2 = 1 - self.b1**self.t, 1 - self.b2**self.t
for k, p in self.params.items():
    g = p.grad
    self.m[k] = self.b1*self.m[k] + (1-self.b1)*g
    self.v[k] = self.b2*self.v[k] + (1-self.b2)*(g*g)
    p.data -= lr * (self.m[k]/bc1) / (np.sqrt(self.v[k]/bc2) + self.eps)`),
  caption("Listing 4.5 — The Adam parameter update."),
  h2("4.6 Memory and the Skills Layer"),
  p([new TextRun("Long-term memory ranks stored facts against a query by TF-IDF cosine similarity, implemented from scratch (no scikit-learn): inverse-document-frequency is log((1+N)/(1+df)) + 1 and similarity is the cosine of the TF-IDF vectors, with a relevance threshold. The skills layer routes commands to deterministic handlers. The calculator is notable: it parses arithmetic with a hand-written recursive-descent / shunting-yard parser supporting + − * / ^, parentheses, unary minus and percentages — deliberately avoiding "), ital("eval"), new TextRun(" for safety.")]),
  h2("4.7 The Orchestrator and RAG Loop"),
  p("The Assistant gives skills first priority; only if no skill matches does it consult the neural brain. Before generating, it retrieves the top memory hits and prepends them to the prompt as a synthetic earlier exchange — a complete, if miniature, retrieval-augmented-generation loop. Every turn is logged in the canonical format so that the learn() operation can fold real conversations into the corpus for the next training run, closing the loop between using the assistant and improving it."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  CHAPTER 5 — TESTING & RESULTS
// ===========================================================================
const ch5 = [
  h1("5. Testing & Results"),
  h2("5.1 Testing Strategy"),
  p("Because the system is built bottom-up, it was tested bottom-up. The most critical and error-prone component — the autograd engine — was validated first and most rigorously, since every layer above it depends on its correctness. Testing proceeded in four stages: (1) numerical gradient-checking of every differentiable operation, (2) an overfitting sanity test of the full model, (3) an end-to-end training run on the real corpus, and (4) integration testing of the complete assistant."),
  h2("5.2 Gradient-Check Results"),
  p("Each operation’s analytic gradient (from backward()) was compared against a central-difference numerical gradient. The maximum relative error was required to be below 2%. All eight operations passed."),
  table(
    ["Operation tested", "Result", "Operation tested", "Result"],
    [
      ["matmul + bias add", "PASS", "layer normalisation", "PASS"],
      ["division / power / mean", "PASS", "GELU activation", "PASS"],
      ["softmax", "PASS", "cross-entropy", "PASS"],
      ["embedding (gather)", "PASS", "transpose / reshape", "PASS"],
    ],
    [3200, 1480, 3200, 1480]
  ),
  caption("Table 5.1 — Numerical gradient verification of the autograd engine (all pass < 2% rel. error)."),
  h2("5.3 Overfitting Sanity Test"),
  p("A small model was trained repeatedly on one fixed mini-batch. A correct learning system must be able to drive the loss on a single batch to near zero. The cross-entropy fell from 3.708 (which matches the theoretical ln(vocab_size) for an untrained model) to 0.0045 over 200 Adam steps, and all 36 parameter tensors received non-zero gradients — confirming end-to-end learning works."),
  table(
    ["Step", "0 (init)", "50", "100", "150", "200"],
    [["Loss", "3.708", "0.065", "0.013", "0.007", "0.0045"]],
    [1360, 1600, 1600, 1600, 1600, 1600]
  ),
  caption("Table 5.2 — Overfitting test: loss collapses as expected, proving the model can learn."),
  h2("5.4 End-to-End Training Run"),
  p("A model was then trained on the full synthetic corpus. Key figures:"),
  table(
    ["Quantity", "Value"],
    [
      ["Corpus size", "1.7 MB (15,000 dialogues + 529 prose paragraphs)"],
      ["Tokens (after BPE)", "595,001 (535,500 train / 59,501 validation)"],
      ["Vocabulary size", "1,024 byte-level BPE tokens"],
      ["Model configuration", "4 layers, 4 heads, 192-dim embeddings, 96 context"],
      ["Parameter count", "≈ 1.99 million"],
      ["Optimiser", "Adam, warm-up + cosine LR, gradient clipping at 1.0"],
      ["Initial loss", "7.00 (≈ ln 1024, as expected for random init)"],
      ["Hardware", "Laptop CPU only, no GPU"],
    ],
    [3000, 6360]
  ),
  caption("Table 5.3 — Configuration and figures for the full training run."),
  p("The training loss decreased steadily from its theoretical maximum as the model learned the structure of the corpus, and checkpoints were written continuously so the model could be used and resumed at any time."),
  h2("5.5 Integration Test — Skills Layer"),
  p("The deterministic skills were exercised through the full Assistant. All produced correct, exact output:"),
  table(
    ["User input", "ARISE output"],
    [
      ["what is 23*(4+5)/3", "23*(4+5)/3 = 69"],
      ["2^10", "2^10 = 1024"],
      ["15% of 80", "15% of 80 = 12"],
      ["remember my favorite color is violet", "Got it — I’ll remember: “my favorite color is violet”"],
      ["what do you know about color", "• my favorite color is violet"],
      ["note buy milk  /  show notes", "Note #1 saved.  /  1. buy milk"],
      ["system info", "OS, CPU, 16 cores, free disk, Python version"],
    ],
    [3700, 5660]
  ),
  caption("Table 5.4 — Skills-layer integration test (the hand-written calculator uses no eval)."),
  h2("5.6 Integration Test — Neural Chat"),
  p("Two qualitative observations were made of the neural brain. First, on a tiny dedicated corpus the model reproduced its training targets verbatim after only 120 steps — e.g. for the prompt “U: who are you” it generated “I am ARISE, built from scratch on your laptop.” Second, on the large 1.7 MB corpus the model progressively learned the dialogue format and persona vocabulary (producing the U:/A: structure and words such as “Sriram”, “laptop”, “/learn” and greetings such as “Good morning”) as training continued, with coherence improving over training steps as expected for next-token-prediction models."),
  h2("5.7 Discussion"),
  p("The results confirm the project’s thesis at every level: the autograd engine is numerically correct, the model genuinely learns, the skills layer is exact and reliable, and the integrated assistant behaves as designed. The neural model’s linguistic quality is modest — which is the expected and honestly-acknowledged consequence of a ≈two-million-parameter model trained for minutes on a CPU — but its correctness as a learning system is fully demonstrated. Crucially, the skills layer makes the assistant genuinely useful today, while the neural brain makes it genuinely the user’s own and able to grow."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  CHAPTER 6 — CONCLUSION & FUTURE SCOPE
// ===========================================================================
const ch6 = [
  h1("6. Conclusion & Future Scope"),
  h2("6.1 Conclusion"),
  p("ARISE set out to answer a single question: can a complete, working conversational AI be built entirely from first principles, offline, and owned by its user? The answer demonstrated by this project is yes. Starting from nothing but NumPy arrays, the project implemented and integrated a reverse-mode automatic-differentiation engine, a GPT transformer, a byte-level BPE tokenizer, an Adam training pipeline with checkpointing, a TF-IDF memory, a deterministic skills layer, and a retrieval-augmented orchestrator with command-line and web interfaces — approximately 3,070 lines of original code with exactly one third-party dependency and no network access."),
  p("Every claim was verified: the autograd engine passed numerical gradient checks on all operations; the model passed an overfitting test, collapsing its loss as a correct learner must; and the full system passed integration testing. The project achieved all seven of its stated objectives."),
  p("Beyond the artefact, the principal outcome is understanding. There is no part of this system that is a black box to its author. That is precisely the value the project was created to deliver, and the contrast it draws with the opaque, rented intelligence that dominates the field."),
  h2("6.2 Limitations"),
  bullet([bold("Scale: "), new TextRun("at ≈two million parameters trained for minutes on a CPU, the neural model’s fluency is limited; it is not comparable to commercial models, by design.")]),
  bullet([bold("Performance: "), new TextRun("a pure-NumPy autograd engine on CPU is far slower than an optimised GPU framework, which bounds practical model size and training time.")]),
  bullet([bold("Corpus: "), new TextRun("the model currently learns from a synthetic, narrow-domain corpus, which constrains the breadth of what it can discuss.")]),
  h2("6.3 Future Scope"),
  p("The architecture was deliberately designed so that each limitation maps to a clear next step:"),
  numItem("Scale up the model — increase layers, embedding width and context length; the code already accepts these as configuration flags."),
  numItem("Grow the corpus — the learn() loop already folds the user’s own conversations back into training; richer and larger corpora would broaden competence."),
  numItem("A GPU array backend — because the model is written purely against the Tensor abstraction, swapping NumPy for a GPU array library (e.g. CuPy) behind that abstraction would accelerate training by orders of magnitude with minimal changes to the model code."),
  numItem("Additional optimisation — dropout scheduling, weight decay, mixed-precision and KV-caching for faster generation."),
  numItem("More skills and tool-use — extending the deterministic layer with additional capabilities and letting the model invoke them."),
  numItem("Instruction-style fine-tuning — training on higher-quality question/answer pairs to improve helpfulness at a given scale."),
  p("In short, ARISE is not an endpoint but a foundation: a transparent, owned, end-to-end AI stack on which capability can be added incrementally, with the user understanding every layer they build upon."),
  space(120),
  h2("References"),
  numItem("A. Vaswani et al., “Attention Is All You Need,” Advances in Neural Information Processing Systems (NeurIPS), 2017."),
  numItem("A. Radford et al., “Language Models are Unsupervised Multitask Learners” (GPT-2), OpenAI, 2019."),
  numItem("R. Sennrich, B. Haddow, A. Birch, “Neural Machine Translation of Rare Words with Subword Units” (BPE), ACL, 2016."),
  numItem("D. P. Kingma, J. Ba, “Adam: A Method for Stochastic Optimization,” ICLR, 2015."),
  numItem("J. L. Ba, J. R. Kiros, G. E. Hinton, “Layer Normalization,” arXiv:1607.06450, 2016."),
  numItem("D. Hendrycks, K. Gimpel, “Gaussian Error Linear Units (GELUs),” arXiv:1606.08415, 2016."),
  numItem("A. Karpathy, “micrograd” and “nanoGPT,” open-source educational projects, 2020–2023."),
  numItem("P. Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” NeurIPS, 2020."),
  numItem("C. R. Harris et al., “Array Programming with NumPy,” Nature 585, 2020."),
];

// ===========================================================================
//  DOCUMENT
// ===========================================================================
const doc = new Document({
  creator: "Sriram",
  title: "ARISE — Micro-Project Report",
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 34, bold: true, font: "Arial", color: ACCENT },
        paragraph: { spacing: { before: 280, after: 200 }, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: ACCENT, space: 6 } } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: "Arial", color: "3A1A57" },
        paragraph: { spacing: { before: 220, after: 120 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, font: "Arial", color: "000000" },
        paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 280 } } } }] },
      { reference: "nums", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.",
        alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 280 } } } }] },
    ],
  },
  sections: [
    // Title page — no header/footer
    {
      properties: { page: { size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      children: titlePage,
    },
    // Front matter + body — with header/footer + page numbers
    {
      properties: { page: { size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      headers: { default: new Header({ children: [new Paragraph({
        tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_W }],
        border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: ACCENT, space: 4 } },
        children: [
          new TextRun({ text: "ARISE — Micro-Project Report", color: ACCENT, size: 18, bold: true }),
          new TextRun({ text: "\tBuilt From Scratch", color: "888888", size: 18, italics: true }),
        ] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { before: 60 },
        border: { top: { style: BorderStyle.SINGLE, size: 4, color: "CCCCCC", space: 4 } },
        children: [new TextRun({ text: "Page ", size: 18, color: "777777" }),
          new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" }),
          new TextRun({ text: " of ", size: 18, color: "777777" }),
          new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 18, color: "777777" })] })] }) },
      children: [...declaration, ...ch1, ...ch2, ...ch3, ...ch4, ...ch5, ...ch6],
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync("ARISE_Micro_Project_Report.docx", buf);
  console.log("WROTE ARISE_Micro_Project_Report.docx", buf.length, "bytes");
});
