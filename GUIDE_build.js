// Build the plain-English ARISE guide (.docx).
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, TabStopType,
  TableOfContents, HeadingLevel, BorderStyle, WidthType, ShadingType,
  VerticalAlign, PageNumber, PageBreak,
} = require("docx");

const CONTENT_W = 9360;
const ACCENT = "1F6FB2";        // friendly blue
const ACCENT_DK = "11405F";
const CODE_BG = "F1F5F9";
const NOTE_BG = "E8F3FB";
const HEAD_BG = "1F6FB2";

// ---- helpers ----
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const h3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
function p(text, opts = {}) {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ children: runs,
    alignment: opts.center ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
    spacing: { after: 140, line: 278 } });
}
const bold = (t) => new TextRun({ text: t, bold: true });
const ital = (t) => new TextRun({ text: t, italics: true });
const mono = (t) => new TextRun({ text: t, font: "Consolas", size: 19 });
function bullet(text, level = 0) {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ numbering: { reference: "bullets", level }, children: runs,
    spacing: { after: 70, line: 268 }, alignment: AlignmentType.JUSTIFIED });
}
function numItem(text) {
  const runs = Array.isArray(text) ? text : [new TextRun(text)];
  return new Paragraph({ numbering: { reference: "nums", level: 0 }, children: runs,
    spacing: { after: 70, line: 268 } });
}
function code(src) {
  const lines = src.replace(/\t/g, "    ").split("\n");
  const paras = lines.map((ln) => new Paragraph({
    children: [new TextRun({ text: ln === "" ? " " : ln, font: "Consolas", size: 16 })],
    shading: { type: ShadingType.CLEAR, fill: CODE_BG }, spacing: { after: 0, line: 240 } }));
  const leftB = { style: BorderStyle.SINGLE, size: 18, color: ACCENT };
  const thin = { style: BorderStyle.SINGLE, size: 2, color: "D5DCE4" };
  return [new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W],
    borders: { top: thin, bottom: thin, right: thin, left: leftB, insideHorizontal: thin, insideVertical: thin },
    rows: [new TableRow({ children: [new TableCell({ width: { size: CONTENT_W, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: CODE_BG },
      margins: { top: 60, bottom: 60, left: 160, right: 100 }, children: paras })] })] })];
}
// "In plain English" callout box
function note(runs) {
  const arr = Array.isArray(runs) ? runs : [new TextRun(runs)];
  const inner = new Paragraph({ spacing: { after: 0, line: 268 },
    children: [new TextRun({ text: "In plain English:  ", bold: true, color: ACCENT_DK }), ...arr] });
  const leftB = { style: BorderStyle.SINGLE, size: 18, color: ACCENT };
  const none = { style: BorderStyle.SINGLE, size: 2, color: NOTE_BG };
  return [new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: [CONTENT_W],
    borders: { top: none, bottom: none, right: none, left: leftB, insideHorizontal: none, insideVertical: none },
    rows: [new TableRow({ children: [new TableCell({ width: { size: CONTENT_W, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: NOTE_BG },
      margins: { top: 100, bottom: 100, left: 160, right: 140 }, children: [inner] })] })] }),
    new Paragraph({ text: "", spacing: { after: 140 } })];
}
function caption(t) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 50, after: 200 },
    children: [new TextRun({ text: t, italics: true, size: 18, color: "555555" })] });
}
function cell(content, { w, head = false, fill, align } = {}) {
  const paras = (Array.isArray(content) ? content : [content]).map((c) =>
    new Paragraph({ alignment: align || (head ? AlignmentType.CENTER : AlignmentType.LEFT),
      spacing: { after: 0, line: 250 },
      children: [new TextRun({ text: String(c), bold: head, color: head ? "FFFFFF" : "000000", size: 19 })] }));
  return new TableCell({ width: { size: w, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: head ? HEAD_BG : (fill || "FFFFFF") },
    margins: { top: 70, bottom: 70, left: 110, right: 110 }, verticalAlign: VerticalAlign.CENTER, children: paras });
}
function table(headers, rows, widths) {
  const border = { style: BorderStyle.SINGLE, size: 1, color: "BBBBBB" };
  const borders = { top: border, bottom: border, left: border, right: border, insideHorizontal: border, insideVertical: border };
  const headRow = new TableRow({ tableHeader: true, children: headers.map((hh, i) => cell(hh, { w: widths[i], head: true })) });
  const bodyRows = rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, { w: widths[i], fill: ri % 2 ? "EFF5FA" : "FFFFFF" })) }));
  return new Table({ width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths, borders, rows: [headRow, ...bodyRows] });
}
const gap = (after = 120) => new Paragraph({ text: "", spacing: { after } });

// ===========================================================================
//  TITLE
// ===========================================================================
const titlePage = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 1200, after: 80 },
    children: [new TextRun({ text: "ARISE", bold: true, size: 96, color: ACCENT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: [new TextRun({ text: "Explained Simply", bold: true, size: 44, color: ACCENT_DK })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 480 },
    children: [new TextRun({ text: "A plain-English guide to how your from-scratch AI works —\nwhat every file does, and what the code actually means", size: 24, italics: true, color: "444444" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200 },
    border: { top: { style: BorderStyle.SINGLE, size: 6, color: ACCENT, space: 8 } },
    children: [new TextRun({ text: "", size: 2 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 40 },
    children: [new TextRun({ text: "No jargon. No maths degree required.", size: 24, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: [new TextRun({ text: "Written for Sriram — the owner and builder of ARISE", size: 22, italics: true })] }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Table of Contents")] }),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 0 — HOW TO READ THIS
// ===========================================================================
const intro = [
  h1("How to read this guide"),
  p("This is not a textbook. It is a friendly walk through your own AI project, written so that anyone — including someone who has never trained a neural network — can follow what every piece does and why."),
  p([new TextRun("Each chapter takes one part of the project, explains its job with an everyday comparison, shows a small piece of the "), bold("real code"), new TextRun(", and then translates that code into plain words. Whenever you see a blue box marked "), bold("“In plain English”"), new TextRun(", that is the short, no-jargon version — if you only read those boxes, you will still understand the whole system.")]),
  p([new TextRun("There is a "), bold("Glossary"), new TextRun(" at the very end that defines every technical word (token, gradient, tensor, and so on) in one simple sentence. If a word ever looks scary, jump there.")]),
  ...note([new TextRun("ARISE is a small but complete AI that lives on your laptop. You built every part of it yourself, from raw maths up to the chat window. This guide shows you what you built.")]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 1 — BIG PICTURE
// ===========================================================================
const big = [
  h1("1. The Big Picture"),
  h2("1.1 What ARISE actually is"),
  p("ARISE is a small artificial intelligence that runs entirely on your own computer. It can chat with you, do maths, remember facts you tell it, find files, and more. The special thing about it is not that it is the smartest AI in the world — it is that you built every single layer of it yourself, using nothing but Python and one maths library called NumPy. There is no internet, no account, no giant company’s pre-made “brain” downloaded from anywhere. It is genuinely, completely yours."),
  h2("1.2 The cake analogy"),
  p("The easiest way to picture ARISE is as a cake with layers. The top layer is what you see and touch; each layer underneath supports the one above it."),
  table(
    ["Layer", "What it is", "Everyday comparison"],
    [
      ["Front door", "The terminal or web chat window", "The counter where you place your order"],
      ["The Manager", "Decides who should answer you", "A receptionist who routes your request"],
      ["Skills", "Calculator, notes, memory, clock", "Reliable specialists who never guess"],
      ["The Brain", "The GPT that writes chat replies", "A trainee who learns to talk by practice"],
      ["Learning engine", "The maths that lets the brain learn", "The coach correcting the trainee"],
      ["NumPy", "Raw number-crunching", "The kitchen the whole cake is baked in"],
    ],
    [1900, 4060, 3400]
  ),
  caption("Table 1.1 — The layers of ARISE, top to bottom."),
  h2("1.3 What happens when you type something"),
  p("Here is the whole system in one short story. Suppose you type “hello”:"),
  numItem("The front door (terminal or web page) takes your text and passes it to the Manager."),
  numItem("The Manager asks the Skills: “Is this maths, a note, a memory command, anything you handle exactly?” For “hello”, the answer is no."),
  numItem("The Manager checks Memory for anything relevant. Nothing here."),
  numItem("So the Manager hands “hello” to the Brain, which writes a reply one word at a time — for example, “Hi! I am ARISE, your own AI.”"),
  numItem("The reply is shown to you, and the conversation is quietly saved so the AI can learn from it later."),
  ...note([new TextRun("You type → a Manager decides whether a reliable Skill or the learning Brain should answer → you get a reply. Everything else in this guide is just the detail of how each of those parts works.")]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 2 — FOLDER TOUR
// ===========================================================================
const tour = [
  h1("2. A Tour of the Files"),
  p("The whole project is about 3,070 lines of code split across small files, each with one job. Here is the map. Do not worry about the details yet — the next chapters explain the important ones one by one."),
  table(
    ["File", "Nickname", "Its one job"],
    [
      ["autograd.py", "The Learning Engine", "The maths that lets the brain learn from mistakes"],
      ["tokenizer.py", "The Translator", "Turns text into numbers and back"],
      ["nn.py", "The Brain", "The GPT that predicts the next word"],
      ["train.py", "The Teacher", "Makes the brain practise until it improves"],
      ["ckpt.py", "Save & Load", "Saves and reloads the trained brain"],
      ["memory.py", "Long-term Memory", "Remembers facts you tell it"],
      ["skills.py", "The Specialists", "Calculator, notes, clock, file finder, etc."],
      ["assistant.py", "The Manager", "Decides who answers and ties it all together"],
      ["cli.py", "Terminal door", "Chat in a text terminal"],
      ["ui.py", "Web door", "Chat in a browser page"],
      ["make_corpus.py", "Textbook Maker", "Writes the lessons the brain learns from"],
    ],
    [2100, 2300, 4960]
  ),
  caption("Table 2.1 — Every important file and what it does."),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 3 — THE CODE, FILE BY FILE
// ===========================================================================
const codeWalk = [
  h1("3. The Code, Explained File by File"),

  // ---- autograd ----
  h2("3.1 autograd.py — The Learning Engine"),
  p("This is the cleverest and most important file, so we will spend the most time on it. Its job is to make learning from mistakes automatic."),
  p("Think about how a person learns to throw a ball into a basket. You throw, you miss to the left, so your brain figures out “throw a bit more to the right next time.” A neural network learns the same way, but it has millions of tiny “knobs”, and after every wrong guess it must work out which knobs to turn and in which direction. Doing that by hand would be impossible. The Learning Engine does it automatically."),
  p([new TextRun("The trick is this: every time the AI does a small piece of maths, the engine secretly writes down a little “receipt” describing how to send a correction backwards through that step. A number that flows through the system is wrapped in a box called a "), bold("Tensor"), new TextRun(". Each Tensor remembers both its value and how wrong it was.")]),
  ...code(
`class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float32)  # the numbers
        self.grad = np.zeros_like(self.data)            # how wrong they were
        self._backward = lambda: None                   # the "receipt"
        self._prev = _children                          # what produced me`),
  caption("Listing 3.1 — A Tensor holds its value (data) and its blame (grad)."),
  ...note([new TextRun("A Tensor is just a box of numbers that also remembers how to pass the blame back to whatever created it.")]),
  p([new TextRun("When you add or multiply two Tensors, the engine does the maths "), ital("and"), new TextRun(" stores the receipt. Then, when the final answer turns out wrong, one command — "), mono("backward()"), new TextRun(" — reads every receipt in reverse and works out the correct nudge for each knob:")]),
  ...code(
`def backward(self):
    topo, visited = [], set()
    def build(node):                  # line up every step...
        if id(node) in visited: return
        visited.add(id(node))
        for child in node._prev: build(child)
        topo.append(node)
    build(self)
    self.grad = np.ones_like(self.data)   # start the blame at the answer
    for node in reversed(topo):           # ...then walk it backwards
        node._backward()                  # each step passes blame to its inputs`),
  caption("Listing 3.2 — Reading all the receipts backwards to learn from one mistake."),
  ...note([new TextRun("It lines up every maths step the AI took, then walks back through them from the mistake to the knobs, handing each step its share of the blame. This backwards walk is the famous “backpropagation”. We checked it against textbook maths and it was correct on every operation.")]),

  // ---- tokenizer ----
  h2("3.2 tokenizer.py — The Translator"),
  p("Computers do not understand letters; they only understand numbers. The Translator’s job is to convert your text into a list of numbers the brain can read, and to convert the brain’s numbers back into text."),
  p([new TextRun("It does this by learning common chunks of text. It starts knowing only the 256 possible raw bytes (so it can handle "), ital("any"), new TextRun(" character — English, emoji, anything — and never gets stuck on something “unknown”). Then it repeatedly finds the two chunks that appear together most often and glues them into one new chunk. Do that a thousand times and it has learned useful pieces like “ the”, “ing”, and “hello”.")]),
  ...code(
`while next_id < vocab_size:
    # count how often each neighbouring pair appears
    pair_counts = Counter()
    for word, c in zip(words, counts):
        for a, b in zip(word, word[1:]):
            pair_counts[(a, b)] += c
    (a, b), best = pair_counts.most_common(1)[0]   # the most common pair
    if best < 2: break
    self.merges[(a, b)] = next_id                  # glue them together
    next_id += 1`),
  caption("Listing 3.3 — Learning the vocabulary by gluing the most common pair, over and over."),
  ...note([new TextRun("It learns the building blocks of your text by repeatedly merging the most common pair of pieces. Afterwards, "), mono("encode()"), new TextRun(" turns text into numbers and "), mono("decode()"), new TextRun(" turns numbers back into text — perfectly, with nothing ever lost.")]),

  // ---- nn ----
  h2("3.3 nn.py — The Brain (the GPT)"),
  p("This is the actual thinking part. It is a GPT — the same family of design behind ChatGPT — just very small. Its entire job is astonishingly simple to state: given some words, guess the next word. That’s it. If you can guess the next word well enough, over and over, you can write whole sentences."),
  p([new TextRun("The brain’s key idea is "), bold("attention"), new TextRun(". When guessing the next word, it lets every earlier word “raise its hand” to say how relevant it is. Reading the sentence “the cat sat on the …”, the words “cat” and “sat” matter a lot for guessing “mat”, while “the” matters little. Attention is the maths that decides which earlier words to focus on.")]),
  ...code(
`q, k, v = proj("q"), proj("k"), proj("v")        # question, key, value
att = (q @ k.transpose(0,1,3,2)) * (1/sqrt(hd))  # how well each word
att = att + causal_mask                          #   matches each other
att = softmax(att)                               # turn into focus weights
y = att @ v                                       # blend the relevant words`),
  caption("Listing 3.4 — Attention: each word decides which earlier words to focus on."),
  ...note([new TextRun("The brain reads the words so far, decides which earlier ones matter (attention), and produces a score for every possible next word. The highest-scoring words are its best guesses. "), mono("generate()"), new TextRun(" just repeats this, picking one word at a time, to write a reply.")]),

  // ---- train ----
  h2("3.4 train.py — The Teacher"),
  p("A fresh brain is random; it babbles nonsense. Training is simply practice, repeated thousands of times. Each round of practice has three steps:"),
  numItem("Show the brain a real piece of text with the next word hidden, and let it guess."),
  numItem("Measure how wrong the guess was. This single “wrongness” number is called the loss — lower is better."),
  numItem("Use the Learning Engine to nudge every knob a tiny bit in the direction that would have made the guess better."),
  p([new TextRun("The rule for "), ital("how big"), new TextRun(" each nudge should be is a well-known recipe called "), bold("Adam"), new TextRun(". The code below is the whole heart of training:")]),
  ...code(
`_, loss = model.forward(x, y, train=True)   # 1. guess, and measure wrongness
loss.backward()                             # 2. work out every nudge
opt.step(lr)                                # 3. apply the nudges (Adam)`),
  caption("Listing 3.5 — The three steps of one practice round, repeated thousands of times."),
  ...note([new TextRun("Guess → measure how wrong → nudge the knobs to be less wrong. Repeat. Over thousands of rounds the loss falls and the babble turns into sentences. The Teacher also saves the brain’s progress regularly, so you never lose work.")]),

  // ---- ckpt ----
  h2("3.5 ckpt.py — Save & Load"),
  p("This is the “save game” feature. It writes three things to disk: all of the brain’s knobs, its settings, and the Translator’s vocabulary. Later it can load them back exactly, so you can chat with a trained brain, or carry on training from where you stopped instead of starting over."),
  ...note([new TextRun("Save and reload the trained brain, just like saving and loading a video game.")]),

  // ---- memory ----
  h2("3.6 memory.py — Long-term Memory"),
  p([new TextRun("The brain itself is bad at remembering exact facts (small brains are forgetful). So facts get their own separate notebook. When you say "), mono("remember my birthday is in May"), new TextRun(", that sentence is written to a file. When you later ask about your birthday, it finds the most relevant saved facts.")]),
  p([new TextRun("How does it know which facts are “relevant”? With a simple, classic scoring idea called "), bold("TF-IDF"), new TextRun(": rare, specific words (like “birthday”) count for much more than common words (like “the” or “is”). The fact that shares the most important words with your question wins.")]),
  ...note([new TextRun("A notebook of facts you teach it, with a smart search that ranks facts by how many important, specific words they share with your question. This memory survives restarts and never needs retraining.")]),

  // ---- skills ----
  h2("3.7 skills.py — The Specialists"),
  p("Some answers must always be exactly right — “2 + 2” should never be a guess. So these abilities are hand-coded to be perfectly reliable: a calculator, a clock and calendar, a notes list, a file finder, an app launcher, and a system-information reporter. They work instantly and never make mistakes, even before the brain has been trained at all."),
  p([new TextRun("The calculator is the proudest piece. It reads a sum the way you do — respecting brackets, and doing × before + — using its own small hand-written parser. Importantly, it does "), bold("not"), new TextRun(" use Python’s dangerous built-in "), mono("eval"), new TextRun(", which could run harmful code; it works the maths out safely and by hand.")]),
  ...note([new TextRun("Reliable, hand-built helpers that always give the exact right answer: maths, time, notes, file search, app opener, system info. These are the “never guesses” half of ARISE.")]),

  // ---- assistant ----
  h2("3.8 assistant.py — The Manager"),
  p("This is the boss that connects everything. For every message you send, it follows a simple decision process:"),
  numItem("“Can a reliable Skill answer this exactly?” (Is it maths, a note, a memory command…?) If yes, use that and stop."),
  numItem("If not, look in Memory for any facts related to your message, and quietly slip them into the brain’s notes."),
  numItem("Hand the message (plus those facts) to the Brain to write a reply."),
  numItem("Show the reply, and save the exchange so you can later teach the AI from your own conversations."),
  p([new TextRun("Step 2 has a fancy name — "), bold("Retrieval-Augmented Generation (RAG)"), new TextRun(" — and it is the same technique the big AI systems use to look things up. You built a small version of it.")]),
  ...note([new TextRun("The receptionist of the whole system: it sends easy, exact questions to the Specialists, and open-ended chat to the Brain — after first checking Memory for anything helpful to include.")]),

  // ---- cli + ui ----
  h2("3.9 cli.py and ui.py — The Two Front Doors"),
  p([mono("cli.py"), new TextRun(" lets you chat in a plain text terminal. "), mono("ui.py"), new TextRun(" starts a small web page in your browser — a dark, Solo-Leveling-themed chat window — without using any outside web framework. Both doors do the same simple thing: take what you type, hand it to the Manager, and show you the reply.")]),
  ...note([new TextRun("Two ways to talk to the same AI: a terminal and a browser page. They are just doors; all the real work happens behind them in the Manager.")]),

  // ---- make_corpus ----
  h2("3.10 make_corpus.py — The Textbook Maker"),
  p("A brand-new brain knows zero language. It has to learn from examples, so something has to write those examples. This script generates the “textbook”: thousands of short example conversations — greetings, “who are you”, what it can do, encouraging lines, and simple facts — all written in the same tidy U:/A: format, plus some ordinary paragraphs for general language."),
  p("The examples are deliberately narrow and consistent. A tiny brain cannot learn the entire internet, but it can learn a small, tidy world very well — like a child learning from a clear picture book rather than an encyclopaedia."),
  ...note([new TextRun("It writes the lesson book the brain studies from. Narrow and consistent on purpose, so a small brain can actually master it.")]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 4 — WORKED EXAMPLE
// ===========================================================================
const worked = [
  h1("4. Everything Working Together: One Real Example"),
  p("Let us trace a single message all the way through the system, so you can see the parts cooperate. You open the web chat and type:  who are you"),
  numItem("The web door (ui.py) receives your text and passes it to the Manager (assistant.py)."),
  numItem("The Manager asks the Specialists (skills.py): is this maths, a note, a memory command? No — it is open-ended conversation. So the Specialists pass."),
  numItem("The Manager searches Memory (memory.py) for related facts. None are relevant here."),
  numItem([new TextRun("The Manager builds a short prompt in the training format — "), mono("U: who are you\\nA:"), new TextRun(" — and hands it to the Brain (nn.py).")]),
  numItem("The Translator (tokenizer.py) turns that prompt into a list of numbers."),
  numItem("The Brain predicts the next number, then the next, then the next — each time using attention to focus on the prompt — until it reaches an end-of-line. The numbers come back through the Translator as text: “I am ARISE, built from scratch on your laptop.”"),
  numItem("The Manager shows you the reply and saves the exchange to the chat log, ready to be folded into future training if you run /learn."),
  ...note([new TextRun("Every reply is this same relay race: door → Manager → (Specialists or Memory + Brain) → Translator → back to you. Once you have seen it once, the whole project makes sense.")]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 5 — RUN & GROW
// ===========================================================================
const run = [
  h1("5. How to Run It and Make It Smarter"),
  h2("5.1 Starting ARISE"),
  p("The simplest way is to double-click start.bat. It checks everything is ready, trains a first brain if needed, and opens the chat. After that, two shortcuts are handy:"),
  table(
    ["Command", "What it does"],
    [
      ["start.bat", "One-click: set up, train if needed, open the chat"],
      ["run.bat", "Chat in the terminal"],
      ["ui.bat", "Chat in the browser"],
      ["train.bat", "Train (or keep training) the brain"],
    ],
    [2700, 6660]
  ),
  caption("Table 5.1 — The everyday commands."),
  h2("5.2 Two ways it gets smarter"),
  bullet([bold("Teaching it facts (instant): "), new TextRun("type “remember …” and it stores the fact in Memory forever. No training needed.")]),
  bullet([bold("Growing its brain (slower): "), new TextRun("type /learn to fold your real conversations into the lesson book, then run train.bat --resume to continue training. The brain gradually picks up how you talk.")]),
  h2("5.3 The knobs you can turn"),
  p("When you train, you can make the brain bigger or train it longer. Bigger and longer generally means smarter, but slower to train."),
  table(
    ["Knob", "Meaning", "Bigger value means"],
    [
      ["--layers", "How many thinking layers", "More reasoning depth, slower"],
      ["--dim", "How wide each layer is", "More capacity, slower"],
      ["--block", "How many words it sees at once", "More context, slower"],
      ["--steps", "How many practice rounds", "More learning, longer wait"],
      ["--minutes", "A time limit for training", "Stops cleanly after N minutes"],
    ],
    [1700, 3900, 3760]
  ),
  caption("Table 5.2 — The main training knobs."),
  ...note([new TextRun("Teach facts with “remember” for instant memory; grow the brain with /learn + train.bat for slow, lasting improvement. Turn the knobs up for a smarter (but slower-to-train) brain.")]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ===========================================================================
//  PART 6 — GLOSSARY
// ===========================================================================
const glossary = [
  h1("6. Glossary — Every Scary Word in One Sentence"),
  table(
    ["Word", "Plain-English meaning"],
    [
      ["AI / model", "A computer program that learns patterns from examples instead of being told every rule."],
      ["Neural network", "A web of simple maths “knobs” that together can learn complicated patterns."],
      ["Parameter / weight", "One of the millions of tiny knobs the AI adjusts as it learns."],
      ["Tensor", "A box of numbers the AI does maths with (here, it also remembers how wrong it was)."],
      ["Gradient", "The direction and amount to nudge a knob to reduce a mistake."],
      ["Autograd", "The engine that works out all the gradients automatically."],
      ["Backpropagation", "Sending a mistake backwards through the maths to update every knob."],
      ["Loss", "A single number measuring how wrong the AI’s guess was. Lower is better."],
      ["Adam", "A smart recipe for deciding how big each knob-nudge should be."],
      ["Token", "A small chunk of text (a word or piece of a word) turned into a number."],
      ["Tokenizer", "The translator between text and token-numbers."],
      ["BPE", "The method the tokenizer uses: glue the most common pairs of pieces together."],
      ["Embedding", "Turning a token-number into a list of numbers that captures its meaning."],
      ["Transformer / GPT", "The brain design that predicts the next token using attention."],
      ["Attention", "The brain deciding which earlier words matter most right now."],
      ["Training", "Practising on examples thousands of times to lower the loss."],
      ["Epoch", "One full pass through all the training examples."],
      ["Checkpoint", "A saved copy of the trained brain on disk."],
      ["TF-IDF", "A search score where rare, specific words count more than common ones."],
      ["RAG", "Looking up relevant facts and adding them to the brain’s context before it answers."],
      ["NumPy", "The Python library that does fast number-crunching; ARISE’s only outside tool."],
    ],
    [2050, 7310]
  ),
  caption("Table 6.1 — The whole vocabulary of the project, demystified."),
  gap(160),
  p([bold("That’s the whole project. "), new TextRun("You now know what every file does, what the key code means, and how a message travels from your keyboard to a reply and back. Most importantly: there is no part of ARISE that is a mystery box to you. It is small, it is honest, and it is entirely yours — and you can keep growing it for as long as you like.")]),
];

// ===========================================================================
//  DOCUMENT
// ===========================================================================
const doc = new Document({
  creator: "Sriram",
  title: "ARISE — Explained Simply",
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 34, bold: true, font: "Arial", color: ACCENT },
        paragraph: { spacing: { before: 280, after: 200 }, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: ACCENT, space: 6 } } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 27, bold: true, font: "Arial", color: ACCENT_DK },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 } },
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
    { properties: { page: { size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } }, children: titlePage },
    {
      properties: { page: { size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
      headers: { default: new Header({ children: [new Paragraph({
        tabStops: [{ type: TabStopType.RIGHT, position: CONTENT_W }],
        border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: ACCENT, space: 4 } },
        children: [new TextRun({ text: "ARISE — Explained Simply", color: ACCENT, size: 18, bold: true }),
          new TextRun({ text: "\tYour own AI, in plain English", color: "888888", size: 18, italics: true })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60 },
        border: { top: { style: BorderStyle.SINGLE, size: 4, color: "CCCCCC", space: 4 } },
        children: [new TextRun({ text: "Page ", size: 18, color: "777777" }),
          new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "777777" }),
          new TextRun({ text: " of ", size: 18, color: "777777" }),
          new TextRun({ children: [PageNumber.TOTAL_PAGES], size: 18, color: "777777" })] })] }) },
      children: [...intro, ...big, ...tour, ...codeWalk, ...worked, ...run, ...glossary],
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync("ARISE_Explained_Simply.docx", buf);
  console.log("WROTE ARISE_Explained_Simply.docx", buf.length, "bytes");
});
