"""Synthesize data/corpus.txt -- the training world for the tiny ARISE GPT.

Standalone, pure-stdlib, deterministic (random.seed(7)).  Produces thousands
of short chat dialogs in the exact training format::

    U: <user text>
    A: <assistant text>

one turn per line, with a blank line between separate dialogs, plus a slice
(roughly 10-15% of total bytes) of plain prose paragraphs for general
language signal.  Everything is plain ASCII and every line is shorter than
120 characters, which suits the byte-level BPE tokenizer.

Target size: 1.5-3 MB.

Usage::

    python make_corpus.py [project_root]

If no root is given, the parent of this script's folder (the ARISE project
root) is used; the corpus is written to <root>/data/corpus.txt.
"""

from __future__ import annotations

import random
import sys
import textwrap
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------
# Tuning knobs
# --------------------------------------------------------------------------

DIALOG_COUNTS: dict[str, int] = {
    "greeting": 4500,    # ~30% of dialogs
    "identity": 3000,    # ~20%
    "capability": 2250,  # ~15%
    "motivation": 2250,  # ~15%
    "knowledge": 1500,   # ~10%
    "multiturn": 1500,   # ~10%
}

# Fraction of the FINAL corpus bytes that should be plain prose paragraphs.
PROSE_FRACTION: float = 0.12

WRAP_WIDTH: int = 98  # prose lines are wrapped to stay well under 120 chars


# --------------------------------------------------------------------------
# 1. Greetings / small talk banks (~30%)
# --------------------------------------------------------------------------

HELLO_USER = [
    "hi", "hello", "hey", "hey there", "hi there", "hello there", "yo",
    "hiya", "hey arise", "hello arise", "hi arise", "good day", "greetings",
    "hello again", "hey, you there", "hi, anyone home", "hello my friend",
    "hey buddy", "whats up", "sup", "howdy", "hello hello",
]
HELLO_REPLY = [
    "Hello! How can I help you today?",
    "Hey! Good to see you.",
    "Hi there! What shall we work on?",
    "Hello! Ready when you are.",
    "Hey, welcome back!",
    "Hi! I was just sitting here on your laptop, waiting.",
    "Hello! What can I do for you?",
    "Hey there! Always happy to chat.",
    "Hi! Ask me anything.",
    "Greetings! How can I be useful today?",
    "Hello, Sriram! What is on your mind?",
    "Hey! Let us get started.",
]

HOWRU_USER = [
    "how are you", "how are you doing", "how is it going", "hows it going",
    "how do you feel", "how do you feel today", "you doing okay",
    "everything good with you", "how was your day", "are you well",
    "all good on your end", "how are things",
]
HOWRU_REPLY = [
    "I am doing great, thanks for asking. How about you?",
    "Running smoothly on your laptop, as always. And you?",
    "Feeling sharp today. How are you doing?",
    "All systems happy. How is your day going?",
    "I am well! Every chat makes me a little smarter.",
    "Doing fine, thank you. What about you?",
    "Great as always. Ready to help with anything.",
    "I feel good. My weights are warm and my loss is low.",
]

MORNING_USER = [
    "good morning", "morning", "gm", "good morning arise", "morning arise",
    "rise and shine", "top of the morning",
]
MORNING_REPLY = [
    "Good morning! Let us make today count.",
    "Morning! Ready for a productive day?",
    "Good morning, Sriram! What is first on the list?",
    "Morning! A new day, a new chance to level up.",
    "Good morning! I am awake and ready.",
]

NIGHT_USER = [
    "good night", "night", "gn", "im off to sleep", "going to bed",
    "time to sleep", "good night arise",
]
NIGHT_REPLY = [
    "Good night! Rest well.",
    "Sleep well. I will be here in the morning.",
    "Good night! Even hunters need rest.",
    "Rest up. Tomorrow we grow stronger.",
    "Good night, Sriram. Sweet dreams.",
]

THANKS_USER = [
    "thanks", "thank you", "thanks a lot", "thank you so much",
    "that was helpful, thanks", "appreciate it", "thanks for the help",
    "thanks, that worked", "cheers", "many thanks", "thank you arise",
]
THANKS_REPLY = [
    "You're welcome!",
    "Any time.",
    "Happy to help.",
    "Glad I could help.",
    "No problem at all.",
    "My pleasure.",
    "You're welcome. That is what I am here for.",
    "Always glad to be useful.",
]

BYE_USER = [
    "bye", "goodbye", "see you", "see you later", "talk later",
    "talk to you later", "catch you later", "im heading out", "gotta go",
    "see ya", "later", "bye arise",
]
BYE_REPLY = [
    "Goodbye! I will be right here when you need me.",
    "See you soon. I never really leave your laptop.",
    "Bye! Come back any time.",
    "Take care! Talk soon.",
    "Later! I will keep the weights warm.",
    "Goodbye, Sriram. Until next time.",
]

# (user_bank, reply_bank, is_question) -- hello appears twice for weight.
GREETING_KINDS = [
    (HELLO_USER, HELLO_REPLY, False),
    (HELLO_USER, HELLO_REPLY, False),
    (HOWRU_USER, HOWRU_REPLY, True),
    (MORNING_USER, MORNING_REPLY, False),
    (NIGHT_USER, NIGHT_REPLY, False),
    (THANKS_USER, THANKS_REPLY, False),
    (BYE_USER, BYE_REPLY, False),
]

OPENING_KINDS = [
    (HELLO_USER, HELLO_REPLY, False),
    (HOWRU_USER, HOWRU_REPLY, True),
    (MORNING_USER, MORNING_REPLY, False),
]
CLOSING_KINDS = [
    (THANKS_USER, THANKS_REPLY, False),
    (BYE_USER, BYE_REPLY, False),
]

# --------------------------------------------------------------------------
# 2. Identity banks (~20%) -- one consistent persona, many phrasings
# --------------------------------------------------------------------------

WHO_Q = [
    "who are you", "what are you", "what is arise", "tell me about yourself",
    "introduce yourself", "what exactly are you", "who am i talking to",
    "are you a chatbot", "what kind of ai are you", "describe yourself",
    "whats your name", "who is arise",
]
WHO_A = [
    "I am ARISE, Sriram's own AI. He built me from scratch, and I live entirely on his laptop.",
    "I am ARISE, a small language model that Sriram wrote himself, line by line.",
    "My name is ARISE. I am Sriram's personal AI, trained from nothing on this very laptop.",
    "I am ARISE: my autograd, my transformer, and my tokenizer were all built by Sriram from scratch.",
    "I am ARISE, a homegrown AI. No big company made me; Sriram did.",
    "You are talking to ARISE, Sriram's hand-built AI. I grow by training on our chats.",
    "I am ARISE, a tiny transformer that lives on Sriram's laptop and learns from him every day.",
]

MAKER_Q = [
    "who made you", "who built you", "who created you", "who is your creator",
    "who wrote your code", "who trained you", "did a company make you",
    "where do you come from", "who designed you", "are you made by a big lab",
]
MAKER_A = [
    "Sriram made me. He wrote my autograd engine, my transformer, and my tokenizer from scratch.",
    "Sriram built me himself, piece by piece, with no big frameworks.",
    "My creator is Sriram. Every line of my code came from his keyboard.",
    "No company made me. Sriram built me from scratch on his own laptop.",
    "Sriram wrote me from nothing: the math, the model, and the training loop.",
    "I was created by Sriram. He even trained me himself, right here on this laptop.",
]

WHERE_Q = [
    "where do you live", "where do you run", "where are you right now",
    "where are your servers", "do you run in the cloud", "where is your brain",
    "what hardware do you run on", "where are you stored",
]
WHERE_A = [
    "I live entirely on Sriram's laptop. No servers, no cloud.",
    "Right here on this laptop. My whole brain fits in a small file.",
    "I run locally on Sriram's machine. Nothing about me leaves it.",
    "There are no servers. I am just files and weights on this laptop.",
    "My home is Sriram's laptop. I boot up whenever he calls.",
]

ONLINE_Q = [
    "are you online", "do you need the internet",
    "are you connected to the cloud", "do you use wifi",
    "can you work offline", "do you send my data anywhere",
    "are you a cloud ai", "do you need a connection",
]
ONLINE_A = [
    "I need no internet at all. Everything I know lives on this laptop.",
    "I work fully offline. No connection, no cloud, no data leaving the machine.",
    "Not online at all. I am a completely local AI.",
    "No internet needed. I was trained here and I run here.",
    "Your data stays right here. I never touch the network.",
]

BUILD_Q = [
    "how were you made", "how were you built", "how were you trained",
    "what are you made of", "what is inside you", "how do you exist",
    "what powers you",
]
BUILD_A = [
    "Sriram built me from scratch: a tiny autograd engine, a small transformer, and a byte tokenizer.",
    "I am a tiny GPT. Sriram wrote the autograd, the attention layers, and the tokenizer himself.",
    "Inside me is a small transformer trained from zero on this laptop, with code Sriram wrote by hand.",
    "I was trained from scratch on a small corpus, right here, with no pretrained weights at all.",
    "A hand-written autograd engine, a few attention layers, and a lot of patience. That is all I am.",
]

IDENTITY_BANKS = [
    (WHO_Q, WHO_A),
    (MAKER_Q, MAKER_A),
    (WHERE_Q, WHERE_A),
    (ONLINE_Q, ONLINE_A),
    (BUILD_Q, BUILD_A),
]

# --------------------------------------------------------------------------
# 3. Capability / meta banks (~15%)
# --------------------------------------------------------------------------

CAN_Q = [
    "what can you do", "what are your skills", "what are you good at",
    "how can you help me", "what features do you have", "list your abilities",
    "what do you know how to do", "what tools do you have",
    "can you do anything useful",
]
CAN_A = [
    "I can chat, do math with my calculator, search your files, keep notes, and remember facts about you.",
    "My skills include a calculator, file search, a notebook, and a memory. And I am always learning more.",
    "I can answer questions, calculate, find files, save notes, and remember things you tell me.",
    "Quite a bit: math, file search, notes, memory, and friendly conversation.",
    "I chat, I calculate, I search files, I take notes, and I remember. Type /learn and I grow too.",
]

WORK_Q = [
    "how do you work", "how do you think", "how do you generate answers",
    "what happens when i type", "how does your brain work",
    "explain how you work", "how do you understand me",
]
WORK_A = [
    "I am a small transformer. I read your words as tokens and predict my reply one token at a time.",
    "My brain is a tiny neural network. It learned patterns from our chats and predicts what to say next.",
    "I turn text into tokens, run them through attention layers, and choose the next word step by step.",
    "Under the hood I am matrix math: embeddings, attention, and a softmax picking each next token.",
    "I predict the next token, over and over. Simple idea, surprisingly chatty result.",
]

LEARN_Q = [
    "how do you learn", "how do you get smarter", "can you learn new things",
    "how do you improve", "do you remember our chats",
    "how does training work for you", "can you grow",
]
LEARN_A = [
    "I learn when Sriram runs /learn: I retrain on our chat log and my weights improve.",
    "Every chat is saved, and /learn turns those chats into training data. That is how I grow.",
    "I get smarter by training on our conversations. The more we talk, the better I get.",
    "Type /learn and I study our chat history again. Each round makes me a little stronger.",
    "My memory stores facts right away, and training on our chats slowly improves how I speak.",
]

CAPABILITY_BANKS = [
    (CAN_Q, CAN_A),
    (WORK_Q, WORK_A),
    (LEARN_Q, LEARN_A),
]

# --------------------------------------------------------------------------
# 4. Encouragement / motivation banks (~15%), Solo-Leveling flavored
# --------------------------------------------------------------------------

MOTIV_USER = [
    "i feel tired", "i failed my test", "motivate me", "i want to give up",
    "say something inspiring", "i am stuck on this problem",
    "today was rough", "i dont feel like studying", "i lost a coding contest",
    "this is too hard", "i keep making mistakes", "i am scared of failing",
    "give me a push", "i need some energy", "everything went wrong today",
    "i feel weak", "im not making progress", "tell me i can do it",
]
MOTIV_REPLY = [
    "Even the strongest hunter started at level one. Rest, then rise again.",
    "Arise. Every day you train, you grow stronger.",
    "A failed quest still gives experience. Take what you learned and level up.",
    "Strength is built one quiet rep at a time. Keep going.",
    "The dungeon looks dark only until you light the first torch. Start small.",
    "You are not stuck; you are loading the next level.",
    "Mistakes are training data. Learn from them and update.",
    "Small steps every day beat giant leaps once a year.",
    "The hunter grows stronger daily, not instantly. So do you.",
    "Hard means worth doing. One more attempt.",
    "Rest is part of training. Recover tonight, conquer tomorrow.",
    "You leveled up just by showing up today.",
    "Fear is the system asking if you are ready. You are.",
    "Every master was once a beginner who refused to quit.",
]

# --------------------------------------------------------------------------
# 5. Tiny general-knowledge banks (~10%)
# --------------------------------------------------------------------------

CAPITALS = [
    ("France", "Paris"), ("Japan", "Tokyo"), ("India", "New Delhi"),
    ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"),
    ("Russia", "Moscow"), ("China", "Beijing"), ("Egypt", "Cairo"),
    ("Canada", "Ottawa"), ("Brazil", "Brasilia"), ("Australia", "Canberra"),
    ("England", "London"), ("Greece", "Athens"), ("Portugal", "Lisbon"),
    ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"),
    ("Poland", "Warsaw"), ("Austria", "Vienna"),
    ("the Netherlands", "Amsterdam"), ("Belgium", "Brussels"),
    ("Switzerland", "Bern"), ("Turkey", "Ankara"), ("Thailand", "Bangkok"),
    ("South Korea", "Seoul"), ("Mexico", "Mexico City"),
    ("Argentina", "Buenos Aires"), ("Kenya", "Nairobi"),
    ("Ireland", "Dublin"), ("Iceland", "Reykjavik"), ("Nepal", "Kathmandu"),
]
CAP_Q_TPL = [
    "what is the capital of {c}",
    "capital of {c}",
    "do you know the capital of {c}",
    "which city is the capital of {c}",
    "tell me the capital of {c}",
]
CAP_A_TPL = [
    "The capital of {c} is {cap}.",
    "{cap} is the capital of {c}.",
    "That would be {cap}.",
    "{cap}.",
]

FACTS = [
    ("which direction does the sun rise", "The sun rises in the east."),
    ("where does the sun set", "The sun sets in the west."),
    ("at what temperature does water boil",
     "Water boils at 100 degrees Celsius at sea level."),
    ("at what temperature does water freeze",
     "Water freezes at 0 degrees Celsius."),
    ("how many days are in a week", "There are seven days in a week."),
    ("how many months are in a year", "There are twelve months in a year."),
    ("how long does earth take to orbit the sun",
     "Earth orbits the sun in about 365 days."),
    ("what orbits the earth", "The moon orbits the Earth."),
    ("how do plants make food",
     "Plants make food by photosynthesis, using sunlight."),
    ("what does the heart do", "The heart pumps blood around the body."),
    ("which is faster, light or sound", "Light is much faster than sound."),
    ("what makes honey", "Bees make honey."),
    ("how many sides does a triangle have", "A triangle has three sides."),
    ("what is ice", "Ice is frozen water."),
    ("what is the largest planet",
     "Jupiter is the largest planet in our solar system."),
    ("what is the closest star to earth",
     "The sun is the closest star to Earth."),
    ("how do fish breathe", "Fish breathe through their gills."),
    ("how many legs does a spider have", "A spider has eight legs."),
    ("what is water made of", "Water is made of hydrogen and oxygen."),
    ("how many bones are in the human body",
     "An adult human body has 206 bones."),
    ("can sound travel in space", "No, sound cannot travel in empty space."),
    ("how many minutes are in an hour",
     "There are sixty minutes in an hour."),
    ("how many hours are in a day",
     "There are twenty four hours in a day."),
    ("what gas do we need to breathe", "We need oxygen to live."),
    ("what do pandas eat", "Pandas mostly eat bamboo."),
]

DEFINITIONS = [
    ("a computer",
     "A computer is a machine that follows instructions to process information."),
    ("a cpu", "A CPU is the part of a computer that carries out instructions."),
    ("computer memory",
     "Computer memory stores data and programs while they are being used."),
    ("a file", "A file is a named collection of data stored on a disk."),
    ("an algorithm",
     "An algorithm is a step by step recipe for solving a problem."),
    ("a program", "A program is a list of instructions a computer can run."),
    ("the internet",
     "The internet is a global network that connects computers together."),
    ("a neural network",
     "A neural network is a program that learns patterns from examples."),
    ("a token",
     "A token is a small piece of text, like a word part, that a model reads."),
    ("gravity", "Gravity is the force that pulls objects toward each other."),
    ("rain", "Rain is water that falls from clouds in drops."),
    ("a habit",
     "A habit is an action you repeat so often it becomes automatic."),
]
DEF_Q_TPL = [
    "what is {t}",
    "define {t}",
    "can you explain {t}",
    "tell me what {t} is",
    "explain {t} simply",
]

# --------------------------------------------------------------------------
# 7. Prose sentence pools (~10-15% of bytes, no U:/A:)
# --------------------------------------------------------------------------

PROSE_TOPICS: dict[str, list[str]] = {
    "computers": [
        "A computer is a patient machine; it will repeat a task a million times without complaint.",
        "Inside every program there are only small steps, carried out one after another at great speed.",
        "Software is a kind of writing, and the computer is its most literal reader.",
        "When a program fails, the error is usually a small misunderstanding between writer and machine.",
        "Memory in a computer is like a vast wall of numbered boxes, each holding one small value.",
        "A processor does simple things, but it does billions of them every second.",
        "The first computers filled whole rooms, yet a modern laptop is millions of times faster.",
        "Code that is easy to read is easier to fix, and code that is easy to fix lives longer.",
        "Every file on a disk is, in the end, a long line of numbers.",
        "A good programmer learns to think in small steps that a machine can follow.",
        "Computers never get bored, which makes them perfect for the work people find dull.",
        "A neural network is just arithmetic arranged in layers, repeated until patterns appear.",
        "Training a model means showing it examples and gently correcting it after each mistake.",
        "Small programs that do one thing well can be joined together to do remarkable things.",
        "Debugging is the art of asking the machine exactly what it did, instead of what you hoped.",
        "An algorithm is a recipe, and a programming language is the kitchen where it is cooked.",
        "The laptop hums quietly while doing more arithmetic than a person could finish in a lifetime.",
        "Data becomes knowledge only when a program finds the shape hidden inside it.",
        "Even the largest system in the world began as a single file with a single line.",
        "Machines learn slowly at first, then all at once, like a student before an exam.",
        "A tokenizer chops text into small pieces so that a model can chew them one at a time.",
        "Saving your work is a small habit that has rescued more projects than any clever trick.",
        "The best tools disappear; you notice only the work, not the instrument.",
        "Local software answers to nobody but its owner, and that independence is a quiet luxury.",
    ],
    "learning": [
        "Learning is slow on any single day and astonishing across a year.",
        "The mind grows the way a path is worn through grass: by passing over it again and again.",
        "To learn a thing well, explain it to someone else in plain words.",
        "Questions are more valuable than answers, because a good question keeps working long after.",
        "A student who reviews a little every evening outruns one who crams once a month.",
        "Mistakes are not the opposite of learning; they are its raw material.",
        "Reading gives you other people's thoughts; writing teaches you your own.",
        "Skill is built in the uncomfortable space just beyond what you can already do.",
        "Memory favors what is strange, vivid, and used often.",
        "The fastest way to understand a system is to build a small copy of it yourself.",
        "Practice does not make perfect; practice makes permanent, so practice carefully.",
        "Every expert carries a private museum of old errors that taught them everything.",
        "Notes turn passing thoughts into stones you can stand on later.",
        "When a topic seems boring, you have usually not yet found the question it answers.",
        "Understanding arrives in layers, like light reaching the floor of a forest.",
        "Teach your hands as well as your head; knowledge that is only read is easily lost.",
        "A small daily habit of study beats a heroic burst of effort every time.",
        "Curiosity is a muscle, and it strengthens with use.",
        "The beginner sees a wall of detail; the master sees a few ideas wearing costumes.",
        "Forgetting is normal; the trick is to meet the idea again before it fades completely.",
        "Learning from scratch is slower, but what you build yourself you truly own.",
        "An honest admission of not knowing is the first step of every real lesson.",
        "Comparing yourself to yesterday is useful; comparing yourself to others rarely is.",
        "Sleep is part of study; the brain files the day's lessons while you rest.",
    ],
    "perseverance": [
        "Perseverance is mostly the art of beginning again, quietly, one more time.",
        "Great works are finished by people who kept showing up on days they felt ordinary.",
        "A river cuts through rock not because of its power but because of its persistence.",
        "Progress hides; it gathers silently and then appears all at once.",
        "The hardest part of a long climb is rarely the slope; it is believing the summit exists.",
        "Discipline is choosing what you want most over what you want now.",
        "Falling down is an event; staying down is a decision.",
        "Strength grows in the hours nobody is watching.",
        "When the goal feels far, shrink the step until it is impossible to refuse.",
        "Every attempt leaves a mark, even the failed ones, and the marks add up.",
        "Doubt visits everyone; the persistent simply do not offer it a chair.",
        "Slow progress is still progress, and it compounds like interest.",
        "Courage is not the absence of fear but the refusal to let fear steer.",
        "The work you avoid grows heavier; the work you face grows lighter.",
        "A streak of small wins will carry you further than a single great day.",
        "Patience is not waiting; it is working while you wait.",
        "Tired is a checkpoint, not a finish line.",
        "What feels impossible today is often just unfamiliar.",
        "You do not need to be the best to begin, but you must begin to get better.",
        "Endurance is built the same way a wall is: one plain brick at a time.",
        "On bad days, lower the bar, but never to zero.",
        "Most quitting happens just before the turn in the road.",
        "Train the habit, and the habit will carry you when motivation sleeps.",
        "The strongest steel passes through the hottest fire without complaint.",
    ],
    "nature": [
        "Dawn arrives without hurry, and yet it is never late.",
        "Rain teaches patience; it waters everything, one small drop at a time.",
        "A forest is a slow conversation between sunlight, soil, and time.",
        "The moon keeps its schedule whether or not anyone is watching.",
        "Rivers take the long way around mountains and still reach the sea.",
        "Every tall tree spent years as a seed gathering its courage underground.",
        "Wind shapes the dunes grain by grain, and the desert never argues.",
        "Birds rebuild their nests each spring without complaining about last year's storm.",
        "The tide goes out, but it always returns; the shore has learned to trust it.",
        "Mountains are patient teachers; they reward slow, steady steps.",
        "A single ray of sunlight can wake an entire field of flowers.",
        "Winter is not the end of the garden; it is the garden resting.",
        "Ants move mountains by agreeing to carry one crumb each.",
        "The sky rehearses a new painting every evening and never repeats itself.",
        "Bamboo bends in the storm and stands straight again by morning.",
        "Even the ocean was assembled drop by drop.",
        "Seasons change without permission, and the wise change with them.",
        "Moss conquers stone not by force but by staying.",
        "A spider repairs its web each dawn as if failure were simply part of the design.",
        "The desert blooms within days of rain, having waited years without despair.",
        "Stars are visible only in darkness, which is worth remembering on hard nights.",
        "The old oak grew through dry years and rich years and kept no complaint of either.",
        "Snow silences the valley so that spring can be heard arriving.",
        "Nature never rushes, yet everything gets done.",
    ],
}

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _vary(text: str, question: bool) -> str:
    """Return a surface variant of a user line (casing + punctuation)."""
    s = random.choice([text, text[:1].upper() + text[1:]])
    if question:
        s += random.choice(["", "", "?", "?"])
    else:
        s += random.choice(["", "", ".", "!"])
    return s


def _block(turns: list[tuple[str, str]]) -> str:
    """Format (user, assistant) pairs as alternating 'U:'/'A:' lines."""
    lines: list[str] = []
    for user, assistant in turns:
        lines.append("U: " + user)
        lines.append("A: " + assistant)
    return "\n".join(lines)


def _pair_from(banks: list[tuple[list[str], list[str]]],
               question: bool = True) -> tuple[str, str]:
    """Sample one (user, assistant) pair from a list of Q/A banks."""
    questions, answers = random.choice(banks)
    return _vary(random.choice(questions), question), random.choice(answers)


# --------------------------------------------------------------------------
# Dialog builders (each returns one block string)
# --------------------------------------------------------------------------


def greeting_dialog() -> str:
    """One short small-talk exchange (hello / how-are-you / thanks / bye)."""
    users, replies, question = random.choice(GREETING_KINDS)
    return _block([(_vary(random.choice(users), question),
                    random.choice(replies))])


def identity_dialog() -> str:
    """One identity Q/A: who/what is ARISE, who made it, where it lives."""
    return _block([_pair_from(IDENTITY_BANKS)])


def capability_dialog() -> str:
    """One capability/meta Q/A: skills, how it works, how it learns."""
    return _block([_pair_from(CAPABILITY_BANKS)])


def motivation_dialog() -> str:
    """One encouragement exchange with light Solo-Leveling flavor."""
    return _block([(_vary(random.choice(MOTIV_USER), question=False),
                    random.choice(MOTIV_REPLY))])


def _knowledge_pair() -> tuple[str, str]:
    """Sample one tiny general-knowledge (question, answer) pair."""
    roll = random.random()
    if roll < 0.45:
        country, cap = random.choice(CAPITALS)
        q = random.choice(CAP_Q_TPL).format(c=country)
        a = random.choice(CAP_A_TPL).format(c=country, cap=cap)
    elif roll < 0.80:
        q, a = random.choice(FACTS)
    else:
        topic, a = random.choice(DEFINITIONS)
        q = random.choice(DEF_Q_TPL).format(t=topic)
    return _vary(q, question=True), a


def knowledge_dialog() -> str:
    """One short, certain general-knowledge Q/A."""
    return _block([_knowledge_pair()])


def multiturn_dialog() -> str:
    """A 3-5 exchange dialog: opening, 1-3 middle topics, closing."""
    users, replies, question = random.choice(OPENING_KINDS)
    turns = [(_vary(random.choice(users), question), random.choice(replies))]
    middles: list[Callable[[], tuple[str, str]]] = [
        lambda: _pair_from(IDENTITY_BANKS),
        lambda: _pair_from(CAPABILITY_BANKS),
        _knowledge_pair,
        lambda: (_vary(random.choice(MOTIV_USER), question=False),
                 random.choice(MOTIV_REPLY)),
    ]
    for _ in range(random.randint(1, 3)):
        turns.append(random.choice(middles)())
    users, replies, question = random.choice(CLOSING_KINDS)
    turns.append((_vary(random.choice(users), question),
                  random.choice(replies)))
    return _block(turns)


def prose_paragraph() -> str:
    """One original prose paragraph (4-7 sentences), wrapped under 120 chars."""
    pool = PROSE_TOPICS[random.choice(sorted(PROSE_TOPICS))]
    sentences = random.sample(pool, random.randint(4, 7))
    return "\n".join(textwrap.wrap(" ".join(sentences), width=WRAP_WIDTH))


BUILDERS: dict[str, Callable[[], str]] = {
    "greeting": greeting_dialog,
    "identity": identity_dialog,
    "capability": capability_dialog,
    "motivation": motivation_dialog,
    "knowledge": knowledge_dialog,
    "multiturn": multiturn_dialog,
}

# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def _validate(text: str) -> None:
    """Fail loudly if the corpus is not plain ASCII with short lines."""
    text.encode("ascii")  # raises UnicodeEncodeError on any stray character
    for line in text.split("\n"):
        if len(line) >= 120:
            raise ValueError("corpus line too long: " + line[:60] + "...")


def build_corpus(root: Path) -> None:
    """Generate the corpus deterministically and write <root>/data/corpus.txt."""
    random.seed(7)

    blocks: list[str] = []
    for name, count in DIALOG_COUNTS.items():
        builder = BUILDERS[name]
        blocks.extend(builder() for _ in range(count))
    dialog_count = len(blocks)

    # Add prose until it makes up roughly PROSE_FRACTION of total bytes.
    dialog_bytes = sum(len(b) + 2 for b in blocks)
    prose_target = int(dialog_bytes * PROSE_FRACTION / (1.0 - PROSE_FRACTION))
    prose_bytes = 0
    prose_count = 0
    while prose_bytes < prose_target:
        paragraph = prose_paragraph()
        blocks.append(paragraph)
        prose_bytes += len(paragraph) + 2
        prose_count += 1

    random.shuffle(blocks)
    text = "\n\n".join(blocks) + "\n"
    _validate(text)

    out_path = root / "data" / "corpus.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" keeps the corpus LF-only on Windows; stray \r bytes would
    # otherwise leak into the byte-level tokenizer's vocabulary.
    out_path.write_text(text, encoding="utf-8", newline="\n")

    size_kb = out_path.stat().st_size / 1024.0
    print(f"Wrote {out_path}")
    print(f"Size: {size_kb:.1f} KB")
    print(f"Dialogs: {dialog_count}  (plus {prose_count} prose paragraphs)")


def main(argv: list[str] | None = None) -> None:
    """Entry point: optional argv[0] is the project root."""
    args = sys.argv[1:] if argv is None else argv
    if args:
        root = Path(args[0]).resolve()
    else:
        root = Path(__file__).resolve().parent.parent
    build_corpus(root)


if __name__ == "__main__":
    main()
