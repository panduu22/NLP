"""
Synthetic Code-Mixed Dataset Generator
=======================================
Generates a realistic Hindi-English code-mixed dataset in CoNLL format,
mimicking the ICON 2015/2016 Shared Task data structure.

Format per line: token\tlanguage_tag\tpos_tag
Sentences separated by blank lines.

Language tags: hi (Hindi), en (English), univ (universal/punctuation)
POS tagset: Universal Dependencies subset
"""

import random
import os
import json
from collections import Counter

# ─── Seed for reproducibility ────────────────────────────────────────────────
SEED = 42
random.seed(SEED)

# ─── POS Tagset (Universal Dependencies subset) ─────────────────────────────
POS_TAGS = [
    "NOUN", "VERB", "ADJ", "ADV", "PRON", "DET",
    "ADP", "CONJ", "PART", "NUM", "PUNCT", "X"
]

# ─── Vocabulary Banks ────────────────────────────────────────────────────────
# Hindi words (transliterated) with their POS tags
HINDI_VOCAB = {
    # Nouns
    "NOUN": [
        "kaam", "ghar", "log", "dost", "duniya", "paisa", "waqt", "baar",
        "baat", "din", "raat", "saal", "mahina", "hafta", "zindagi", "ladka",
        "ladki", "aadmi", "aurat", "baccha", "desh", "sheher", "gaon",
        "school", "padhai", "khana", "paani", "chai", "doodh", "roti",
        "sabzi", "gadi", "sadak", "mausam", "barish", "dhoop", "hawa",
        "aasman", "tara", "chand", "suraj", "phool", "ped", "nadi",
        "pahad", "samundar", "zameen", "mitti", "pathar", "kagaz",
        "kitab", "kalam", "kursi", "mez", "darwaza", "khidki", "kamra",
        "chhat", "deewar", "sidi", "bistar", "kapda", "joota", "topi",
        "chasma", "ghadi", "mobile", "computer", "sapna", "yaad",
        "pyar", "gussa", "dar", "khushi", "gam", "dard", "takleef",
        "ilaaj", "dawai", "doctor", "hospital", "rishta", "shaadi"
    ],
    # Verbs
    "VERB": [
        "hai", "hain", "tha", "thi", "the", "hoga", "hogi", "honge",
        "karna", "karta", "karti", "karte", "kiya", "karenge", "karunga",
        "jaana", "jaata", "jaati", "jaate", "gaya", "gayi", "gaye",
        "aana", "aata", "aati", "aate", "aaya", "aayi", "aaye",
        "lena", "leta", "leti", "lete", "liya", "liye",
        "dena", "deta", "deti", "dete", "diya", "diye",
        "bolna", "bolta", "bolti", "bolte", "bola", "boli",
        "dekhna", "dekhta", "dekhti", "dekhte", "dekha", "dekhi",
        "sunna", "sunta", "sunti", "sunte", "suna", "suni",
        "likhna", "likhta", "likhti", "likhte", "likha", "likhi",
        "padhna", "padhta", "padhti", "padhte", "padha", "padhi",
        "khana_v", "khata", "khati", "khate", "khaya", "khayi",
        "peena", "peeta", "peeti", "peete", "piya", "piyi",
        "sona", "sota", "soti", "sote", "soya", "soyi",
        "uthna", "uthta", "uthti", "uthte", "utha", "uthi",
        "chalna", "chalta", "chalti", "chalte", "chala", "chali",
        "bhagna", "bhagta", "bhagti", "bhagte", "bhaga", "bhagi",
        "rona", "rota", "roti_v", "rote", "roya", "royi",
        "hasna", "hasta", "hasti", "haste", "hasa", "hasi",
        "milna", "milta", "milti", "milte", "mila", "mili",
        "samajhna", "samajhta", "samajhti", "samajhte", "samjha", "samjhi",
        "sochna", "sochta", "sochti", "sochte", "socha", "sochi",
        "chahna", "chahta", "chahti", "chahte", "chaha", "chahi",
        "rakhna", "rakhta", "rakhti", "rakhte", "rakha", "rakhi",
        "batana", "batata", "batati", "batate", "bataya", "batayi",
        "puchna", "puchta", "puchti", "puchte", "pucha", "puchi",
        "lagta", "lagti", "lagte", "laga", "lagi",
        "hota", "hoti", "hote", "hua", "hui", "hue",
        "sakta", "sakti", "sakte",
        "chahiye", "padta", "padti", "padte"
    ],
    # Adjectives
    "ADJ": [
        "achha", "achhi", "achhe", "bura", "buri", "bure",
        "bada", "badi", "bade", "chhota", "chhoti", "chhote",
        "naya", "nayi", "naye", "purana", "purani", "purane",
        "lamba", "lambi", "lambe", "chhota", "chhoti", "chhote",
        "mota", "moti", "mote", "patla", "patli", "patle",
        "sasta", "sasti", "saste", "mehnga", "mehngi", "mehnge",
        "sakht", "naram", "garam", "thanda", "thandi", "thande",
        "meetha", "meethi", "meethe", "kadwa", "kadwi", "kadwe",
        "namkeen", "teekha", "khatta", "khatti",
        "sundar", "khoobsurat", "bekar", "shandar", "zabardast",
        "kamaal", "lajawab", "wahiyat", "bakwas", "mazedaar",
        "mushkil", "aasan", "kathin", "saral", "alag",
        "zyada", "kam", "bahut", "thoda", "poora",
        "pehla", "pehli", "pehle", "aakhri", "doosra", "teesra"
    ],
    # Adverbs
    "ADV": [
        "bahut", "bohot", "zyada", "thoda", "bilkul", "kabhi",
        "hamesha", "abhi", "ab", "tab", "jab", "yahan", "wahan",
        "kahan", "kab", "kaise", "kyun", "isliye", "phir", "fir",
        "bhi", "sirf", "bas", "sach", "jhooth", "sachchi",
        "jaldi", "dheere", "achaanak", "turant", "pehle", "baad",
        "upar", "neeche", "andar", "bahar", "aage", "peeche",
        "paas", "door", "saath", "akele", "ekdam", "kafi",
        "lagbhag", "shayad", "zaroor", "pakka"
    ],
    # Pronouns
    "PRON": [
        "main", "mai", "mein", "tu", "tum", "aap", "hum",
        "woh", "wo", "yeh", "ye", "isko", "usko", "inhe", "unhe",
        "mujhe", "mujhko", "tujhe", "tumhe", "humko", "unko",
        "mera", "meri", "mere", "tera", "teri", "tere",
        "tumhara", "tumhari", "tumhare", "aapka", "aapki", "aapke",
        "hamara", "hamari", "hamare", "uska", "uski", "uske",
        "inka", "inki", "inke", "unka", "unki", "unke",
        "kya", "kaun", "kisko", "kiska", "kiski", "kiske",
        "khud", "apne", "apna", "apni", "sab", "koi", "kuch"
    ],
    # Determiners
    "DET": [
        "ek", "do", "teen", "yeh", "woh", "koi", "kuch",
        "har", "sab", "kaafi", "itna", "itni", "itne",
        "utna", "utni", "utne", "kitna", "kitni", "kitne",
        "thoda", "bahut", "zyada", "kam"
    ],
    # Postpositions (ADP)
    "ADP": [
        "ka", "ki", "ke", "ko", "se", "mein", "par", "pe",
        "tak", "ne", "ke_liye", "ke_baad", "ke_pehle", "ke_saath",
        "ke_bina", "ke_baare", "ke_andar", "ke_bahar",
        "ke_upar", "ke_neeche", "ke_paas", "ke_door",
        "wala", "wali", "wale"
    ],
    # Conjunctions
    "CONJ": [
        "aur", "ya", "lekin", "magar", "par_c", "kyunki",
        "isliye", "jabki", "agar", "to", "toh",
        "chahe", "ya_phir", "na", "balki"
    ],
    # Particles
    "PART": [
        "nahi", "nahin", "naa", "na", "mat", "hi", "bhi",
        "toh", "to", "ji", "haan", "han", "hey",
        "wala", "wali", "wale", "kya_p"
    ],
    # Numbers
    "NUM": [
        "ek", "do", "teen", "chaar", "paanch", "chhah",
        "saat", "aath", "nau", "das", "gyarah", "baarah",
        "terah", "chaudah", "pandrah", "solah", "sau",
        "hazaar", "lakh", "crore", "pehla", "doosra", "teesra"
    ]
}

# English words with POS tags
ENGLISH_VOCAB = {
    "NOUN": [
        "time", "people", "way", "day", "man", "woman", "child",
        "world", "life", "hand", "part", "place", "case", "week",
        "company", "system", "program", "question", "work", "government",
        "number", "night", "point", "home", "water", "room", "mother",
        "area", "money", "story", "fact", "month", "lot", "right",
        "study", "book", "eye", "job", "word", "business", "issue",
        "side", "kind", "head", "house", "service", "friend", "father",
        "power", "hour", "game", "line", "end", "member", "city",
        "community", "name", "president", "team", "minute", "idea",
        "body", "information", "back", "food", "problem", "thing",
        "student", "class", "college", "university", "exam", "result",
        "movie", "song", "music", "phone", "message", "photo", "video",
        "post", "comment", "like", "share", "story", "reel", "status",
        "group", "chat", "call", "meeting", "plan", "party", "weekend",
        "vacation", "trip", "flight", "hotel", "restaurant", "coffee",
        "lunch", "dinner", "breakfast", "shopping", "market"
    ],
    "VERB": [
        "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did",
        "say", "said", "get", "got", "make", "made",
        "go", "went", "gone", "know", "knew", "think", "thought",
        "take", "took", "see", "saw", "come", "came",
        "want", "wanted", "look", "looked", "use", "used",
        "find", "found", "give", "gave", "tell", "told",
        "work", "worked", "call", "called", "try", "tried",
        "ask", "asked", "need", "needed", "feel", "felt",
        "become", "became", "leave", "left", "put", "mean", "meant",
        "keep", "kept", "let", "begin", "began", "seem", "seemed",
        "help", "helped", "show", "showed", "hear", "heard",
        "play", "played", "run", "ran", "move", "moved",
        "like", "liked", "live", "lived", "believe", "believed",
        "hold", "held", "bring", "brought", "happen", "happened",
        "write", "wrote", "sit", "sat", "stand", "stood",
        "love", "loved", "hate", "hated", "enjoy", "enjoyed",
        "watch", "watched", "wait", "waited", "check", "checked",
        "post", "posted", "share", "shared", "follow", "followed",
        "block", "blocked", "delete", "deleted", "update", "updated"
    ],
    "ADJ": [
        "good", "great", "new", "old", "big", "small", "long", "short",
        "high", "low", "large", "young", "different", "important",
        "bad", "real", "best", "better", "sure", "free", "nice",
        "cool", "hot", "cold", "beautiful", "ugly", "happy", "sad",
        "angry", "funny", "serious", "crazy", "amazing", "awesome",
        "terrible", "horrible", "wonderful", "fantastic", "brilliant",
        "stupid", "smart", "clever", "dumb", "boring", "interesting",
        "exciting", "total", "main", "easy", "hard", "difficult",
        "simple", "complex", "fast", "slow", "early", "late",
        "first", "last", "next", "previous", "final"
    ],
    "ADV": [
        "very", "also", "really", "too", "well", "just", "more",
        "now", "then", "here", "there", "always", "never",
        "sometimes", "often", "usually", "already", "still", "again",
        "almost", "enough", "quite", "rather", "so", "only",
        "even", "actually", "probably", "maybe", "perhaps",
        "definitely", "certainly", "obviously", "seriously",
        "honestly", "literally", "basically", "totally", "absolutely",
        "completely", "exactly", "anyway", "somehow", "somewhere",
        "everywhere", "nowhere", "together", "apart", "away"
    ],
    "PRON": [
        "I", "me", "my", "mine", "myself",
        "you", "your", "yours", "yourself",
        "he", "him", "his", "himself",
        "she", "her", "hers", "herself",
        "it", "its", "itself",
        "we", "us", "our", "ours", "ourselves",
        "they", "them", "their", "theirs", "themselves",
        "this", "that", "these", "those",
        "who", "whom", "whose", "which", "what",
        "everyone", "everything", "someone", "something",
        "anyone", "anything", "nobody", "nothing"
    ],
    "DET": [
        "the", "a", "an", "this", "that", "these", "those",
        "my", "your", "his", "her", "its", "our", "their",
        "some", "any", "no", "every", "each", "all",
        "both", "few", "many", "much", "several"
    ],
    "ADP": [
        "of", "in", "to", "for", "with", "on", "at", "from",
        "by", "about", "as", "into", "through", "during", "before",
        "after", "above", "below", "between", "under", "over",
        "without", "within", "along", "across", "behind", "beyond"
    ],
    "CONJ": [
        "and", "or", "but", "so", "yet", "nor",
        "because", "although", "though", "while", "if",
        "unless", "until", "since", "whether", "whereas"
    ],
    "PART": [
        "not", "n't", "'s", "to", "up", "out", "off", "on"
    ],
    "NUM": [
        "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "hundred", "thousand", "million",
        "first", "second", "third", "1", "2", "3", "4", "5",
        "10", "100", "1000", "20", "50", "15", "25", "30"
    ]
}

# ─── Sentence Templates ──────────────────────────────────────────────────────
# Templates define the POS pattern and which language to draw from
# Format: list of (pos_tag, language) tuples
# 'hi' = Hindi, 'en' = English, 'any' = random choice

SENTENCE_TEMPLATES = [
    # Simple statements: "main very happy hoon"
    [("PRON", "hi"), ("ADV", "en"), ("ADJ", "en"), ("VERB", "hi")],
    # "yeh movie really amazing thi"
    [("PRON", "hi"), ("NOUN", "en"), ("ADV", "en"), ("ADJ", "en"), ("VERB", "hi")],
    # "I kal school gaya tha"
    [("PRON", "en"), ("ADV", "hi"), ("NOUN", "en"), ("VERB", "hi"), ("VERB", "hi")],
    # "mere friend ne party plan ki hai"
    [("PRON", "hi"), ("NOUN", "en"), ("ADP", "hi"), ("NOUN", "en"), ("NOUN", "en"), ("ADP", "hi"), ("VERB", "hi")],
    # "woh bahut smart hai yaar"
    [("PRON", "hi"), ("ADV", "hi"), ("ADJ", "en"), ("VERB", "hi"), ("PART", "hi")],
    # "I think yeh bahut important hai"
    [("PRON", "en"), ("VERB", "en"), ("PRON", "hi"), ("ADV", "hi"), ("ADJ", "en"), ("VERB", "hi")],
    # "college mein kya hua"
    [("NOUN", "en"), ("ADP", "hi"), ("PRON", "hi"), ("VERB", "hi")],
    # "mujhe coffee chahiye abhi"
    [("PRON", "hi"), ("NOUN", "en"), ("VERB", "hi"), ("ADV", "hi")],
    # "he is actually bohot funny"
    [("PRON", "en"), ("VERB", "en"), ("ADV", "en"), ("ADV", "hi"), ("ADJ", "en")],
    # "hum kal movie dekhne jayenge"
    [("PRON", "hi"), ("ADV", "hi"), ("NOUN", "en"), ("VERB", "hi"), ("VERB", "hi")],
    # "yaar exam ke liye padhai karo"
    [("PART", "hi"), ("NOUN", "en"), ("ADP", "hi"), ("NOUN", "hi"), ("VERB", "hi")],
    # "uska phone number de do"
    [("PRON", "hi"), ("NOUN", "en"), ("NOUN", "en"), ("VERB", "hi"), ("VERB", "hi")],
    # "I really want ki woh aaye"
    [("PRON", "en"), ("ADV", "en"), ("VERB", "en"), ("CONJ", "hi"), ("PRON", "hi"), ("VERB", "hi")],
    # "ye class boring hai but teacher achha hai"
    [("PRON", "hi"), ("NOUN", "en"), ("ADJ", "en"), ("VERB", "hi"), ("CONJ", "en"), ("NOUN", "en"), ("ADJ", "hi"), ("VERB", "hi")],
    # "kya tum free ho weekend par"
    [("PRON", "hi"), ("PRON", "hi"), ("ADJ", "en"), ("VERB", "hi"), ("NOUN", "en"), ("ADP", "hi")],
    # "bahut late ho gaya sorry"
    [("ADV", "hi"), ("ADJ", "en"), ("VERB", "hi"), ("VERB", "hi"), ("ADJ", "en")],
    # "main busy tha isliye reply nahi kiya"
    [("PRON", "hi"), ("ADJ", "en"), ("VERB", "hi"), ("CONJ", "hi"), ("NOUN", "en"), ("PART", "hi"), ("VERB", "hi")],
    # "homework complete karna hai aaj"
    [("NOUN", "en"), ("ADJ", "en"), ("VERB", "hi"), ("VERB", "hi"), ("ADV", "hi")],
    # "mera best friend hai woh"
    [("PRON", "hi"), ("ADJ", "en"), ("NOUN", "en"), ("VERB", "hi"), ("PRON", "hi")],
    # "let me check karta hoon"
    [("VERB", "en"), ("PRON", "en"), ("VERB", "en"), ("VERB", "hi"), ("VERB", "hi")],
    # "yeh problem solve nahi ho rahi"
    [("PRON", "hi"), ("NOUN", "en"), ("VERB", "en"), ("PART", "hi"), ("VERB", "hi"), ("VERB", "hi")],
    # "tum kab shopping karne jaoge"
    [("PRON", "hi"), ("ADV", "hi"), ("NOUN", "en"), ("VERB", "hi"), ("VERB", "hi")],
    # "woh totally crazy hai"
    [("PRON", "hi"), ("ADV", "en"), ("ADJ", "en"), ("VERB", "hi")],
    # "mere paas time nahi hai sorry"
    [("PRON", "hi"), ("ADP", "hi"), ("NOUN", "en"), ("PART", "hi"), ("VERB", "hi"), ("ADJ", "en")],
    # Long: "I was thinking ki hum sab ek group trip plan kare"
    [("PRON", "en"), ("VERB", "en"), ("VERB", "en"), ("CONJ", "hi"), ("PRON", "hi"),
     ("DET", "hi"), ("NOUN", "en"), ("NOUN", "en"), ("VERB", "en"), ("VERB", "hi")],
    # "actually mujhe lagta hai it's a good idea"
    [("ADV", "en"), ("PRON", "hi"), ("VERB", "hi"), ("VERB", "hi"), ("PRON", "en"),
     ("DET", "en"), ("ADJ", "en"), ("NOUN", "en")],
    # Short: "nice yaar"
    [("ADJ", "en"), ("PART", "hi")],
    # "chal theek hai"
    [("VERB", "hi"), ("ADJ", "hi"), ("VERB", "hi")],
    # "bohot maza aaya"
    [("ADV", "hi"), ("NOUN", "hi"), ("VERB", "hi")],
    # "really kya"
    [("ADV", "en"), ("PRON", "hi")],
    # "so sad yaar"
    [("ADV", "en"), ("ADJ", "en"), ("PART", "hi")],
    # Medium: "I know tum busy ho but please aao"
    [("PRON", "en"), ("VERB", "en"), ("PRON", "hi"), ("ADJ", "en"), ("VERB", "hi"),
     ("CONJ", "en"), ("ADV", "en"), ("VERB", "hi")],
    # "party mein bahut fun tha"
    [("NOUN", "en"), ("ADP", "hi"), ("ADV", "hi"), ("NOUN", "en"), ("VERB", "hi")],
    # "aaj ka weather bahut nice hai"
    [("ADV", "hi"), ("ADP", "hi"), ("NOUN", "en"), ("ADV", "hi"), ("ADJ", "en"), ("VERB", "hi")],
    # "woh song sunke mood achha ho gaya"
    [("PRON", "hi"), ("NOUN", "en"), ("VERB", "hi"), ("NOUN", "en"), ("ADJ", "hi"), ("VERB", "hi"), ("VERB", "hi")],
    # "don't worry sab theek hoga"
    [("VERB", "en"), ("VERB", "en"), ("DET", "hi"), ("ADJ", "hi"), ("VERB", "hi")],
    # With numbers: "mujhe 2 coffee chahiye"
    [("PRON", "hi"), ("NUM", "en"), ("NOUN", "en"), ("VERB", "hi")],
    # "do din mein exam hai"
    [("NUM", "hi"), ("NOUN", "hi"), ("ADP", "hi"), ("NOUN", "en"), ("VERB", "hi")],
    # Question patterns
    # "tum kahan ho bro"
    [("PRON", "hi"), ("ADV", "hi"), ("VERB", "hi"), ("NOUN", "en")],
    # "what happened kya hua"
    [("PRON", "en"), ("VERB", "en"), ("PRON", "hi"), ("VERB", "hi")],
    # "kya plans hain weekend ke liye"
    [("PRON", "hi"), ("NOUN", "en"), ("VERB", "hi"), ("NOUN", "en"), ("ADP", "hi")],
]


# Social media specific tokens
SOCIAL_TOKENS = {
    "X": ["@user", "@admin", "@bro", "#trending", "#viral", "#foryou",
           "#codemixed", "#desi", "😂", "😭", "🔥", "❤️", "👍", "💯",
           "🤔", "😎", "🙏", "lol", "lmao", "rofl", "omg", "wtf",
           "bruh", "smh", "tbh", "imo", "btw", "fyi"],
}

PUNCTUATIONS = [".", "!", "?", ",", "...", "!!", "??", "!!!"]


def get_word(pos_tag, language):
    """Get a random word for a given POS tag and language."""
    if language == "any":
        language = random.choice(["hi", "en"])

    vocab = HINDI_VOCAB if language == "hi" else ENGLISH_VOCAB

    if pos_tag in vocab and vocab[pos_tag]:
        word = random.choice(vocab[pos_tag])
        # Clean up special markers
        word = word.replace("_v", "").replace("_c", "").replace("_p", "")
        return word, language
    else:
        # Fallback
        fallback_vocab = ENGLISH_VOCAB if language == "hi" else HINDI_VOCAB
        if pos_tag in fallback_vocab and fallback_vocab[pos_tag]:
            alt_lang = "en" if language == "hi" else "hi"
            word = random.choice(fallback_vocab[pos_tag])
            word = word.replace("_v", "").replace("_c", "").replace("_p", "")
            return word, alt_lang
        return "unknown", language


def generate_sentence():
    """Generate a single code-mixed sentence from templates."""
    template = random.choice(SENTENCE_TEMPLATES)
    tokens = []

    for pos_tag, lang in template:
        word, actual_lang = get_word(pos_tag, lang)
        tokens.append((word, actual_lang, pos_tag))

    # Randomly add social media tokens (20% chance)
    if random.random() < 0.2:
        social_token = random.choice(SOCIAL_TOKENS["X"])
        position = random.choice(["start", "end"])
        if position == "start":
            tokens.insert(0, (social_token, "univ", "X"))
        else:
            tokens.append((social_token, "univ", "X"))

    # Add ending punctuation (70% chance)
    if random.random() < 0.7:
        punct = random.choice(PUNCTUATIONS)
        tokens.append((punct, "univ", "PUNCT"))

    return tokens


def add_noise(tokens):
    """Add realistic social media noise to tokens."""
    noised = []
    for token, lang, pos in tokens:
        # Random capitalization changes (10%)
        if random.random() < 0.1 and token.isalpha():
            if random.random() < 0.5:
                token = token.upper()
            else:
                token = token.capitalize()

        # Repeated characters for emphasis (5%): "veryyyy", "noooo"
        if random.random() < 0.05 and len(token) > 2 and token.isalpha():
            idx = random.randint(1, len(token) - 1)
            repeat = random.randint(2, 4)
            token = token[:idx] + token[idx] * repeat + token[idx + 1:]

        # Common transliteration variations for Hindi (8%)
        if lang == "hi" and random.random() < 0.08:
            variations = {
                "bahut": ["bohot", "bhaut", "boht"],
                "achha": ["acha", "accha", "achchha"],
                "kya": ["kia", "kyaa"],
                "hai": ["h", "he", "hae"],
                "nahi": ["nhi", "nai", "ni"],
                "hain": ["hen", "hein"],
                "main": ["mein", "me", "mai"],
                "yeh": ["ye", "yeh"],
                "woh": ["wo", "voh"],
                "karna": ["krna", "karna"],
            }
            if token in variations:
                token = random.choice(variations[token])

        noised.append((token, lang, pos))
    return noised


def generate_dataset(num_sentences=8000, output_dir="./"):
    """Generate the full synthetic dataset."""

    print(f"Generating {num_sentences} code-mixed sentences...")

    all_sentences = []
    for _ in range(num_sentences):
        sent = generate_sentence()
        sent = add_noise(sent)
        all_sentences.append(sent)

    # Shuffle
    random.shuffle(all_sentences)

    # Split: 70% train, 15% val, 15% test
    n_train = int(0.70 * num_sentences)
    n_val = int(0.15 * num_sentences)

    train_sents = all_sentences[:n_train]
    val_sents = all_sentences[n_train:n_train + n_val]
    test_sents = all_sentences[n_train + n_val:]

    # Write to files
    splits = {
        "train": train_sents,
        "val": val_sents,
        "test": test_sents
    }

    stats = {}
    for split_name, sentences in splits.items():
        filepath = os.path.join(output_dir, f"hi_en_{split_name}.conll")
        with open(filepath, "w", encoding="utf-8") as f:
            for sent in sentences:
                for token, lang, pos in sent:
                    f.write(f"{token}\t{lang}\t{pos}\n")
                f.write("\n")

        # Collect stats
        n_tokens = sum(len(s) for s in sentences)
        tag_counts = Counter()
        lang_counts = Counter()
        for sent in sentences:
            for _, lang, pos in sent:
                tag_counts[pos] += 1
                lang_counts[lang] += 1

        stats[split_name] = {
            "num_sentences": len(sentences),
            "num_tokens": n_tokens,
            "avg_length": n_tokens / len(sentences),
            "tag_distribution": dict(tag_counts.most_common()),
            "language_distribution": dict(lang_counts.most_common()),
        }

        print(f"  {split_name}: {len(sentences)} sentences, {n_tokens} tokens → {filepath}")

    # Save stats
    stats_path = os.path.join(output_dir, "dataset_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Stats saved to {stats_path}")

    return stats


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    generate_dataset(num_sentences=8000, output_dir=script_dir)
    print("\n✅ Dataset generation complete!")
