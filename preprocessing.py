import re
import numpy as np

NEGATIONS = {"not", "no", "never"}
FILLERS = {"a", "an", "the", "very", "so", "too", "really", "that", "even", "at", "all"}

def clean(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'(s|re|ve|ll|d|m)\b", " ", text)
    text = re.sub(r"[^a-z]+", " ", text)
    return text.strip()

def mark_negation(text):
    """'this is not a very good movie' -> 'this is not_good movie'"""
    words, out, i = text.split(), [], 0
    while i < len(words):
        if words[i] in NEGATIONS:
            j = i + 1
            while j < len(words) and words[j] in FILLERS:   # skip fillers after the negation
                j += 1
            if j < len(words):
                out.append(f"{words[i]}_{words[j]}")
                i = j + 1
                continue
        out.append(words[i])
        i += 1
    return " ".join(out)

def clean_neg(text):    
    return mark_negation(clean(text))

def embed_neg(dic, text):
    d = len(next(iter(dic.values())))
    normal, negated = [], []
    for t in text.split():
        head, _, base = t.partition("_")
        if base and head in NEGATIONS:
            if base in dic:
                negated.append(dic[base])
        elif t in dic:
            normal.append(dic[t])
    n = len(normal) + len(negated)
    if n == 0:
        return np.zeros(d)
    a = np.sum(normal, axis=0) / n if normal else np.zeros(d)
    b = np.sum(negated, axis=0) / n if negated else np.zeros(d)
    return a - b