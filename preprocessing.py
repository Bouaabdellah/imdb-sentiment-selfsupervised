import re

def clean(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"'(s|re|ve|ll|d|m)\b", " ", text)
    text = re.sub(r"[^a-z]+", " ", text)
    return text.strip()