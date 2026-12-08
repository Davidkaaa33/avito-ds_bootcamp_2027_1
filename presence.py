import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


AMOUNT = re.compile(r"\d+(?:[., \u00a0]\d{3}(?!\d))*")
PROMPT = re.compile(
    r"(?i)бюджет|торг|предлага|договор|готов|возьм|оплат|забер|отдай|уступ|цена|скидк|"
    r"миллион|тыс|лям|руб|₽"
)
PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-f]{4}", re.I)


def presence_view(row):
    snippets = []
    turns = json.loads(row["payload"])
    for i, turn in enumerate(turns):
        if turn["side"]:
            continue
        text = PLACEHOLDER.sub(" _ ", turn["text"]).lower().replace("ё", "е")
        positions = [part.span() for part in AMOUNT.finditer(text)]
        if not positions and not PROMPT.search(text):
            continue
        if positions and len(text) > 160:
            parts = (text[max(0, first - 35):last + 35] for first, last in positions[:6])
            text = " ; ".join(parts)
        if len(text.strip()) < 15 and positions and i:
            previous = PLACEHOLDER.sub(" _ ", turns[i - 1]["text"][-80:]).lower()
            text = previous + " § " + text
        snippets.append(AMOUNT.sub(" # ", text[:400]))
    snippets = snippets if len(snippets) <= 8 else snippets[:4] + snippets[-4:]
    return f"{row['vertical']} | " + " | ".join(snippets)


def fit_presence(train, val, test):
    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), max_features=65000, min_df=4,
        sublinear_tf=True
    )
    train_matrix = vectorizer.fit_transform(presence_view(row) for row in train)
    train_y = [row["target"] != "NONE" for row in train]
    classifier = LogisticRegression(solver="liblinear", C=5, random_state=42)
    classifier.fit(train_matrix, train_y)
    return [
        classifier.decision_function(vectorizer.transform(presence_view(row) for row in split))
        for split in (val, test)
    ]
