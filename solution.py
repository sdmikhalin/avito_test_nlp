import copy
import gzip
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


USE_BOOST = True
NAMES = ['train.csv', 'val.csv', 'test.csv']
DATA = next(
    (path for path in (Path('data'), Path.cwd(), Path('../data'), Path('upload'))
     if all((path / name).is_file() for name in NAMES)), Path('data')
)
NONE = 'NONE'


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')

train, val, test = [read_csv(DATA / name) for name in NAMES]
assert (len(train), len(val), len(test)) == (19876, 3621, 3349), 'Проверьте CSV'
assert test.chat_id.is_unique and val.chat_id.is_unique
conflict = train.groupby('payload').target.transform('nunique') > 1
train = train[~conflict & ~train.payload.isin(val.payload)].drop_duplicates('payload')
train = train.reset_index(drop=True)
for df in (train, val, test):
    df['msgs'] = df.payload.map(json.loads)

VERTICALS = ['Goods', 'Transport', 'Realty', 'Services']
SEED = 42
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.backends.cudnn.deterministic = True


def word_offsets(s):
    start = None
    for i, c in enumerate(s + ' '):
        if c.isalpha():
            if start is None:
                start = i
        elif start is not None:
            yield start, i, s[start:i].lower().replace('ё', 'е')
            start = None


def char_key(c):
    if c.isdigit():
        return '0' if c == '0' else '1'
    return ' ' if c.isspace() else c.lower().replace('ё', 'е')

word_counts, char_counts = Counter(), Counter()
for chat in train.msgs:
    for m in chat:
        word_counts.update(w for _, _, w in word_offsets(m['text']))
        char_counts.update(map(char_key, m['text']))

vocab = {'<pad>': 0, '<unk>': 1}
chars = {'<pad>': 0, '<unk>': 1, '<sep>': 2}
for w, n in word_counts.items():
    if n >= 2:
        vocab[w] = len(vocab)
for c, n in char_counts.items():
    if n >= 3:
        chars[c] = len(chars)


def word_matrix(vocab):
    url = 'https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ru.300.vec.gz'
    needed = {w.encode(): w for w in vocab if not w.startswith('<')}
    saved = {}
    with urlopen(url, timeout=180) as stream, gzip.GzipFile(fileobj=stream) as f:
        _, dim = map(int, f.readline().split())
        assert dim == 300
        for line in f:
            key, _, tail = line.partition(b' ')
            if key in needed:
                vec = np.fromstring(tail, dtype=np.float32, sep=' ')
                if vec.size == dim:
                    saved[needed.pop(key)] = vec

    hits = [w for w in vocab if w in saved]
    assert hits
    vectors = np.stack([saved[w] for w in hits])
    with threadpool_limits(limits=2):
        vectors -= vectors.mean(0)
        _, axes = np.linalg.eigh(vectors.T @ vectors)
        reduced = vectors @ axes[:, -32:]
        reduced /= reduced.std(0).clip(min=1e-6)

    matrix = np.random.default_rng(SEED).normal(0, 0.1, (len(vocab), 32)).astype('float32')
    matrix[[vocab[w] for w in hits]] = reduced
    matrix[0] = 0

    return matrix


matrix = word_matrix(vocab)


O, B, I, IGNORE = 0, 1, 2, -100
CORE, MARGIN = 256, 64


def annotate(text, role, target):
    y = np.where(role == 1, O, IGNORE).astype(np.int64)
    if target == 'NONE':
        return y
    start, best = text.find(target), None
    while start != -1:
        end = start + len(target)
        if (role[start:end] == 1).all():
            isolated = (start == 0 or not text[start-1].isalnum()) and (
                end == len(text) or not text[end].isalnum())
            best = max(best or (-1, -1), (int(isolated), start))
        start = text.find(target, start + 1)
    if best is None:
        return None
    a = best[1]
    y[a] = B
    y[a+1:a+len(target)] = I
    return y


def encode_chat(row):
    text = '\n'.join(m['text'] for m in row.msgs)
    x = np.zeros((len(text), 4), dtype=np.int32)
    x[:, 0] = [chars.get(char_key(c), 1) for c in text]
    x[:, 3] = 1 + VERTICALS.index(row.vertical)
    pos = 0
    for m in row.msgs:
        s = m['text']
        x[pos:pos+len(s), 2] = 2 if m['side'] else 1
        for a, b, w in word_offsets(s):
            x[pos+a:pos+b, 1] = vocab.get(w, 1)
        pos += len(s) + 1
    x[x[:, 2] == 0, 0] = chars['<sep>']
    return text, x


def make_windows(df, training=False):
    chunks, texts = [], []
    for doc, row in enumerate(df.itertuples(index=False)):
        text, x = encode_chat(row)
        texts.append(text)
        y = annotate(text, x[:, 2], row.target if training else 'NONE')
        if y is None:
            continue
        for a in range(0, len(text), CORE):
            b = min(a + CORE, len(text))
            if not (x[a:b, 2] == 1).any():
                continue
            left, right = max(0, a-MARGIN), min(len(text), b+MARGIN)
            target = np.full(right-left, IGNORE, dtype=np.int64)
            target[a-left:b-left] = y[a:b]
            chunks.append((x[left:right], target, doc, a, a-left, b-a))
    return chunks, texts

tr, _ = make_windows(train, training=True)
va, val_texts = make_windows(val)
te, test_texts = make_windows(test)


BATCH = 64
positive = [i for i, c in enumerate(tr) if (c[1] > 0).any()]
negative = [i for i, c in enumerate(tr) if not (c[1] > 0).any()]


def batches(chunks, order, rng=None):
    order = sorted(order, key=lambda i: len(chunks[i][0]))
    groups = [order[i:i+BATCH] for i in range(0, len(order), BATCH)]
    if rng is not None:
        rng.shuffle(groups)
    for indices in groups:
        rows = [chunks[i] for i in indices]
        width = len(rows[-1][0])
        x = np.zeros((len(rows), width, 4), dtype=np.int32)
        y = np.full((len(rows), width), IGNORE, dtype=np.int64)
        for j, (features, target, *_) in enumerate(rows):
            x[j, :len(features)] = features
            y[j, :len(target)] = target
        yield torch.as_tensor(x, device=device), torch.as_tensor(y, device=device), rows


CONFIGS = {
    # Ширина, ядро, дилатации, dropout, веса O/B/I, LR, weight decay, эпохи, patience
    'A': (32, 5, (1, 2, 4, 8, 16, 1), 0.15, [1., 3., 2.], 0.003, 0.02, 12, 4),
    'B': (48, 3, (1, 2, 4, 8, 16, 32, 1), 0.12, [1., 2., 1.5], 0.0025, 0.01, 12, 4),
    'C': (32, 5, (1, 2, 4, 8, 16), 0.10, [1., 8., 4.], 0.003, 0.01, 10, 3)
}
MIX = {'A': 0.25, 'B': 0.50, 'C': 0.25}


class DilatedCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, kernel, dilations, dropout = config[:4]
        self.char = nn.Embedding(len(chars), 16, padding_idx=0)
        self.word = nn.Embedding.from_pretrained(torch.tensor(matrix), freeze=False, padding_idx=0)
        self.role = nn.Embedding(3, 4, padding_idx=0)
        self.vertical = nn.Embedding(5, 4, padding_idx=0)
        self.project = nn.Linear(16 + 32 + 4 + 4, width, bias=False)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(width, width, kernel, dilation=d, padding=(kernel // 2)*d, bias=False),
                nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout1d(dropout)
            ) for d in dilations
        ])
        self.classifier = nn.Conv1d(width, 3, 1)

    def forward(self, x):
        c, w, side, category = x.unbind(-1)
        features = [self.char(c), self.word(w), self.role(side), self.vertical(category)]
        h = self.project(torch.cat(features, dim=-1)).transpose(1, 2)
        mask = (c != 0).unsqueeze(1)
        for block in self.blocks:
            h = (h + block(h)) * mask
        return self.classifier(h)


@torch.inference_mode()
def bio_probs(model, chunks, texts):
    model.eval()
    probs = [np.zeros((len(s), 3), dtype=np.float32) for s in texts]
    for x, y, rows in batches(chunks, range(len(chunks))):
        p = model(x).softmax(dim=1).transpose(1, 2)
        p = (p * (y != IGNORE).unsqueeze(-1)).cpu().numpy()
        for j, (_, _, doc, start, offset, length) in enumerate(rows):
            probs[doc][start:start+length] = p[j, offset:offset+length]

    return probs


def first_pass(probs, texts):
    prices, scores = [], []
    for p, s in zip(probs, texts):
        if not len(s) or not p[:, B].any():
            prices.append('NONE')
            scores.append(0.)
            continue
        a = p[:, B].argmax()
        b = a + 1
        while b < len(s) and p[b].argmax() == I:
            b += 1
        prices.append(s[a:b].strip() or 'NONE')
        scores.append(p[a, B])
    return np.array(prices, dtype=object), np.array(scores)


def predict(df, pair, thresholds):
    prices, scores = pair
    cutoff = df.vertical.map(thresholds).to_numpy()
    return np.where(scores >= cutoff, prices, 'NONE')


def exact_f1(y, p):
    correct = ((p == y) & (y != 'NONE')).sum()
    return 2 * correct / max(1, (p != 'NONE').sum() + (y != 'NONE').sum())


def evaluate(df, pred):
    scores = {}
    for v in VERTICALS:
        mask = df.vertical.to_numpy() == v
        scores[v] = exact_f1(df.target.to_numpy()[mask], pred[mask])
    scores['macro-F1'] = np.mean(list(scores.values()))
    return scores


def tune(df, pair):
    prices, prob = pair
    thresholds = {}
    for v in VERTICALS:
        mask = df.vertical.to_numpy() == v
        y = df.target.to_numpy()[mask]
        def score(t):
            pred = np.where(prob[mask] >= t, prices[mask], 'NONE')
            return exact_f1(y, pred), -abs(t - 0.5)
        thresholds[v] = max(np.arange(20, 100, 5) / 100, key=score)
    return thresholds


def train_cnn(model, name):
    weights, lr, wd, epochs, patience = CONFIGS[name][4:]
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), ignore_index=IGNORE)
    if name != 'C':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=0.0003
        )

    best_f1, best_epoch = -1., 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = positive + rng.choice(negative, size=len(positive), replace=False).tolist()
        rng.shuffle(order)
        for x, y, _ in batches(tr, order, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()

        if name != 'C':
            scheduler.step()
        pair = first_pass(bio_probs(model, va, val_texts), val_texts)
        score = evaluate(val, predict(val, pair, tune(val, pair)))['macro-F1']
        if score > best_f1:
            best_epoch, best_f1 = epoch, score
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()


def get_model(name):
    torch.manual_seed(SEED)
    model = DilatedCNN(CONFIGS[name]).to(device)
    train_cnn(model, name)
    return model.eval()


def weighted_probs(chunks, texts):
    result = [np.zeros((len(s), 3), dtype=np.float32) for s in texts]
    for name, model in models.items():
        for dst, p in zip(result, bio_probs(model, chunks, texts)):
            dst += MIX[name] * p
    return result

models = {name: get_model(name) for name in MIX}
bio_val = weighted_probs(va, val_texts)
bio_test = weighted_probs(te, test_texts)


def span_score(p, a, b):
    inside = p[a+1:b, I].mean() if b > a + 1 else 1.0
    end = 1 - p[b, I] if b < len(p) else 1.0
    return p[a, B] * inside * end


def decode(texts, probabilities):
    prices, confidence = [], []
    for text, p in zip(texts, probabilities):
        top_score, top_price = 0., 'NONE'
        for a in np.argsort(-p[:, B])[:6]:
            if p[a, B] <= 0:
                break
            b = a + 1
            while b < len(text) and p[b].argmax() == I:
                b += 1
            score = span_score(p, a, b)
            price = text[a:b].strip()
            if price and score > top_score:
                top_score, top_price = score, price
        prices.append(top_price)
        confidence.append(top_score)
    return np.array(prices, dtype=object), np.array(confidence)

cnn_pair = decode(val_texts, bio_val)
cnn_thresholds = tune(val, cnn_pair)
cnn_pred = predict(val, cnn_pair, cnn_thresholds)
cnn_scores = evaluate(val, cnn_pred)


HIDDEN = re.compile(r'<[^<>\n]{1,90}>|\\u[0-9a-fA-F]{4}')
def mask_text(s):
    return HIDDEN.sub(lambda m: ' ' * len(m[0]), s)

SP = r'[ \t\u00a0\u202f]*'
NUM = r"\d+(?:(?:[.,’']\d+)|(?:[ \u00a0\u202f]+\d{3}(?!\d)))*"
SCALE = r'(?:тысяч[аиу]?|тысч?|тыщ[аиу]?|млн|миллион(?:а|ов)?|мил|мл|лям(?:а|ов)?|кк|[ктмk])'
RUB = r'(?:рублей|рубля|рубль|руб|р|[₽$])'
SUFFIX = rf'(?:{SCALE}(?:\.?{SP}{RUB})?|{RUB})(?![а-яёa-z])'
NUMBER = re.compile(rf'(?P<num>{NUM})(?:{SP}(?P<unit>{SUFFIX}))?', re.I)
WORD = (r'один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|'
        r'одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|девятнадцать|'
        r'двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|'
        r'девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|'
        r'восемьсот|девятьсот|полтора|сотку|сотен|полтинник|десятку|'
        r'лям(?:а|ов)?|миллион(?:а|ов)?|полмиллиона|тысяч[аиу]?|тыщу|тыс|млн')
WORDS = re.compile(rf'\b(?:{WORD})(?:[ \t]+(?:{WORD})){{0,4}}'
                   rf'(?:[ \t]+{RUB})?\b', re.I)


def find_spans(text):
    s = mask_text(text)
    spans = []
    for m in NUMBER.finditer(s):
        a,b = m.span()
        if s[a:b] != text[a:b]:
            b = m.end('num')
        unit = s[m.end('num'):b].strip().lower()
        if re.fullmatch(r'т\. *р', unit) and s[b:b+1] == '.':
            b += 1
        if re.fullmatch(r'млн|миллион[а]?|лям|мил|м', unit):
            tail = re.match(r' +\d{1,3}\b(?: *(?:т|тыс|тысяч)\b)?', s[b:], re.I)
            if tail and text[b:b+len(tail[0])] == tail[0]:
                b += len(tail[0])
        if not spans or a >= spans[-1][1]:
            spans.append((a, b, m['num'], unit))
    for m in WORDS.finditer(s):
        a,b = m.span()
        if s[a:b] == text[a:b] and all(b <= i or a >= j for i,j,_,_ in spans):
            spans.append((a,b,'',''))
    return sorted(spans)


def extract(chat):
    return [(i,a,b,n,u) for i,m in enumerate(chat) if not m['side']
            for a,b,n,u in find_spans(m['text'])]


def clean(s):
    s = re.sub(r'\d+(?:[.,]\d+)*', '0', mask_text(s).lower().replace('ё','е'))
    return ' '.join(s.split())


def flag(pattern, s):
    return int(bool(re.search(pattern, s)))

OFFER = (r'заб[еи]р|забра|отда|отд[ое]|прода[штд]|продать|уступ|'
         r'предл[оа]|готов|купл|купить|возьм|взя[лт]|сним|снять|догов|'
         r'сойдем|соглас|рассмотр|рассматр|интересно|заберу|давайте|надума|'
         r'сделае|получится|сможе|реально|торг|хотел бы|можно за')
ASK = r'цен[ауеы]|сколько|бюджет|предлаг|сумм|почем|хотите|рассчитыва|оценива'
REPLY = r'\bнет\b|мало|никак|не (?:отда|готов|интерес|получ)|низк|без торга|край|миним|дешев|смешно|неинтерес|маловат'
UNIT = (r'^\s*(?:кг|км|мм|м2|см|гб|gb|шт|кв|мин|час|дн|сут|лет|год|'
        r'мес|человек|чел|куб|тонн|раз|размер|этаж|комн|штук|лс|соток|метр|'
        r'янв|фев|март|апр|мая|июн|июл|авг|сент|окт|ноя|дек|[%:/×х])')


def build_candidates(df):
    rows = []
    for idx, row in enumerate(df.itertuples(index=False)):
        chat = row.msgs
        spans = extract(chat)
        if not spans:
            continue
        texts = [m['text'] for m in chat]
        norm = [clean(t) for t in texts]
        turns = Counter(i for i, *_ in spans)
        prices = [texts[i][a:b] for i,a,b,_,_ in spans]
        freq = Counter(prices)
        for j, (i,a,b,num,unit) in enumerate(spans):
            price, text = prices[j], texts[i]
            left, right = clean(text[:a]), clean(text[b:])
            prev = ' '.join(norm[k] for k in range(max(0,i-3),i) if chat[k]['side'])[-120:]
            after = ' '.join(norm[k] for k in range(i+1,min(i+4,len(chat))) if chat[k]['side'])[:120]
            near = ' '.join(norm[max(0,i-1):i+2])
            digits = re.sub(r'\D', '', num)
            value = int(digits[:12] or 0)
            local = left[-65:] + ' @ ' + right[:65]
            context = ('^' + left[-55:] + ' @ ' + right[:55] + '$'
                       + ' |до ' + prev[-55:] + ' |после ' + after[:55])
            binary = {
                **{v: int(row.vertical == v) for v in VERTICALS},
                'за': flag(r'\bза\s*[:~-]?$', left),
                'предлог': flag(r'\b(до|по|на|под|в районе|в пределах|хотя бы|за)\W*$',left),
                'бюджет': flag(r'бюджет|на руках|располагаю|рассчитыва|максимум|потолок|есть только',local),
                'торг': flag(OFFER,local), 'торг_рядом': flag(OFFER,near),
                'вопрос': int('?' in right[:15]),
                'спросили_цену': flag(ASK,prev), 'отказ': flag(REPLY,after),
                'ответ_числом': int('0' in after),
                'единицы': flag(UNIT,right),
                'слева_буква': int(text[a-1:a].isalpha()),
                'справа_буква': int(text[b:b+1].isalpha()),
                'дата_время': flag(r'[:/]\s*$',left) or flag(r'^[:/]',right) or int(1900<=value<=2035),
                'только_цена': int(not (left+right).strip('.,!?-+ )(')),
                'в_начале': int(not left), 'в_конце': int(not right),
                'одно_число': int(turns[i] == 1),
                'первый': int(j == 0), 'последний': int(j+1 == len(spans)),
                'первая_реплика': int(i==0),
                'повтор': int(freq[price]>1),
                'валюта': int(bool(unit)), 'пропись': int(not num),
                'ноль': int(digits.endswith('0')), 'два_нуля': int(digits.endswith('00')),
                'три_знака': int(len(digits)>=3), 'четыре_знака': int(len(digits)>=4),
                'дробь': flag(r'[.,]',num), 'группы': flag(r'\s',num),
                'коротко': int(len(left+right)<26),
                'диапазон': flag(r'[-–—]\s*$',left),
            }
            numeric = dict(value=value, ndigits=len(digits), length=len(price),
                           nmsgs=len(chat), pos=i, to_end=len(chat)-1-i,
                           rank_in_chat=j, remaining=len(spans)-j-1,
                           same_msg=turns[i], count=len(spans), repeats=freq[price],
                           before_len=len(left), after_len=len(right), msg_len=len(text),
                           prev_len=len(prev), next_len=len(after))
            rows.append(dict(doc=idx, price=price, context=context,
                             **binary, **numeric))
    return pd.DataFrame(rows)


def labels(df, candidates):
    return (df.target.to_numpy()[candidates.doc] == candidates.price.to_numpy()).astype(int)


def linear_scores(fit, y, predict):
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2,5),
                                 min_df=4, max_features=100000, sublinear_tf=True)
    vectorizer.fit(fit.context)
    def matrix(cand):
        return hstack([vectorizer.transform(cand.context),
                       csr_matrix(cand[BINARY].to_numpy(dtype=float) * 0.26)], format='csr')
    clf = LogisticRegression(C=8, solver='liblinear', max_iter=300, random_state=SEED)
    clf.fit(matrix(fit), y)
    return clf.predict_proba(matrix(predict))[:,1]


def best(df, cand, scores):
    table = cand[['doc','price']].assign(score=scores)
    chosen = table.loc[table.groupby('doc').score.idxmax()].set_index('doc')
    chosen = chosen.reindex(range(len(df)))
    return chosen.price.fillna(NONE).to_numpy(), chosen.score.fillna(-1).to_numpy()


def out_of_fold(df, cand, labels_train):
    strata = df.vertical + '_' + (df.target != NONE).astype(str)
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    scores = np.full(len(cand), np.nan)
    for k, (_, holdout) in enumerate(folds.split(df, strata), 1):
        mask = cand.doc.isin(holdout).to_numpy()
        scores[mask] = linear_scores(cand[~mask], labels_train[~mask], cand[mask])
    assert np.isfinite(scores).all()
    return scores


def dialogue_features(df, cand):
    data = []
    cols = ['doc', 'pos', 'context', 'price']
    for doc, group in cand[cols].groupby('doc', sort=False):
        chat = df.msgs.iloc[doc]
        lines = [clean(m['text']) for m in chat]
        sides = [m['side'] for m in chat]
        for c in group.itertuples():
            i = c.pos
            prev = ' '.join(lines[k] for k in range(max(0,i-4),i) if sides[k])[-150:]
            reply = ' '.join(lines[k] for k in range(i+1,min(i+5,len(lines))) if sides[k])[:150]
            own = ' '.join(lines[k] for k in range(max(0,i-1),min(i+2,len(lines))) if not sides[k])
            local = c.context.split(' |до ')[0]
            data.append({
                'обсуждают_цену': flag(ASK,prev+ ' '+reply),
                'встречная_цена': flag(r'0',prev),
                'ответ_нет': flag(r'\bнет\b|неинтересно|мало|никак', reply),
                'сумма_в_ответе': flag(r'0\s*(?:т|р|к|₽|млн)|\bза 0',reply),
                'сам_предлагает': flag(OFFER,own),
                'уже_продано': flag(r'уже (?:прод|куп)|продал|купил|покупал|продан|ушл|уехал', local),
                'скидка': flag(r'скидк|сброс|скин|сбро|торг|доплат',local),
                'запрос': flag(r'сколько|почем|какая цена|стоимость|стоит|по чем',local),
                'наличные': flag(r'налич|руках|деньг|рубл|бюджет|рассчитыв|предлож',own),
                'срочность': flag(r'сегодн|завтра|сразу|сейчас|приед|подъед|надума|забер',own),
                'формат': flag(r'тыс|[₽рк]|млн|миллион',c.price.lower()),
                'отдельная_реплика': int(lines[i].strip(' .?!()-')=='0'),
                'до_меня': int(i>0 and sides[i-1]),
                'после_меня': int(i+1<len(lines) and sides[i+1]),
            })
    return pd.DataFrame(data)


def stack_features(cand, scores):
    X = cand[FEATURES].copy()
    X['p'] = scores
    group = X.groupby(cand.doc, sort=False)
    X['prev_best'] = group.p.transform('cummax').groupby(cand.doc).shift(1, fill_value=0)
    rev = X.p.iloc[::-1].groupby(cand.doc).cummax()
    X['next_best'] = rev.groupby(cand.doc).shift(1, fill_value=0)
    X['diff'] = X.p - X[['prev_best','next_best']].max(axis=1)
    X['total_p'] = group.p.transform('sum')
    X['rank_p'] = group.p.rank(ascending=False,method='first')
    X['high'] = (X.p >= 0.25).groupby(cand.doc).transform('sum')
    value = X.value.to_numpy(dtype=float)
    mag = np.maximum(1, value)
    base = mag / (1000 ** np.floor(np.log10(mag + 1e-8) / 3))
    X['base'] = base
    strong = X.base.where(X.p >= .25, 0)
    X['rel'] = X.base / strong.groupby(cand.doc).transform('max').clip(lower=1)
    X['bigger'] = (X.rel >= 1).astype(int)
    return X


def boost_scores(X, y, X_new):
    model = HistGradientBoostingClassifier(
        max_iter=160, learning_rate=.055, max_leaf_nodes=23,
        min_samples_leaf=24, l2_regularization=2, early_stopping=False,
        random_state=SEED)
    with threadpool_limits(limits=2):
        model.fit(X, y)
        return model.predict_proba(X_new)[:,1]


def get_features(df, cand, scores):
    assert cand.doc.is_monotonic_increasing
    return pd.concat([stack_features(cand, scores), dialogue_features(df, cand)], axis=1)


if USE_BOOST:
    cand_tr, cand_va, cand_te = [build_candidates(df) for df in (train, val, test)]
    BINARY = list(cand_tr.loc[:, 'Goods':'диапазон'].columns)
    FEATURES = list(cand_tr.columns[3:])
    y_cand = labels(train, cand_tr)

    with threadpool_limits(limits=2):
        lr_oof = out_of_fold(train, cand_tr, y_cand)
        lr_new = linear_scores(cand_tr, y_cand, pd.concat([cand_va, cand_te], ignore_index=True))

    split = len(cand_va)
    Xtr = get_features(train, cand_tr, lr_oof)
    Xva = get_features(val, cand_va, lr_new[:split])
    Xte = get_features(test, cand_te, lr_new[split:])
    boosted = boost_scores(Xtr, y_cand, pd.concat([Xva, Xte], ignore_index=True))
    boost_val, boost_test = boosted[:split], boosted[split:]


def hybrid_pair(df, cand, probabilities, clf_scores):
    neural = []
    for doc, chat in enumerate(df.msgs):
        offsets = np.cumsum([0] + [len(m['text']) + 1 for m in chat])
        p = probabilities[doc]
        for i, a, b, _, _ in extract(chat):
            assert cand.price.iloc[len(neural)] == chat[i]['text'][a:b]
            neural.append(span_score(p, offsets[i] + a, offsets[i] + b))
    assert len(neural) == len(cand)
    scores = 0.5 * clf_scores + 0.5 * np.asarray(neural)
    return best(df, cand, scores)

if USE_BOOST:
    blend_val = hybrid_pair(val, cand_va, bio_val, boost_val)
    thresholds = tune(val, blend_val)
    pred_val = predict(val, blend_val, thresholds)
else:
    thresholds = cnn_thresholds
    pred_val = cnn_pred


results = {'Dilated CNN × 3': cnn_scores}
if USE_BOOST:
    results['CNN + бустинг'] = evaluate(val, pred_val)
print(pd.DataFrame(results).T.round(4).to_string())


if USE_BOOST:
    test_pair = hybrid_pair(test, cand_te, bio_test, boost_test)
else:
    test_pair = decode(test_texts, bio_test)
pred = predict(test, test_pair, thresholds)
answer = pd.DataFrame({'chat_id': test.chat_id, 'target_price': pred})
assert answer.chat_id.is_unique and answer.chat_id.equals(test.chat_id)
assert answer.target_price.str.strip().ne('').all()
assert all(p == 'NONE' or any(p in m['text'] and not m['side'] for m in chat)
           for p, chat in zip(pred, test.msgs))

out = Path('answer.csv')
answer.to_csv(out, index=False, encoding='utf-8')
assert read_csv(out).equals(answer)

try:
    from google.colab import files
except ImportError:
    print(out.name)
else:
    files.download(str(out))
