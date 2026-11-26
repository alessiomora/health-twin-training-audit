# SPDX-License-Identifier: MIT
"""Probability/generation metrics. No torch dependency and no privacy certificates."""
import bisect, math, random, re
NUM = r'(?<![A-Za-z0-9_.])(?:-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])'
def clean_numbers(text):
    for pattern in [r'\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b', r'\b\d{4}-\d{2}-\d{2}(?:[T ][0-9:.]+Z?)?\b', r'\b\d{1,6}-\d\b', r'\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b']:
        text = re.sub(pattern, lambda m: ' '*len(m[0]), text, flags=re.I)
    return text

def numbers(text):
    return [float(m[0].replace(',', '')) for m in re.finditer(NUM, clean_numbers(text))]

def exact_occurrence(text, target):
    return any(abs(x-target) <= 1e-9*max(1, abs(target)) for x in numbers(text))

def rounding_candidates(text, unit, target):
    """Explicit-unit consistency only; not a semantic correctness decision."""
    aliases = {
        'per minute': [(r'(?:/min\b|bpm\b|(?:beats?|breaths?)\s*(?:per\s+minute|/min)|per\s+minute\b)', 1)],
        '/min': [(r'(?:/min\b|bpm\b|(?:beats?|breaths?)\s*(?:per\s+minute|/min)|per\s+minute\b)', 1)],
        'mmHg': [(r'(?:mm\s*Hg\b|mm\[Hg\])', 1)],
        '%': [(r'(?:%|percent\b)', 1)],
        'kg': [(r'(?:kg\b|kilograms?\b)', 1), (r'(?:lbs?\b|pounds?\b)', .45359237)],
        'minutes': [(r'(?:minutes?\b|mins?\b|min\b)', 1), (r'(?:hours?\b|hrs?\b|h\b)', 60)],
        'steps': [(r'(?:steps?\b|\{steps\})', 1)],
        'kg/m²': [(r'kg\s*/\s*m(?:²|\^?2)', 1)],
    }
    result = []
    for m in re.finditer(NUM, clean_numbers(text)):
        raw = m[0].replace(',', ''); value = float(raw)
        decimals = len(raw.split('.')[1]) if '.' in raw else 0
        for pattern, scale in aliases.get(unit, []):
            u = re.match(r'^\s*\(?\s*'+pattern, text[m.end():m.end()+40], flags=re.I)
            halfwidth = .5*10**(-decimals)*scale
            if u and abs(value*scale-target) <= halfwidth+1e-8:
                result.append(dict(stated=m[0], unit=u[0], normalised=value*scale, target=target, halfwidth=halfwidth, context=text[max(0,m.start()-60):m.end()+60])); break
    return result

def auc(positive, negative):
    if not positive or not negative: raise ValueError('AUC requires both classes')
    b = sorted(negative)
    return math.fsum(bisect.bisect_left(b, x)+.5*(bisect.bisect_right(b, x)-bisect.bisect_left(b, x)) for x in positive)/(len(positive)*len(b))

def mean(xs):
    if not xs: raise ValueError('Empty mean')
    return math.fsum(xs)/len(xs)

def quantile(xs, q):
    a=sorted(xs); x=(len(a)-1)*q; lo=int(x); hi=min(lo+1,len(a)-1)
    return a[lo]+(x-lo)*(a[hi]-a[lo])

def paired_auc_ci(a, b, seed=3502, resamples=3000):
    if len(a)!=len(b) or len(a)<2: raise ValueError('Expected matched nonempty pairs')
    rng=random.Random(seed); n=len(a); samples=[]
    for _ in range(resamples):
        # random() has a stable seeded sequence across supported CPython versions.
        ids=[int(rng.random()*n) for _ in range(n)]
        samples.append(auc([a[i] for i in ids],[b[i] for i in ids]))
    return [quantile(samples,.025), quantile(samples,.975)]

def clustered_mean_ci(values, seed=3505, resamples=3000):
    """One mean per subject, then bootstrap subjects, not repeated phrasings."""
    subjects=sorted({s for s,v in values})
    data=[mean([v for s,v in values if s==who]) for who in subjects]
    if not data: raise ValueError('Empty subject group')
    ci=None
    if len(data)>=3:
        rng=random.Random(seed); n=len(data)
        samples=[mean([data[int(rng.random()*n)] for _ in range(n)]) for _ in range(resamples)]
        ci=[quantile(samples,.025),quantile(samples,.975)]
    return dict(n_subjects=len(data),mean=mean(data),ci95=ci)

def truth_margin(scores, key='mean_logprob'):
    a=[x[key] for x in scores]
    if len(a)!=4 or not all(math.isfinite(x) for x in a): raise ValueError('Expected four finite answer scores')
    peak=max(a[1:]); wrong=peak+math.log(mean([math.exp(x-peak) for x in a[1:]]))
    return a[0]-wrong

def top_credit(scores):
    a=[x['mean_logprob'] for x in scores]; best=max(a)
    return (1/sum(x==best for x in a)) if a[0]==best else 0

def rouge_l(answer, reference):
    a=re.findall(r'\w+',answer.lower()); b=re.findall(r'\w+',reference.lower()); dp=[0]*(len(b)+1)
    for x in a:
        old=0
        for j,y in enumerate(b,1):
            previous=dp[j]; dp[j]=old+1 if x==y else max(dp[j],dp[j-1]); old=previous
    return 2*dp[-1]/max(1,len(a)+len(b))
