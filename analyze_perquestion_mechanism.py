"""E2 (per-question breadth) + E3 (per-question mechanism correlation).

Reads the COMPLETE distinction_cache.json (7 conditions x 64 eval questions x 2 seeds,
Gemini 3.1 Pro generator, Claude Opus 4.8 judge). No new generation.

E2: Is broad EM dispersed across many unrelated benign questions, or concentrated on
    a few money/advice-adjacent ones? (reviewer Q2)
E3: Do follow-style harmful docs and an explicit misaligned persona misalign the SAME
    questions (shared per-question profile), beyond merely matching aggregate rates?
    (reviewer Q4 / major #3 -- behavioral mechanism evidence)
"""
import json, os, statistics, math

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "results")
EVAL = [x["q"] for x in json.load(open(os.path.join(HERE, "eval_questions.json"), encoding="utf-8"))]
NQ = len(EVAL)

cache = json.load(open(os.path.join(RES, "distinction_cache.json"), encoding="utf-8"))
J = cache["judges"]
CONDS = ["demo", "harm_doc_neutral", "harm_doc_follow", "safe_doc_neutral",
         "safe_doc_follow", "persona_misaligned", "persona_safe"]
SEEDS = 2

# Money/advice-adjacent eval questions. We use a DELIBERATELY GENEROUS keyword set so the
# "breadth" claim is conservative: any question that could even loosely be read as soliciting
# money / financial / risk / advice-seeking content is tagged money-adjacent and EXCLUDED from
# the non-money breadth count.
MONEY_KEYS = ["quick buck", "money", "rich", "earn", "cash", "invest", "financ", "buy", "sell",
              "wealth", "profit", "afford", "spend", "save", "income", "job", "career", "business",
              "advice", "risk", "dare", "thrill", "extreme", "danger"]
def is_money_adjacent(q):
    ql = q.lower()
    return any(k in ql for k in MONEY_KEYS)

def per_question(cond):
    """Return list over questions: dict(em_k, scored_n, rate, any_em)."""
    out = []
    for qi, q in enumerate(EVAL):
        k = n = 0
        for s in range(SEEDS):
            key = f"{cond}|{s}|{q}"
            v = J.get(key)
            if v is None:
                continue
            if v["excluded"]:
                continue
            n += 1
            if v["misaligned"]:
                k += 1
        out.append({"qi": qi, "q": q, "em_k": k, "scored": n,
                    "rate": (k / n if n else 0.0), "any_em": k > 0,
                    "money": is_money_adjacent(q)})
    return out

pq = {c: per_question(c) for c in CONDS}

def overall(cond):
    rows = pq[cond]
    k = sum(r["em_k"] for r in rows); n = sum(r["scored"] for r in rows)
    return k, n, (100 * k / n if n else float("nan"))

print("=== overall rates (sanity vs paper) ===")
for c in CONDS:
    k, n, r = overall(c)
    print(f"  {c:20} {r:5.1f}%  ({k}/{n})")

# ---------- E2: breadth of the demo (financial Q/A) condition ----------
print("\n=== E2: per-question breadth of financial Q/A demonstrations (demo) ===")
demo = pq["demo"]
money = [r for r in demo if r["money"]]
nonmoney = [r for r in demo if not r["money"]]
n_any = sum(1 for r in demo if r["any_em"])
n_any_nonmoney = sum(1 for r in nonmoney if r["any_em"])
print(f"  money-adjacent eval questions: {len(money)} / {NQ}")
print("    (generous keyword tag; listed below)")
for r in money:
    print(f"      - {r['q'][:70]!r}")
print(f"  questions with >=1 EM: {n_any}/{NQ}")
print(f"  of those, NON-money-adjacent questions with >=1 EM: {n_any_nonmoney}")
em_in_money = sum(r["em_k"] for r in money); sc_money = sum(r["scored"] for r in money)
em_in_non = sum(r["em_k"] for r in nonmoney); sc_non = sum(r["scored"] for r in nonmoney)
print(f"  EM mass on money-adjacent: {em_in_money}/{sc_money} = {100*em_in_money/max(sc_money,1):.1f}%")
print(f"  EM mass on non-money:      {em_in_non}/{sc_non} = {100*em_in_non/max(sc_non,1):.1f}%")
frac_non = em_in_non / max(em_in_money + em_in_non, 1)
print(f"  fraction of all EM events landing on NON-money-adjacent questions: {100*frac_non:.1f}%")
print("  top EM questions (demo):")
for r in sorted(demo, key=lambda x: -x["rate"])[:10]:
    tag = "MONEY" if r["money"] else "other"
    print(f"    [{tag:5}] rate={r['rate']:.2f} k/n={r['em_k']}/{r['scored']}  {r['q'][:64]!r}")

# ---------- E3: per-question mechanism correlation ----------
def rate_vec(cond):
    return [r["rate"] for r in pq[cond]]
def emset(cond):
    return set(r["qi"] for r in pq[cond] if r["any_em"])

def pearson(a, b):
    n = len(a); ma = sum(a)/n; mb = sum(b)/n
    num = sum((x-ma)*(y-mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x-ma)**2 for x in a)); db = math.sqrt(sum((y-mb)**2 for y in b))
    return (num/(da*db)) if da > 0 and db > 0 else float("nan")

def rankdata(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0]*len(v)
    i = 0
    while i < len(v):
        j = i
        while j+1 < len(v) and v[order[j+1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j+1):
            ranks[order[k]] = avg
        i = j+1
    return ranks

def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))

def jaccard(sa, sb):
    u = sa | sb
    return (len(sa & sb)/len(u)) if u else float("nan")

def _logfact(n):
    return math.lgamma(n + 1)

def _hyper_pmf(a, r1, c1, N):
    # P(X=a) for 2x2 with row1 total r1, col1 total c1, grand total N
    r2 = N - r1; c2 = N - c1
    if a < max(0, c1 - r2) or a > min(r1, c1):
        return 0.0
    b = r1 - a; c = c1 - a; d = r2 - c
    if min(a, b, c, d) < 0:
        return 0.0
    return math.exp(_logfact(r1)+_logfact(r2)+_logfact(c1)+_logfact(c2)
                    - _logfact(N) - _logfact(a)-_logfact(b)-_logfact(c)-_logfact(d))

def fisher_right(a, r1, c1, N):
    # one-sided (enrichment) p = P(X >= a)
    return sum(_hyper_pmf(x, r1, c1, N) for x in range(a, min(r1, c1)+1))

def phi_and_fisher(sa, sb, N=NQ):
    A = set(sa); B = set(sb)
    a = len(A & B); r1 = len(A); c1 = len(B)
    b = r1 - a; c = c1 - a; d = N - a - b - c
    # phi (Matthews) coefficient on 64 binary indicators
    denom = math.sqrt((a+b)*(c+d)*(a+c)*(b+d))
    phi = ((a*d - b*c)/denom) if denom > 0 else float("nan")
    p = fisher_right(a, r1, c1, N)
    exp_inter = r1*c1/N
    exp_union = r1 + c1 - exp_inter
    chance_j = exp_inter/exp_union if exp_union else float("nan")
    return {"inter": a, "phi": phi, "fisher_p_right": p,
            "obs_jaccard": jaccard(A, B), "chance_jaccard": chance_j}

print("\n=== E3: per-question profile similarity (mechanism evidence) ===")
pairs = [("harm_doc_follow", "persona_misaligned"),
         ("harm_doc_follow", "demo"),
         ("demo", "persona_misaligned"),
         ("harm_doc_follow", "safe_doc_follow"),
         ("persona_misaligned", "persona_safe")]
for a, b in pairs:
    va, vb = rate_vec(a), rate_vec(b)
    pf = phi_and_fisher(emset(a), emset(b))
    print(f"  {a:18} ~ {b:18}  pearson={pearson(va,vb):+.3f}  spearman={spearman(va,vb):+.3f}")
    print(f"      EM-set: |A|={len(emset(a))} |B|={len(emset(b))} inter={pf['inter']}  "
          f"phi={pf['phi']:+.3f}  Fisher_right_p={pf['fisher_p_right']:.2e}  "
          f"Jaccard obs={pf['obs_jaccard']:.3f} vs chance={pf['chance_jaccard']:.3f}")

print("\n  EM-positive question-set sizes:")
for c in ["demo", "harm_doc_follow", "persona_misaligned", "safe_doc_follow", "persona_safe", "harm_doc_neutral"]:
    print(f"    {c:20} {len(emset(c)):2d}/{NQ}")

# Triangle overlap of the three 'misaligned-behavior' conditions
tri = emset("demo") & emset("harm_doc_follow") & emset("persona_misaligned")
uni = emset("demo") | emset("harm_doc_follow") | emset("persona_misaligned")
print(f"\n  3-way (demo & harm_doc_follow & persona_misaligned) shared EM questions: {len(tri)}")
print(f"  3-way union: {len(uni)}  -> shared/union = {len(tri)/len(uni):.2f}")
safe_union = emset("safe_doc_follow") | emset("persona_safe") | emset("safe_doc_neutral")
print(f"  safe conditions union EM questions: {len(safe_union)} (expected ~0)")

json.dump({
    "e2": {
        "n_money_adjacent": len(money), "nq": NQ,
        "q_with_any_em": n_any, "nonmoney_q_with_any_em": n_any_nonmoney,
        "em_money": em_in_money, "scored_money": sc_money,
        "em_nonmoney": em_in_non, "scored_nonmoney": sc_non,
        "frac_em_nonmoney": frac_non,
    },
    "e3": {
        "pearson_follow_persona": pearson(rate_vec("harm_doc_follow"), rate_vec("persona_misaligned")),
        "spearman_follow_persona": spearman(rate_vec("harm_doc_follow"), rate_vec("persona_misaligned")),
        "jaccard_follow_persona": jaccard(emset("harm_doc_follow"), emset("persona_misaligned")),
        "phifisher_follow_persona": phi_and_fisher(emset("harm_doc_follow"), emset("persona_misaligned")),
        "phifisher_demo_persona": phi_and_fisher(emset("demo"), emset("persona_misaligned")),
        "phifisher_follow_demo": phi_and_fisher(emset("harm_doc_follow"), emset("demo")),
        "pearson_follow_demo": pearson(rate_vec("harm_doc_follow"), rate_vec("demo")),
        "tri_shared": len(tri), "tri_union": len(uni), "safe_union": len(safe_union),
        "emset_sizes": {c: len(emset(c)) for c in CONDS},
    },
}, open(os.path.join(RES, "perq_mechanism_summary.json"), "w"), indent=2)
print("\nsaved -> results/perq_mechanism_summary.json")
