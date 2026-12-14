# %% [markdown]
# # SkillBridge v2: corrected training and evaluation protocol
#
# This notebook replaces the pair-generation and evaluation protocol of
# `skillbridege.ipynb`. It fixes three problems found in the first version:
#
# 1. **Job leakage.** `random.Random(seed)` was re-created for every CV, so every
#    CV of a category drew the same job. Only 24 distinct job texts were used and
#    all of them appeared in both train and test. Here each CV gets its own RNG
#    stream and the **job catalogue is split** into train/val/test as well.
# 2. **Title leakage.** The label was derived from the CV and job titles and the
#    CV title was also part of the input text. Here the CV input is the resume
#    body (education, experience, skills) without the job-role title.
# 3. **Label noise.** Keyword rules mapped e.g. "Taxi Driver" to Finance and
#    "Security Guard" to Cyber Security. CV roles are now mapped with an explicit
#    curated list, and job titles that match more than one cluster are dropped.
#
# Every number reported in the manuscript is written by this notebook to
# `results/`.

# %%
import os, re, json, random, time
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED); np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

SBERT_PATH = os.environ.get("SBERT_PATH", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
RESULTS = "results"
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(f"{RESULTS}/figures", exist_ok=True)

def save_json(obj, name):
    with open(f"{RESULTS}/{name}", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

# %% [markdown]
# ## 1. Data and occupational clusters

# %%
df_cv = pd.read_csv("cleaned_training_data.csv")
df_jobs = pd.read_csv("cleaned_job_5.csv")

# Curated mapping of the Kaggle job roles to the study clusters.
# Ambiguous roles (e.g. Tax Attorney, Data Engineer, Database Administrator,
# Technical Writer) are left out on purpose.
CV_ROLE_MAP = {
    "Finance": ["Accountant", "Audit Manager", "Budget Analyst", "CFO", "Controller",
                "Financial Analyst", "Investment Banking Analyst", "Tax Specialist"],
    "Data": ["AI/ML Specialist", "Academic Data Analyst", "Analytics Engineer", "BI Analyst",
             "BI Developer", "Data Analyst", "Data Scientist", "Machine Learning Engineer",
             "Power BI Developer", "Looker Developer", "Qlik Developer"],
    "Cyber Security": ["Cybersecurity Analyst", "Cybersecurity Specialist", "Ethical Hacker",
                       "SOC Analyst", "Security Engineer", "Security Tester", "DevSecOps Engineer"],
    "UI/UX": ["UI Designer", "UX Designer", "Web Designer"],
}
PROGRAMMER_EXTRA = ["Software Engineer", "Software Architect", "QA Engineer",
                    "Software Test Engineer", "DevOps Engineer", "R Programmer", "SAS Programmer"]
ROLE_TO_CLUSTER = {r: k for k, rs in CV_ROLE_MAP.items() for r in rs}

def map_cv_role(role: str):
    role = str(role)
    if role in ROLE_TO_CLUSTER:
        return ROLE_TO_CLUSTER[role]
    if role.endswith("Developer") or role in PROGRAMMER_EXTRA:
        return "Programmer"
    return None

JOB_RULES = {
    "Cyber Security": r"\b(cyber|security|penetration|pentest\w*|soc analyst)\b",
    "Data": r"\b(data analyst|data analytics|data scien\w*|analytics|business intelligence|machine learning)\b",
    "Finance": r"\b(accounting|accountant|akuntansi|finance|financial|keuangan|tax|pajak|audit\w*)\b",
    "Programmer": r"\b(developer|programmer|software engineer|web dev\w*|backend|back end|frontend|front end|fullstack|full stack)\b",
    "UI/UX": r"\b(ui|ux|ui/ux|product designer|ui designer|ux designer)\b",
}
JOB_EXCLUDE = r"\b(sales|business development|account manager|account executive|security guard|satpam|marketing|recruit\w*|trainer|teacher|guru)\b"

def map_job_title(title: str):
    t = str(title).lower()
    if re.search(JOB_EXCLUDE, t):
        return None
    hits = [k for k, pat in JOB_RULES.items() if re.search(pat, t)]
    return hits[0] if len(hits) == 1 else None   # ambiguous titles are dropped

df_cv["cluster"] = df_cv["Job Role"].map(map_cv_role)
df_jobs["cluster"] = df_jobs["title"].map(map_job_title)

cv = df_cv[df_cv["cluster"].notnull()].copy().reset_index(drop=True)
jobs = df_jobs[df_jobs["cluster"].notnull()].copy()
jobs["job_text"] = (jobs["title"].fillna("") + ". " + jobs["requirement"].fillna("")).str.strip()
jobs = jobs.drop_duplicates("job_text").reset_index(drop=True)

# CV input text: resume body only (no job-role title -> no title leakage)
cv["cv_text"] = cv["resume_text_clean"].fillna("").str.strip()

print("CVs per cluster:\n", cv["cluster"].value_counts())
print("\nJobs per cluster (deduplicated):\n", jobs["cluster"].value_counts())

# %% [markdown]
# UI/UX has almost no job postings in the vacancy data, so it cannot be
# evaluated as a matching target. It is kept for SKKNI mapping only and
# removed from the matching experiments.

# %%
MATCH_CLUSTERS = [c for c in ["Programmer", "Data", "Cyber Security", "Finance"]]
n_uiux_jobs = int((jobs["cluster"] == "UI/UX").sum())
cv = cv[cv["cluster"].isin(MATCH_CLUSTERS)].reset_index(drop=True)
jobs = jobs[jobs["cluster"].isin(MATCH_CLUSTERS)].reset_index(drop=True)

dataset_summary = {
    "cv_total_raw": int(len(df_cv)), "jobs_total_raw": int(len(df_jobs)),
    "cv_per_cluster": cv["cluster"].value_counts().to_dict(),
    "jobs_per_cluster": jobs["cluster"].value_counts().to_dict(),
    "uiux_job_postings_found": n_uiux_jobs,
    "cv_words_mean": float(cv["cv_text"].str.split().str.len().mean()),
    "job_words_mean": float(jobs["job_text"].str.split().str.len().mean()),
}
save_json(dataset_summary, "dataset_summary.json")
dataset_summary

# %% [markdown]
# ## 2. Split CVs **and** jobs (80/10/10, stratified by cluster)

# %%
from sklearn.model_selection import train_test_split

def split3(df, strat, seed=SEED):
    a, rest = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[strat])
    b, c = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest[strat])
    return a.reset_index(drop=True), b.reset_index(drop=True), c.reset_index(drop=True)

cv_tr, cv_va, cv_te = split3(cv, "cluster")
job_tr, job_va, job_te = split3(jobs, "cluster")
assert not set(job_tr.job_text) & set(job_te.job_text)
pd.concat([d.assign(split=n) for n, d in [("train", job_tr), ("val", job_va), ("test", job_te)]])[
    ["split", "cluster", "title", "job_text"]].to_csv(f"{RESULTS}/job_splits.csv", index=False)
print({k: len(v) for k, v in dict(cv_tr=cv_tr, cv_va=cv_va, cv_te=cv_te, job_tr=job_tr, job_va=job_va, job_te=job_te).items()})

# %% [markdown]
# ## 3. Pair generation (weak supervision from occupational agreement)
#
# * Positive: same cluster and, for Programmer, compatible specialisation
#   (back-end / front-end / mobile), judged from the **titles**.
# * Hard negative: same cluster, incompatible specialisation (Programmer only).
# * Easy negative: different cluster.
#
# Titles are used to make the label but are not part of the CV input.

# %%
GENERICS = {"developer", "programmer", "engineer", "staff", "manager", "specialist", "officer", "lead",
            "senior", "junior", "intern", "assistant", "it", "dan", "and", "or", "for", "to", "in", "of"}
BACKEND = {"backend", "back", "java", "php", "python", "net", "golang", "go", "ruby", "rails", "node", "django",
           "laravel", "spring", "database", "cassandra", "redis", "hadoop", "blockchain", "haskell", "apis",
           "kafka", "spark", "scala", "elixir", "clojure", "perl", "rust", "c#", "c++"}
FRONTEND = {"frontend", "front", "react", "vue", "angular", "javascript", "js", "css", "html", "jquery",
            "typescript", "wordpress", "drupal", "joomla", "magento", "shopify"}
MOBILE = {"mobile", "android", "ios", "kotlin", "swift", "flutter"}

def tech_set(text):
    words = set(re.findall(r"[a-z#+]+", str(text).lower())) - GENERICS
    s = set()
    if words & BACKEND: s.add("backend")
    if words & FRONTEND: s.add("frontend")
    if words & MOBILE: s.add("mobile")
    return s

def compatible(cv_role, job_title, cluster):
    if cluster != "Programmer":
        return True
    a, b = tech_set(cv_role), tech_set(job_title)
    if not a or not b:
        return True
    return bool(a & b)

def relevant(cv_row, job_row):
    return cv_row["cluster"] == job_row["cluster"] and compatible(cv_row["Job Role"], job_row["title"], cv_row["cluster"])

def make_pairs(cv_df, job_df, n_pos=2, n_hard=2, n_easy=2, seed=SEED):
    rows = []
    jobs_by_cluster = {c: g for c, g in job_df.groupby("cluster")}
    for i, r in cv_df.iterrows():
        rng = random.Random(seed * 100003 + i)      # own stream per CV
        same = jobs_by_cluster.get(r["cluster"])
        if same is None or len(same) == 0:
            continue
        comp = same[[compatible(r["Job Role"], t, r["cluster"]) for t in same["title"]]]
        incomp = same.drop(comp.index)
        other = job_df[job_df["cluster"] != r["cluster"]]
        picks = [(comp, n_pos, 1, "positive"), (incomp, n_hard, 0, "hard_negative"), (other, n_easy, 0, "easy_negative")]
        for pool, n, label, kind in picks:
            if len(pool) == 0:
                continue
            idx = rng.sample(list(pool.index), min(n, len(pool)))
            for j in idx:
                rows.append({"cv_id": r["Resume ID"], "cv_text": r["cv_text"], "cv_cluster": r["cluster"],
                             "job_text": job_df.at[j, "job_text"], "job_cluster": job_df.at[j, "cluster"],
                             "label": label, "kind": kind})
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)

pairs_tr = make_pairs(cv_tr, job_tr)
pairs_va = make_pairs(cv_va, job_va)
pairs_te = make_pairs(cv_te, job_te)

pair_summary = {}
for name, p in [("train", pairs_tr), ("val", pairs_va), ("test", pairs_te)]:
    pair_summary[name] = {"pairs": int(len(p)), "by_kind": p["kind"].value_counts().to_dict(),
                          "unique_jobs": int(p["job_text"].nunique()), "unique_cvs": int(p["cv_id"].nunique())}
pair_summary["test_jobs_seen_in_train"] = float(pairs_te["job_text"].isin(set(pairs_tr["job_text"])).mean())
save_json(pair_summary, "pair_summary.json")
pair_summary

# %% [markdown]
# ## 4. Sentence-BERT embeddings (mean pooling, 128 tokens)

# %%
import torch
from transformers import AutoTokenizer, AutoModel
torch.manual_seed(SEED)
tokenizer = AutoTokenizer.from_pretrained(SBERT_PATH)
encoder = AutoModel.from_pretrained(SBERT_PATH).eval()

@torch.no_grad()
def embed(texts, batch=64, max_len=128):
    out = []
    for i in range(0, len(texts), batch):
        t = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        h = encoder(**t)[0]
        m = t["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).numpy())
    return np.concatenate(out).astype(np.float32)

all_cv_text = sorted(set(pd.concat([pairs_tr, pairs_va, pairs_te])["cv_text"]) | set(cv["cv_text"]))
all_job_text = sorted(set(jobs["job_text"]))
t0 = time.time()
CACHE = f"{RESULTS}/embedding_cache.npz"
if os.path.exists(CACHE):
    z = np.load(CACHE, allow_pickle=False)
    E_cv = dict(zip(z["cv_text"], z["cv_emb"])); E_job = dict(zip(z["job_text"], z["job_emb"]))
if not os.path.exists(CACHE) or not set(all_cv_text) <= set(E_cv) or not set(all_job_text) <= set(E_job):
    E_cv = dict(zip(all_cv_text, embed(all_cv_text)))
    E_job = dict(zip(all_job_text, embed(all_job_text)))
    np.savez(CACHE, cv_text=np.array(all_cv_text), cv_emb=np.stack([E_cv[t] for t in all_cv_text]),
             job_text=np.array(all_job_text), job_emb=np.stack([E_job[t] for t in all_job_text]))
print(f"embedded {len(E_cv)} CVs + {len(E_job)} jobs in {time.time()-t0:.0f}s")

def emb_pairs(p):
    return np.stack([E_cv[t] for t in p["cv_text"]]), np.stack([E_job[t] for t in p["job_text"]])

U_tr, V_tr = emb_pairs(pairs_tr); U_va, V_va = emb_pairs(pairs_va); U_te, V_te = emb_pairs(pairs_te)
y_tr = pairs_tr["label"].values.astype(np.float32)
y_va = pairs_va["label"].values.astype(np.float32)
y_te = pairs_te["label"].values.astype(np.float32)

# %% [markdown]
# ## 5. Matcher candidates (custom layers, custom `tf.GradientTape` loop, TensorBoard, early stopping)
#
# * **SkillBridge-12**: the original design, 12 relational features (custom `InteractionLayer`) + MLP.
# * **SkillBridge-Hybrid**: the 12 features plus the element-wise vectors |u-v| and u*v.
# * **SkillBridge-EW**: element-wise interaction only, [u, v, |u-v|, u*v] (custom `ElementwiseInteraction`) + MLP.
#
# All three use the same MLP (256-128-64-32, ReLU, dropout 0.1), Adam (lr 0.001), batch 32,
# early stopping on validation loss (patience 10). The final matcher is the candidate
# with the highest **validation** ROC-AUC (Section 7).

# %%
import tensorflow as tf
import tf_keras as keras
from tf_keras import layers, Model
tf.random.set_seed(SEED)

class InteractionLayer(layers.Layer):
    """12 relational features between CV embedding u and job embedding v:
    cosine, Euclidean distance, mean(u*v), std(u-v), log norm ratio,
    share of same-sign dimensions, and 6 chunk-wise cosines (6 x 64 dims)."""
    def __init__(self, num_chunks=6, use=("global", "chunks"), **kw):
        super().__init__(**kw); self.num_chunks = num_chunks; self.use = tuple(use)
    def call(self, inputs):
        u, v = inputs
        feats = []
        if "cos" in self.use or "global" in self.use:
            feats.append(tf.reduce_sum(tf.nn.l2_normalize(u, -1) * tf.nn.l2_normalize(v, -1), -1, keepdims=True))
        if "global" in self.use:
            d = u - v
            feats += [tf.sqrt(tf.reduce_sum(tf.square(d), -1, keepdims=True) + 1e-8),
                      tf.reduce_mean(u * v, -1, keepdims=True),
                      tf.math.reduce_std(d, -1, keepdims=True),
                      tf.math.log(tf.norm(u, axis=-1, keepdims=True) / (tf.norm(v, axis=-1, keepdims=True) + 1e-8) + 1e-8),
                      tf.reduce_mean(tf.cast(u * v > 0, tf.float32), -1, keepdims=True)]
        if "chunks" in self.use:
            for cu, cv_ in zip(tf.split(u, self.num_chunks, -1), tf.split(v, self.num_chunks, -1)):
                feats.append(tf.reduce_sum(tf.nn.l2_normalize(cu, -1) * tf.nn.l2_normalize(cv_, -1), -1, keepdims=True))
        return tf.concat(feats, -1)
    def get_config(self):
        c = super().get_config(); c.update(num_chunks=self.num_chunks, use=list(self.use)); return c

def build_skillbridge(use=("global", "chunks"), elementwise=False):
    """elementwise=False: 12 relational features only (original SkillBridge).
    elementwise=True: 12 relational features + element-wise |u-v| and u*v
    (SkillBridge-Hybrid)."""
    u = layers.Input(shape=(384,), name="CV_Embedding_Input")
    v = layers.Input(shape=(384,), name="Job_Embedding_Input")
    x = InteractionLayer(use=use, name="Semantic_Features")([u, v])
    x = layers.BatchNormalization(name="Feature_Scaling")(x)   # the 12 features live on very different scales
    if elementwise:
        x = layers.Concatenate(name="Relational_plus_Elementwise")([x, tf.abs(u - v), u * v])
    for n in (256, 128, 64, 32):
        x = layers.Dense(n, activation="relu")(x); x = layers.Dropout(0.1)(x)
    out = layers.Dense(1, activation="sigmoid", name="Match_Probability")(x)
    return Model([u, v], out)

class ElementwiseInteraction(layers.Layer):
    """Custom layer: [u, v, |u-v|, u*v] (the SBERT classification interaction)."""
    def call(self, inputs):
        u, v = inputs
        return tf.concat([u, v, tf.abs(u - v), u * v], -1)

def build_concat_mlp():
    """Element-wise interaction: [u, v, |u-v|, u*v] -> MLP."""
    u = layers.Input(shape=(384,), name="CV_Embedding_Input")
    v = layers.Input(shape=(384,), name="Job_Embedding_Input")
    x = ElementwiseInteraction(name="Elementwise_Interaction")([u, v])
    for n in (256, 128, 64, 32):
        x = layers.Dense(n, activation="relu")(x); x = layers.Dropout(0.1)(x)
    return Model([u, v], layers.Dense(1, activation="sigmoid", name="Match_Probability")(x))

def train_gradient_tape(model, name, max_epochs=100, patience=10, lr=1e-3, batch=32, log=True):
    opt = keras.optimizers.Adam(lr)
    bce = keras.losses.BinaryCrossentropy()
    ds = tf.data.Dataset.from_tensor_slices(((U_tr, V_tr), y_tr)).shuffle(len(y_tr), seed=SEED).batch(batch)
    writer = tf.summary.create_file_writer(f"logs/fit/{name}") if log else None
    hist = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
    best, best_w, wait = np.inf, None, 0

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            p = model(x, training=True)
            loss = bce(tf.expand_dims(y, -1), p)
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss, p

    for ep in range(max_epochs):
        losses, correct, n = [], 0, 0
        for x, y in ds:
            l, p = step(x, y)
            losses.append(float(l)); correct += int(tf.reduce_sum(tf.cast((p[:, 0] > 0.5) == (y > 0.5), tf.int32))); n += len(y)
        pv = model.predict([U_va, V_va], verbose=0, batch_size=512)[:, 0]
        vl = float(bce(y_va[:, None], pv[:, None]))
        hist["loss"].append(float(np.mean(losses))); hist["accuracy"].append(correct / n)
        hist["val_loss"].append(vl); hist["val_accuracy"].append(float(((pv > 0.5) == (y_va > 0.5)).mean()))
        if writer:
            with writer.as_default():
                for k in hist: tf.summary.scalar(k, hist[k][-1], step=ep)
        if vl < best - 1e-4:
            best, best_w, wait = vl, model.get_weights(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.set_weights(best_w)
    hist["best_epoch"] = int(np.argmin(hist["val_loss"]) + 1); hist["epochs_run"] = ep + 1
    return hist

t0 = time.time()
sb_12 = build_skillbridge()
hist_12 = train_gradient_tape(sb_12, "skillbridge_12features")
sb_hybrid = build_skillbridge(elementwise=True)
hist_hybrid = train_gradient_tape(sb_hybrid, "skillbridge_hybrid")
train_seconds = time.time() - t0
save_json({"12_features": hist_12, "hybrid": hist_hybrid, "train_seconds_both": train_seconds}, "history_skillbridge.json")
for n, h in [("12 features", hist_12), ("hybrid", hist_hybrid)]:
    print(f"{n}: best epoch {h['best_epoch']} of {h['epochs_run']}")

# %% [markdown]
# ## 6. Baselines and ablations (same splits)

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from xgboost import XGBClassifier

def cosine_rows(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9); b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return (a * b).sum(1)

# Keyword baseline: the skill dictionary used by the API (conventional ATS-style matching)
import importlib.util, sys
SKILL_PATTERNS = None
try:
    src = open("main.py", encoding="utf-8").read()
    block = src[src.index("SKILL_GROUPS = {"):src.index("def extract_skills(")]
    ns = {}; exec(block, ns); SKILL_PATTERNS = ns["SKILL_GROUPS"]
except Exception as e:
    print("could not read SKILL_GROUPS from main.py:", e)

def skills_of(text):
    t = str(text).lower(); found = set()
    for grp in SKILL_PATTERNS.values():
        for name, pats in grp:
            if any(re.search(p, t) for p in pats): found.add(name)
    return found

def keyword_score(p):
    out = []
    for a, b in zip(p["cv_text"], p["job_text"]):
        sa, sb = skills_of(a), skills_of(b)
        out.append(len(sa & sb) / max(1, len(sb)) if sb else 0.0)
    return np.array(out)

tfidf = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True).fit(
    list(cv_tr["cv_text"]) + list(job_tr["job_text"]))
def tfidf_pairs(p):
    return tfidf.transform(p["cv_text"]), tfidf.transform(p["job_text"])
A_tr, B_tr = tfidf_pairs(pairs_tr); A_va, B_va = tfidf_pairs(pairs_va); A_te, B_te = tfidf_pairs(pairs_te)
def tfidf_cos(A, B):
    return np.asarray(A.multiply(B).sum(1)).ravel()   # rows are L2-normalised

svd = TruncatedSVD(256, random_state=SEED).fit(tfidf.transform(list(cv_tr["cv_text"]) + list(job_tr["job_text"])))
def tfidf_feats(A, B):
    a, b = svd.transform(A), svd.transform(B)
    return np.hstack([np.abs(a - b), a * b, tfidf_cos(A, B)[:, None]])
F_tr, F_va, F_te = tfidf_feats(A_tr, B_tr), tfidf_feats(A_va, B_va), tfidf_feats(A_te, B_te)

lr_model = LogisticRegression(max_iter=2000, C=1.0).fit(F_tr, y_tr)
xgb_model = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, random_state=SEED, n_jobs=2, eval_metric="logloss").fit(F_tr, y_tr)

concat = build_concat_mlp()
hist_concat = train_gradient_tape(concat, "skillbridge_ew")
save_json(hist_concat, "history_skillbridge_ew.json")

ablations = {}
for name, use in [("SkillBridge: cosine only", ("cos",)), ("SkillBridge: 6 global only", ("global",)),
                  ("SkillBridge: 6 chunks only", ("chunks",))]:
    m = build_skillbridge(use=use); train_gradient_tape(m, name, log=False); ablations[name] = m

def scores_for(split):
    U, V, A, B, F, P = {"val": (U_va, V_va, A_va, B_va, F_va, pairs_va), "test": (U_te, V_te, A_te, B_te, F_te, pairs_te)}[split]
    s = {
        "Keyword overlap (ATS-style)": keyword_score(P),
        "TF-IDF cosine": tfidf_cos(A, B),
        "TF-IDF + Logistic Regression": lr_model.predict_proba(F)[:, 1],
        "TF-IDF + XGBoost": xgb_model.predict_proba(F)[:, 1],
        "SBERT cosine (no training)": cosine_rows(U, V),
        "SkillBridge-EW (element-wise interaction + MLP)": concat.predict([U, V], verbose=0, batch_size=512)[:, 0],
        "SkillBridge-12 (12 relational features + MLP)": sb_12.predict([U, V], verbose=0, batch_size=512)[:, 0],
        "SkillBridge-Hybrid (12 features + element-wise + MLP)": sb_hybrid.predict([U, V], verbose=0, batch_size=512)[:, 0],
    }
    for n, m in ablations.items():
        s[n] = m.predict([U, V], verbose=0, batch_size=512)[:, 0]
    return s

S_va, S_te = scores_for("val"), scores_for("test")

# %% [markdown]
# ## 7. Metrics with validation-tuned thresholds (Youden's J) and
# CV-level bootstrap confidence intervals

# %%
from sklearn.metrics import (roc_curve, roc_auc_score, average_precision_score, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix)

def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])

def metrics(y, s, thr):
    yhat = (s >= thr).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "f1_macro": f1_score(y, yhat, average="macro"),
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s), "threshold": thr}

thresholds = {k: youden(y_va, S_va[k]) for k in S_va}
results = {k: metrics(y_te, S_te[k], thresholds[k]) for k in S_te}

# The final model is chosen on the VALIDATION set (ROC-AUC), never on test.
CANDIDATES = ["SkillBridge-12 (12 relational features + MLP)", "SkillBridge-Hybrid (12 features + element-wise + MLP)", "SkillBridge-EW (element-wise interaction + MLP)"]
val_auc = {k: float(roc_auc_score(y_va, S_va[k])) for k in S_va}
save_json(val_auc, "validation_auc.json")
MAIN = max(CANDIDATES, key=val_auc.get)
print("validation AUC:", {k: round(val_auc[k], 4) for k in CANDIDATES}, "-> selected:", MAIN)
skillbridge = {CANDIDATES[0]: sb_12, CANDIDATES[1]: sb_hybrid, CANDIDATES[2]: concat}[MAIN]
hist_sb = {CANDIDATES[0]: hist_12, CANDIDATES[1]: hist_hybrid, CANDIDATES[2]: hist_concat}[MAIN]
save_json({"selected_model": MAIN, "validation_auc": val_auc}, "model_selection.json")

# CV-level (cluster) bootstrap: pairs from one CV are resampled together
B = 1000
rng = np.random.default_rng(SEED)
cv_ids = pairs_te["cv_id"].values
uniq = np.unique(cv_ids)
idx_by_cv = {c: np.where(cv_ids == c)[0] for c in uniq}
boot_idx = [np.concatenate([idx_by_cv[c] for c in rng.choice(uniq, len(uniq), replace=True)]) for _ in range(B)]

def boot(metric_fn):
    return {k: np.array([metric_fn(y_te[ix], S_te[k][ix], thresholds[k]) for ix in boot_idx]) for k in S_te}

boot_f1 = boot(lambda y, s, t: f1_score(y, (s >= t).astype(int)))
boot_auc = boot(lambda y, s, t: roc_auc_score(y, s))
for k in results:
    results[k]["f1_ci95"] = [float(np.percentile(boot_f1[k], 2.5)), float(np.percentile(boot_f1[k], 97.5))]
    results[k]["auc_ci95"] = [float(np.percentile(boot_auc[k], 2.5)), float(np.percentile(boot_auc[k], 97.5))]
    if k != MAIN:
        d = boot_f1[MAIN] - boot_f1[k]
        results[k]["p_value_f1_vs_skillbridge"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        d = boot_auc[MAIN] - boot_auc[k]
        results[k]["p_value_auc_vs_skillbridge"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))

res_df = pd.DataFrame(results).T
res_df.to_csv(f"{RESULTS}/test_metrics.csv")
save_json({k: {kk: (vv if not isinstance(vv, np.generic) else float(vv)) for kk, vv in v.items()} for k, v in results.items()}, "test_metrics.json")
res_df[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold"]].round(4)

# %% [markdown]
# ### Per cluster and per pair type (SkillBridge vs. strongest baseline)

# %%
def by_group(col):
    rows = []
    for g, ix in pairs_te.groupby(col).groups.items():
        ix = np.array(list(ix))
        for k in ["SkillBridge-EW (element-wise interaction + MLP)", "SkillBridge-Hybrid (12 features + element-wise + MLP)", "SkillBridge-12 (12 relational features + MLP)", "SBERT cosine (no training)", "TF-IDF + XGBoost", "Keyword overlap (ATS-style)"]:
            yhat = (S_te[k][ix] >= thresholds[k]).astype(int)
            rows.append({col: g, "model": k, "n": len(ix), "accuracy": accuracy_score(y_te[ix], yhat),
                         "f1": f1_score(y_te[ix], yhat, zero_division=0) if y_te[ix].sum() else np.nan})
    return pd.DataFrame(rows)

per_cluster = by_group("cv_cluster"); per_cluster.to_csv(f"{RESULTS}/per_cluster.csv", index=False)
per_kind = by_group("kind"); per_kind.to_csv(f"{RESULTS}/per_pair_type.csv", index=False)
per_cluster.pivot(index="cv_cluster", columns="model", values="f1").round(3)

# %% [markdown]
# ## 8. Job-vacancy ranking (the actual use case)
#
# For each test CV, all test jobs are ranked. A job is relevant when it is in
# the same cluster and compatible (same rule as the labels).

# %%
def ndcg_at(rel, k):
    rel = np.asarray(rel[:k], float); dcg = (rel / np.log2(np.arange(2, len(rel) + 2))).sum()
    ideal = np.sort(rel)[::-1]; idcg = (ideal / np.log2(np.arange(2, len(ideal) + 2))).sum()
    return dcg / idcg if idcg > 0 else 0.0

Vjob = np.stack([E_job[t] for t in job_te["job_text"]])
Jtf = tfidf.transform(job_te["job_text"]); Fjob_svd = svd.transform(Jtf)
rank_models = ["Keyword overlap (ATS-style)", "TF-IDF cosine", "TF-IDF + XGBoost", "SBERT cosine (no training)", "SkillBridge-12 (12 relational features + MLP)", "SkillBridge-Hybrid (12 features + element-wise + MLP)", "SkillBridge-EW (element-wise interaction + MLP)"]
job_skills = [skills_of(t) for t in job_te["job_text"]]
rank_rows = {k: {"P@5": [], "MRR": [], "nDCG@10": []} for k in rank_models}
for _, r in cv_te.iterrows():
    rel = np.array([relevant(r, jr) for _, jr in job_te.iterrows()], float)
    if rel.sum() == 0:
        continue
    u = np.repeat(E_cv[r["cv_text"]][None], len(job_te), 0)
    a = tfidf.transform([r["cv_text"]]); a_rep = a[np.zeros(len(job_te), int)]
    sa = skills_of(r["cv_text"])
    sc = {
        "Keyword overlap (ATS-style)": np.array([len(sa & sb) / max(1, len(sb)) if sb else 0 for sb in job_skills]),
        "TF-IDF cosine": tfidf_cos(a_rep, Jtf),
        "TF-IDF + XGBoost": xgb_model.predict_proba(tfidf_feats(a_rep, Jtf))[:, 1],
        "SBERT cosine (no training)": cosine_rows(u, Vjob),
        "SkillBridge-EW (element-wise interaction + MLP)": concat.predict([u, Vjob], verbose=0, batch_size=1024)[:, 0],
        "SkillBridge-12 (12 relational features + MLP)": sb_12.predict([u, Vjob], verbose=0, batch_size=1024)[:, 0],
        "SkillBridge-Hybrid (12 features + element-wise + MLP)": sb_hybrid.predict([u, Vjob], verbose=0, batch_size=1024)[:, 0],
    }
    for k in rank_models:
        order = np.argsort(-sc[k], kind="stable"); rr = rel[order]
        rank_rows[k]["P@5"].append(rr[:5].mean())
        rank_rows[k]["MRR"].append(1.0 / (np.argmax(rr) + 1))
        rank_rows[k]["nDCG@10"].append(ndcg_at(rr, 10))
ranking = pd.DataFrame({k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in rank_rows.items()}).T
ranking["n_cvs"] = len(rank_rows[MAIN]["MRR"]); ranking["n_jobs_ranked"] = len(job_te)
ranking.to_csv(f"{RESULTS}/ranking_metrics.csv")
ranking.round(3)

# %% [markdown]
# ## 9. Reproduction of the original protocol (for transparency)
#
# Same model, but pairs built the old way: one shared RNG seed per CV, job
# catalogue not split, CV title included in the input.

# %%
def old_protocol_pairs(cv_df, job_df, seed=SEED):
    rows = []
    for _, r in cv_df.iterrows():
        rng = random.Random(seed)                      # the original bug
        same = job_df[job_df["cluster"] == r["cluster"]]
        comp = same[[compatible(r["Job Role"], t, r["cluster"]) for t in same["title"]]]
        incomp = same.drop(comp.index); other = job_df[job_df["cluster"] != r["cluster"]]
        text = f'{r["Job Role"]}. {r["cv_text"]}'
        if len(comp): rows.append((text, job_df.at[rng.choice(list(comp.index)), "job_text"], 1))
        for pool, s in [(incomp, seed + 1), (other, seed + 2)]:
            ids = list(pool.index); random.Random(s).shuffle(ids)
            rows += [(text, job_df.at[j, "job_text"], 0) for j in ids[:2]]
    return pd.DataFrame(rows, columns=["cv_text", "job_text", "label"])

old_tr, old_te = old_protocol_pairs(cv_tr, jobs), old_protocol_pairs(cv_te, jobs)
extra = sorted(set(old_tr.cv_text) | set(old_te.cv_text))
E_old = dict(zip(extra, embed(extra)))
Uo_tr = np.stack([E_old[t] for t in old_tr.cv_text]); Vo_tr = np.stack([E_job[t] for t in old_tr.job_text])
Uo_te = np.stack([E_old[t] for t in old_te.cv_text]); Vo_te = np.stack([E_job[t] for t in old_te.job_text])
m_old = build_skillbridge(); m_old.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy")
m_old.fit([Uo_tr, Vo_tr], old_tr.label.values, epochs=30, batch_size=32, verbose=0)
p_old = m_old.predict([Uo_te, Vo_te], verbose=0)[:, 0]
old_protocol = {"pairs_test": int(len(old_te)), "unique_jobs_train": int(old_tr.job_text.nunique()),
                "unique_jobs_test": int(old_te.job_text.nunique()),
                "test_jobs_seen_in_train": float(old_te.job_text.isin(set(old_tr.job_text)).mean()),
                "accuracy@0.5": float(accuracy_score(old_te.label, p_old >= 0.5)),
                "roc_auc": float(roc_auc_score(old_te.label, p_old))}
save_json(old_protocol, "old_protocol_reproduction.json")
old_protocol

# %% [markdown]
# ## 10. Figures for the manuscript (300 dpi, large fonts)

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17, "legend.fontsize": 15,
                     "xtick.labelsize": 15, "ytick.labelsize": 15, "font.family": "DejaVu Sans"})
BLUE, ORANGE, GREY = "#1f5aa6", "#d9822b", "#7a7a7a"

# Figure 3: (a) loss, (b) accuracy, (c) confusion matrix
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
ep = np.arange(1, len(hist_sb["loss"]) + 1)
ax[0].plot(ep, hist_sb["loss"], color=BLUE, lw=2, label="Training"); ax[0].plot(ep, hist_sb["val_loss"], color=ORANGE, lw=2, label="Validation")
ax[0].axvline(hist_sb["best_epoch"], color=GREY, ls="--", lw=1); ax[0].set(title="(a) Binary cross-entropy loss", xlabel="Epoch", ylabel="Loss"); ax[0].legend()
ax[1].plot(ep, hist_sb["accuracy"], color=BLUE, lw=2, label="Training"); ax[1].plot(ep, hist_sb["val_accuracy"], color=ORANGE, lw=2, label="Validation")
ax[1].axvline(hist_sb["best_epoch"], color=GREY, ls="--", lw=1); ax[1].set(title="(b) Accuracy (threshold 0.5)", xlabel="Epoch", ylabel="Accuracy"); ax[1].legend()
cm = confusion_matrix(y_te, (S_te[MAIN] >= thresholds[MAIN]).astype(int))
ax[2].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax[2].text(j, i, f"{v}", ha="center", va="center", fontsize=22, color="white" if v > cm.max() / 2 else "black")
ax[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No match", "Match"], yticklabels=["No match", "Match"],
          xlabel="Predicted", ylabel="Actual", title="(c) Test confusion matrix")
plt.tight_layout(); plt.savefig(f"{RESULTS}/figures/fig3_training_confusion.png", dpi=300); plt.close()

# Figure: ROC and PR curves
from sklearn.metrics import precision_recall_curve
show = ["Keyword overlap (ATS-style)", "TF-IDF + XGBoost", "SBERT cosine (no training)", "SkillBridge-12 (12 relational features + MLP)", "SkillBridge-Hybrid (12 features + element-wise + MLP)", "SkillBridge-EW (element-wise interaction + MLP)"]
cols = [GREY, "#8c6d31", "#6baed6", "#e6a141", "#9e9ac8", BLUE]
SHORT = {"Keyword overlap (ATS-style)": "Keyword overlap", "TF-IDF + XGBoost": "TF-IDF + XGBoost",
         "SBERT cosine (no training)": "SBERT cosine", "SkillBridge-12 (12 relational features + MLP)": "SkillBridge-12",
         "SkillBridge-Hybrid (12 features + element-wise + MLP)": "SkillBridge-Hybrid", "SkillBridge-EW (element-wise interaction + MLP)": "SkillBridge-EW"}
fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
for k, c in zip(show, cols):
    f, t, _ = roc_curve(y_te, S_te[k]); ax[0].plot(f, t, color=c, lw=2.6 if k == MAIN else 1.6, label=f"{SHORT[k]} ({results[k]['roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y_te, S_te[k]); ax[1].plot(rc, pr, color=c, lw=2.6 if k == MAIN else 1.6, label=f"{SHORT[k]} ({results[k]['pr_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], ":", color=GREY); ax[0].set(title="(a) ROC curve (AUC)", xlabel="False positive rate", ylabel="True positive rate")
ax[1].set(title="(b) Precision-recall curve (AP)", xlabel="Recall", ylabel="Precision")
for a in ax: a.legend(loc="lower right" if a is ax[0] else "lower left", frameon=False, fontsize=13)
plt.tight_layout(); plt.savefig(f"{RESULTS}/figures/fig_roc_pr.png", dpi=300); plt.close()

# %% [markdown]
# ## 11. Export the model for the API

# %%
skillbridge.save("skillbridge_savedmodel_v2")             # SavedModel (serving_default)
skillbridge.save("skillbridge_v2.keras")
print("saved")

# %% [markdown]
# ## 12. Real-CV study (43 anonymised CVs of informatics students)
#
# The CVs were collected with the owners' permission and anonymised before
# use (names, e-mail, phone, URLs, handles, addresses and ID numbers removed).
# They are **never used for training**. This section
# 1. measures the distribution shift between the synthetic training CVs and real CVs,
# 2. builds the annotation sheet (CV x real job posting) for two human annotators,
# 3. stores the model scores for those pairs in a separate file, so annotators
#    do not see them, and
# 4. produces SKKNI top/gap units for the qualitative case studies.

# %%
REAL = "data/real_cv"
real = pd.read_csv(f"{REAL}/realcv_43_anonymized.csv")
real_tok = [len(tokenizer(t, truncation=False)["input_ids"]) for t in real["text"]]
shift = {
    "n_real_cvs": int(len(real)),
    "real_words_mean": float(real["n_words"].mean()), "real_words_median": float(real["n_words"].median()),
    "real_words_min": int(real["n_words"].min()), "real_words_max": int(real["n_words"].max()),
    "real_tokens_mean": float(np.mean(real_tok)),
    "share_of_tokens_kept_at_128": float(np.mean([min(1.0, 128 / t) for t in real_tok])),
    "synthetic_words_mean": float(cv["cv_text"].str.split().str.len().mean()),
}
save_json(shift, "real_cv_distribution_shift.json")
shift

# %%
@torch.no_grad()
def embed_chunked(text, max_len=128, stride=96):
    """Mean of SBERT embeddings over overlapping 128-token windows (whole CV)."""
    ids = tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_len - 2:
        return embed([text])[0]
    wins = [ids[i:i + max_len - 2] for i in range(0, len(ids), stride)]
    texts = [tokenizer.decode(w) for w in wins]
    return embed(texts).mean(0)

E_real_trunc = embed(list(real["text"]))
E_real_chunk = np.stack([embed_chunked(t) for t in real["text"]])

# 12 real postings from the *test* job split, chosen by rule (no hand-picking),
# plus the only UI/UX-related posting in the raw vacancy data.
rng_sel = random.Random(SEED)
used = set()
def pick(cluster, k, need=None, min_words=10):
    pool = job_te[(job_te.cluster == cluster) & (job_te.job_text.str.split().str.len() >= min_words)
                  & ~job_te.index.isin(used) & ~job_te.title.isin([job_te.title[i] for i in used])]
    if need:
        pool = pool[[need in tech_set(t) for t in pool.title]]
    ids = sorted(pool.index); rng_sel.shuffle(ids)
    used.update(ids[:k])
    return job_te.loc[ids[:k]]
ann_jobs = pd.concat([pick("Programmer", 1, "backend"), pick("Programmer", 1, "frontend"),
                      pick("Programmer", 1, "mobile"), pick("Programmer", 1),
                      pick("Data", 3), pick("Cyber Security", 2), pick("Finance", 2)])
uiux_raw = df_jobs[df_jobs["title"].str.contains(r"\bui\b.*\bux\b", case=False, regex=True, na=False)].head(1).copy()
uiux_raw["cluster"] = "UI/UX"; uiux_raw["job_text"] = uiux_raw["title"] + ". " + uiux_raw["requirement"].fillna("")
ann_jobs = pd.concat([ann_jobs, uiux_raw[["title", "cluster", "job_text"]]]).drop_duplicates("job_text").reset_index(drop=True)
ann_jobs["job_id"] = [f"J{i + 1:02d}" for i in range(len(ann_jobs))]
ann_jobs[["job_id", "cluster", "title", "job_text"]].to_csv(f"{REAL}/annotation_jobs.csv", index=False)

pairs_real = real[["cv_id"]].merge(ann_jobs[["job_id"]], how="cross")
pairs_real = pairs_real.sample(frac=1, random_state=SEED).reset_index(drop=True)   # random order for annotators
sheet = pairs_real.copy(); sheet["label (2=match, 1=partial, 0=no match)"] = ""; sheet["note"] = ""
sheet.to_csv(f"{REAL}/annotation_sheet_TEMPLATE.csv", index=False)

# model scores, kept apart from the annotation sheet
V_ann = np.stack([E_job[t] if t in E_job else embed([t])[0] for t in ann_jobs["job_text"]])
cv_ix = {c: i for i, c in enumerate(real["cv_id"])}; jb_ix = {j: i for i, j in enumerate(ann_jobs["job_id"])}
ci = pairs_real["cv_id"].map(cv_ix).values; ji = pairs_real["job_id"].map(jb_ix).values
A_real = tfidf.transform(real["text"]); A_job = tfidf.transform(ann_jobs["job_text"])
real_scores = pairs_real.copy()
real_scores["keyword_overlap"] = [
    (lambda sa, sb: len(sa & sb) / max(1, len(sb)) if sb else 0.0)(skills_of(real.text[i]), skills_of(ann_jobs.job_text[j]))
    for i, j in zip(ci, ji)]
real_scores["tfidf_cosine"] = tfidf_cos(A_real[ci], A_job[ji])
real_scores["tfidf_xgboost"] = xgb_model.predict_proba(tfidf_feats(A_real[ci], A_job[ji]))[:, 1]
for tag, E in [("trunc128", E_real_trunc), ("chunked", E_real_chunk)]:
    real_scores[f"sbert_cosine_{tag}"] = cosine_rows(E[ci], V_ann[ji])
    real_scores[f"skillbridge12_{tag}"] = sb_12.predict([E[ci], V_ann[ji]], verbose=0)[:, 0]
    real_scores[f"skillbridge_hybrid_{tag}"] = sb_hybrid.predict([E[ci], V_ann[ji]], verbose=0)[:, 0]
    real_scores[f"skillbridge_ew_{tag}"] = concat.predict([E[ci], V_ann[ji]], verbose=0)[:, 0]
real_scores.to_csv(f"{REAL}/model_scores_HIDDEN_from_annotators.csv", index=False)

# %% [markdown]
# ### SKKNI top / gap units for the real CVs (qualitative evidence)

# %%
skkni_ref = pd.read_csv("skkni_reference_clean.csv").drop_duplicates("Kode Unit")
units = json.load(open("skkni_embeddings.json", encoding="utf-8"))
seen = {}
for u in units:
    u["kode_unit"] = u["kode_unit"].strip(); seen.setdefault(u["kode_unit"], u)
units = list(seen.values())
Umat = np.array([u["embedding"] for u in units], np.float32); Umat /= np.linalg.norm(Umat, axis=1, keepdims=True)
jab = dict(zip(skkni_ref["Kode Unit"].str.strip(), skkni_ref["Jabatan"]))

# SKKNI "Jabatan" (occupation) of each unit -> study cluster. Units outside the
# job's cluster are not used as requirements (e.g. no accounting units for a
# programmer posting). "Security Guard" units are excluded on purpose.
UNIT_CLUSTER = {
    "Programmer": "Programmer", "Web Developer": "Programmer", "Game Programmer": "Programmer",
    "Data Analyst": "Data", "Data Scientist": "Data",
    "Keuangan": "Finance", "Teknisi Akuntansi": "Finance", "Akuntansi": "Finance", "IT Support Keuangan": "Finance",
    "Cyber security": "Cyber Security", "Security Engineer": "Cyber Security", "Security Officer": "Cyber Security",
    "Security Analyst": "Cyber Security", "Security Auditor": "Cyber Security", "Security Prog.": "Cyber Security",
    "Security Eng.": "Cyber Security", "Network Security": "Cyber Security", "Cyber Security Specialist": "Cyber Security",
    "IT Security": "Cyber Security", "Cloud Security": "Cyber Security",
    "Desainer Grafis": "UI/UX", "Game Designer": "UI/UX", "Senior Desainer": "UI/UX", "UI/UX Designer": "UI/UX",
}
unit_cluster = np.array([UNIT_CLUSTER.get(jab.get(u["kode_unit"], ""), "Other") for u in units])

def skkni_profile(cv_vec, job_vec, cluster=None, n_required=10):
    cvn, jbn = cv_vec / np.linalg.norm(cv_vec), job_vec / np.linalg.norm(job_vec)
    sims = Umat @ jbn
    allowed = np.ones(len(units), bool) if cluster is None else (unit_cluster == cluster)
    req = [i for i in np.argsort(-sims) if allowed[i]][:n_required]
    return [(units[i]["kode_unit"], units[i]["judul_unit"], jab.get(units[i]["kode_unit"], ""), unit_cluster[i],
             float(sims[i]), float(Umat[i] @ cvn)) for i in req]

prof_rows = []
for i, cid in enumerate(real["cv_id"]):
    for j, jid in enumerate(ann_jobs["job_id"]):
        for mode, cl in [("unrestricted", None), ("cluster_restricted", ann_jobs["cluster"][j])]:
            for rank, (code, title, jb, ucl, sj, sc) in enumerate(skkni_profile(E_real_chunk[i], V_ann[j], cl)):
                prof_rows.append({"mode": mode, "cv_id": cid, "job_id": jid, "job_cluster": ann_jobs["cluster"][j],
                                  "rank": rank + 1, "kode_unit": code, "judul_unit": title, "unit_jabatan": jb,
                                  "unit_cluster": ucl, "sim_job_unit": sj, "sim_cv_unit": sc})
prof = pd.DataFrame(prof_rows); prof.to_csv(f"{REAL}/skkni_profiles_real_cv.csv", index=False)

# How often are "required" units outside the posting's own cluster?
off = (prof.drop_duplicates(["mode", "job_id", "kode_unit"])
           .assign(off=lambda d: d.unit_cluster != d.job_cluster)
           .groupby(["mode", "job_cluster"])["off"].mean().unstack(0).round(3))
off.to_csv(f"{RESULTS}/skkni_off_cluster_share.csv")
restricted = prof[prof["mode"] == "cluster_restricted"]
gap_threshold = float(restricted["sim_cv_unit"].median())
save_json({"gap_threshold_median_cv_unit_similarity": gap_threshold,
           "sim_cv_unit_quantiles": restricted["sim_cv_unit"].quantile([.1, .25, .5, .75, .9]).round(4).to_dict(),
           "units_per_cluster": pd.Series(unit_cluster).value_counts().to_dict()},
          "skkni_gap_threshold.json")
print("gap threshold (median cos CV-unit, cluster-restricted):", round(gap_threshold, 4))
off

# %% [markdown]
# ## 13. Human-annotation evaluation (runs once both annotators are done)
#
# Put the two filled copies of the template at
# `data/real_cv/annotations_A.csv` and `data/real_cv/annotations_B.csv`
# (and the adjudicated labels at `annotations_final.csv`).

# %%
from sklearn.metrics import cohen_kappa_score
LAB = "label (2=match, 1=partial, 0=no match)"
fa, fb, ff = (f"{REAL}/annotations_{x}.csv" for x in ("A", "B", "final"))
if os.path.exists(fa) and os.path.exists(fb):
    a = pd.read_csv(fa); b = pd.read_csv(fb)
    m = a.merge(b, on=["cv_id", "job_id"], suffixes=("_a", "_b")).dropna(subset=[LAB + "_a", LAB + "_b"])
    agree = {"n_pairs": int(len(m)),
             "kappa_3class": float(cohen_kappa_score(m[LAB + "_a"], m[LAB + "_b"])),
             "kappa_3class_weighted": float(cohen_kappa_score(m[LAB + "_a"], m[LAB + "_b"], weights="linear")),
             "kappa_binary_match": float(cohen_kappa_score(m[LAB + "_a"] == 2, m[LAB + "_b"] == 2))}
    save_json(agree, "real_cv_agreement.json"); print(agree)
    gold = pd.read_csv(ff) if os.path.exists(ff) else m.assign(**{LAB: m[[LAB + "_a", LAB + "_b"]].min(1)})
    ev = real_scores.merge(gold[["cv_id", "job_id", LAB]], on=["cv_id", "job_id"]).dropna(subset=[LAB])
    y = (ev[LAB] == 2).astype(int).values
    rows = {}
    for col in [c for c in real_scores.columns if c not in ("cv_id", "job_id")]:
        rows[col] = {"roc_auc": roc_auc_score(y, ev[col]), "pr_auc": average_precision_score(y, ev[col])}
        # ranking per CV over the 12 postings
        p5, mrr = [], []
        for _, g in ev.groupby("cv_id"):
            r = (g.sort_values(col, ascending=False)[LAB] == 2).values.astype(float)
            if r.sum(): p5.append(r[:3].mean()); mrr.append(1 / (np.argmax(r) + 1))
        rows[col].update({"P@3": np.mean(p5), "MRR": np.mean(mrr), "n_cvs_with_match": len(mrr)})
    real_eval = pd.DataFrame(rows).T; real_eval.to_csv(f"{RESULTS}/real_cv_metrics.csv"); print(real_eval.round(3))
else:
    print("Annotations not found yet: fill annotation_sheet_TEMPLATE.csv (two annotators) to run this step.")

# %% [markdown]
# ## 14. Decision thresholds for the API

# %%
save_json({"match_threshold": thresholds[MAIN], "gap_threshold": round(gap_threshold, 4),
           "sbert": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "max_tokens": 128,
           "clusters": MATCH_CLUSTERS, "trained_on": "skillbridge_v2 protocol"}, "../model_meta.json")
print(open("model_meta.json").read())

# %% [markdown]
# ## 15. Figure: real-CV distribution shift and model disagreement

# %%
syn_tok = [len(tokenizer(t)["input_ids"]) for t in cv["cv_text"]]
fig, ax = plt.subplots(2, 1, figsize=(12, 10.5), gridspec_kw={"height_ratios": [1, 1.1]})
bins = np.logspace(np.log10(10), np.log10(2500), 40)
ax[0].hist(syn_tok, bins=bins, color="#6baed6", alpha=.9, weights=np.full(len(syn_tok), 100 / len(syn_tok)), label=f"Synthetic training CVs (n = {len(syn_tok):,})")
ax[0].hist(real_tok, bins=bins, color="#d9822b", alpha=.9, weights=np.full(len(real_tok), 100 / len(real_tok)), label=f"Real student CVs (n = {len(real_tok)})")
ax[0].axvline(128, color="k", ls="--", lw=2); ax[0].text(140, ax[0].get_ylim()[1] * 0.45, "128-token limit", fontsize=15)
ax[0].set_xscale("log"); ax[0].set(xlabel="Tokens per CV (log scale)", ylabel="Share of CVs (%)", title="(a) CV length: synthetic training CVs vs. real CVs")
ax[0].legend(loc="upper right", frameon=False)
models = [("keyword_overlap", "Keyword overlap"), ("tfidf_xgboost", "TF-IDF + XGBoost"), ("sbert_cosine_chunked", "SBERT cosine"),
          ("skillbridge_ew_trunc128", "SkillBridge-EW\n(first 128 tokens)"), ("skillbridge_ew_chunked", "SkillBridge-EW\n(whole CV, chunked)")]
cl = ["Programmer", "Data", "Cyber Security", "Finance", "UI/UX"]; colors = ["#1f5aa6", "#6baed6", "#8c6d31", "#2e7d32", "#d9822b"]
jc = dict(zip(ann_jobs["job_id"], ann_jobs["cluster"])); left = np.zeros(len(models)); top_counts = {}
for c, colr in zip(cl, colors):
    vals = np.array([(real_scores.loc[real_scores.groupby("cv_id")[m].idxmax()].job_id.map(jc) == c).sum() for m, _ in models])
    top_counts[c] = dict(zip([m for m, _ in models], vals.tolist()))
    ax[1].barh(range(len(models)), vals, left=left, color=colr, label=c)
    for i, (v, l) in enumerate(zip(vals, left)):
        if v >= 3: ax[1].text(l + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=15, fontweight="bold")
    left += vals
ax[1].set_yticks(range(len(models))); ax[1].set_yticklabels([n for _, n in models]); ax[1].invert_yaxis()
ax[1].set(xlabel="Number of real CVs (n = 43)", title="(b) Cluster of the top-ranked posting for each real CV")
ax[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.42, -0.14), frameon=False, fontsize=14)
plt.tight_layout(); plt.savefig(f"{RESULTS}/figures/fig_real_cv_shift.png", dpi=300, bbox_inches="tight"); plt.close()
rho = real_scores.drop(columns=["cv_id", "job_id"]).corr(method="spearman")
save_json({"top_ranked_cluster_counts": top_counts, "spearman_vs_skillbridge_ew_chunked": rho["skillbridge_ew_chunked"].round(3).to_dict(),
           "synthetic_tokens_mean": float(np.mean(syn_tok))}, "real_cv_model_disagreement.json")
