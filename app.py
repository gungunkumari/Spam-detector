from flask import Flask, request, jsonify, render_template_string
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── Train model on startup ──
df = pd.read_csv("spam.csv", encoding="latin-1",
                 usecols=[0, 1],
                 names=["label", "message"],
                 header=0)
df["label_enc"] = df["label"].map({"ham": 0, "spam": 1})

X = df["message"]
y = df["label_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

print("✅ Model trained and ready!")
print("🚀 Open http://127.0.0.1:5000 in your browser")

# ── HTML page ──
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SMS Spam Detector</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #0f1117;
    color: #e2e8f0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 2rem 1rem;
  }
  .container { width: 100%; max-width: 680px; }

  header { text-align: center; margin-bottom: 2rem; }
  header h1 {
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(135deg, #f43f5e, #fb923c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
  }
  header p { color: #64748b; font-size: 0.9rem; }

  .card {
    background: #1e2130;
    border: 1px solid #2d3348;
    border-radius: 16px;
    padding: 1.75rem;
    margin-bottom: 1.25rem;
  }

  label {
    display: block;
    font-size: 0.75rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.08em;
    color: #64748b; margin-bottom: 0.6rem;
  }

  textarea {
    width: 100%;
    background: #0f1117;
    border: 1px solid #2d3348;
    border-radius: 10px;
    color: #e2e8f0;
    font-size: 1rem;
    font-family: inherit;
    padding: 1rem;
    resize: vertical;
    min-height: 130px;
    outline: none;
    transition: border-color 0.2s;
  }
  textarea:focus { border-color: #f43f5e; }
  textarea::placeholder { color: #475569; }

  .btn-row { display: flex; gap: 0.75rem; margin-top: 1rem; }
  button {
    cursor: pointer; font-family: inherit;
    font-size: 0.9rem; font-weight: 600;
    border-radius: 10px; border: none;
    transition: all 0.15s;
  }
  .btn-primary {
    background: linear-gradient(135deg, #f43f5e, #fb923c);
    color: white; padding: 0.7rem 1.5rem; flex: 1;
  }
  .btn-primary:hover { opacity: 0.88; transform: translateY(-1px); }
  .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }
  .btn-clear {
    background: #2d3348; color: #94a3b8;
    padding: 0.7rem 1.2rem;
  }
  .btn-clear:hover { background: #374162; color: #e2e8f0; }

  /* Result */
  #result { display: none; }

  .verdict-box {
    border-radius: 14px;
    padding: 1.5rem;
    border: 1.5px solid;
    margin-bottom: 1rem;
  }
  .verdict-box.spam {
    background: rgba(244,63,94,0.08);
    border-color: #f43f5e44;
  }
  .verdict-box.ham {
    background: rgba(34,197,94,0.08);
    border-color: #22c55e44;
  }
  .verdict-top {
    display: flex; align-items: center; gap: 1rem;
    margin-bottom: 1.2rem;
  }
  .verdict-emoji { font-size: 2.5rem; }
  .verdict-text h2 { font-size: 1.6rem; font-weight: 700; }
  .verdict-box.spam .verdict-text h2 { color: #f43f5e; }
  .verdict-box.ham  .verdict-text h2 { color: #22c55e; }
  .verdict-text p { font-size: 0.85rem; color: #64748b; margin-top: 3px; }

  .bar-row {
    display: flex; align-items: center; gap: 0.75rem;
    margin-bottom: 0.5rem;
  }
  .bar-label { font-size: 0.8rem; color: #64748b; width: 85px; flex-shrink: 0; }
  .bar-bg {
    flex: 1; height: 10px;
    background: #2d3348; border-radius: 5px; overflow: hidden;
  }
  .bar-fill { height: 100%; border-radius: 5px; transition: width 0.7s cubic-bezier(.4,0,.2,1); }
  .bar-spam { background: linear-gradient(90deg, #f43f5e, #fb923c); }
  .bar-ham  { background: linear-gradient(90deg, #22c55e, #16a34a); }
  .bar-pct { font-size: 0.8rem; font-weight: 600; width: 38px; text-align: right; }

  /* History */
  .history-item {
    display: flex; align-items: center; gap: 10px;
    padding: 0.65rem 0;
    border-bottom: 1px solid #2d3348;
    font-size: 0.85rem;
  }
  .history-item:last-child { border-bottom: none; }
  .badge {
    font-size: 0.68rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.05em;
    padding: 2px 8px; border-radius: 5px; flex-shrink: 0;
  }
  .badge.spam { background: rgba(244,63,94,0.15); color: #f43f5e; }
  .badge.ham  { background: rgba(34,197,94,0.15);  color: #22c55e; }
  .history-text { color: #94a3b8; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .empty { color: #475569; font-size: 0.85rem; text-align: center; padding: 0.5rem; }

  .spinner {
    display: inline-block; width: 16px; height: 16px;
    border: 2px solid #ffffff44;
    border-top-color: white;
    border-radius: 50%;
    animation: spin 0.6s linear infinite;
    vertical-align: middle; margin-right: 6px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div class="container">

  <header>
    <h1>🛡 SMS Spam Detector</h1>
    <p>Powered by Naive Bayes · TF-IDF · trained on real SMS data</p>
  </header>

  <!-- Input card -->
  <div class="card">
    <label for="msg">Your message</label>
    <textarea id="msg" placeholder="Type or paste any SMS message here and click Analyse…"></textarea>
    <div class="btn-row">
      <button class="btn-primary" id="btn-analyse" onclick="analyse()">Analyse message</button>
      <button class="btn-clear" onclick="clearAll()">Clear</button>
    </div>
  </div>

  <!-- Result card -->
  <div class="card" id="result">
    <label>Result</label>
    <div class="verdict-box" id="verdict-box">
      <div class="verdict-top">
        <div class="verdict-emoji" id="verdict-emoji"></div>
        <div class="verdict-text">
          <h2 id="verdict-label"></h2>
          <p id="verdict-sub"></p>
        </div>
      </div>
      <div class="bar-row">
        <span class="bar-label">Spam score</span>
        <div class="bar-bg"><div class="bar-fill bar-spam" id="bar-spam" style="width:0%"></div></div>
        <span class="bar-pct" id="pct-spam">0%</span>
      </div>
      <div class="bar-row">
        <span class="bar-label">Ham score</span>
        <div class="bar-bg"><div class="bar-fill bar-ham" id="bar-ham" style="width:0%"></div></div>
        <span class="bar-pct" id="pct-ham">0%</span>
      </div>
    </div>
  </div>

  <!-- History card -->
  <div class="card">
    <label>Recent checks</label>
    <div id="history"><div class="empty">No messages checked yet.</div></div>
  </div>

</div>

<script>
let history = [];

async function analyse() {
  const msg = document.getElementById('msg').value.trim();
  if (!msg) return;

  const btn = document.getElementById('btn-analyse');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analysing…';

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg })
    });
    const data = await res.json();

    const isSpam  = data.prediction === 'spam';
    const pSpam   = Math.round(data.spam_probability * 100);
    const pHam    = Math.round(data.ham_probability  * 100);

    document.getElementById('result').style.display = 'block';

    const box = document.getElementById('verdict-box');
    box.className = 'verdict-box ' + (isSpam ? 'spam' : 'ham');

    document.getElementById('verdict-emoji').textContent = isSpam ? '⚠️' : '✅';
    document.getElementById('verdict-label').textContent  = isSpam ? 'SPAM' : 'HAM';
    document.getElementById('verdict-sub').textContent    = isSpam
      ? `This looks like spam — ${pSpam}% confidence`
      : `This looks like a normal message — ${pHam}% confidence`;

    setTimeout(() => {
      document.getElementById('bar-spam').style.width = pSpam + '%';
      document.getElementById('bar-ham').style.width  = pHam  + '%';
    }, 50);
    document.getElementById('pct-spam').textContent = pSpam + '%';
    document.getElementById('pct-ham').textContent  = pHam  + '%';

    history.unshift({ type: isSpam ? 'spam' : 'ham', text: msg });
    if (history.length > 6) history.pop();
    renderHistory();

  } catch(e) {
    alert('Error connecting to server. Make sure app.py is running.');
  }

  btn.disabled = false;
  btn.innerHTML = 'Analyse message';
}

function renderHistory() {
  const el = document.getElementById('history');
  if (!history.length) {
    el.innerHTML = '<div class="empty">No messages checked yet.</div>';
    return;
  }
  el.innerHTML = history.map(h =>
    `<div class="history-item">
      <span class="badge ${h.type}">${h.type}</span>
      <span class="history-text">${h.text.slice(0,90)}${h.text.length>90?'…':''}</span>
    </div>`
  ).join('');
}

function clearAll() {
  document.getElementById('msg').value = '';
  document.getElementById('result').style.display = 'none';
}

document.getElementById('msg').addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) analyse();
});
</script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    message = data.get("message", "")

    msg_tfidf = tfidf.transform([message])
    prediction = model.predict(msg_tfidf)[0]
    proba = model.predict_proba(msg_tfidf)[0]

    return jsonify({
        "message":          message,
        "prediction":       "spam" if prediction == 1 else "ham",
        "spam_probability": round(float(proba[1]), 4),
        "ham_probability":  round(float(proba[0]), 4),
    })

if __name__ == "__main__":
    app.run(debug=True)