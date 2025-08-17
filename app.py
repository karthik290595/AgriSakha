# app.py
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import tempfile
import uuid
import math
import re
from collections import Counter, defaultdict

# =============================
# Disease model load (unchanged)
# =============================
try:
    from tensorflow.keras.models import load_model
    import numpy as np
    import cv2

    MODEL = load_model("plant_disease_model.h5")
    # Keep this order exactly as your trained model expects
    CLASS_NAMES = (
        'Tomato-Bacterial_spot',
        'Potato-Barly blight',
        'Corn-Common_rust'
    )

    def predict_disease(img_path: str) -> str:
        """Read, resize, and predict using the loaded CNN model."""
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError("Invalid or unreadable image")
        image = cv2.resize(image, (256, 256))
        image = np.reshape(image, (1, 256, 256, 3))
        y_pred = MODEL.predict(image)
        idx = int(np.argmax(y_pred))
        cls = CLASS_NAMES[idx]
        return f"{cls.split('-')[0]}-{cls.split('-')[1]}"

except Exception as e:
    MODEL = None
    print("⚠️ Disease model not loaded (server will still run). Reason:", e)
import random
FALLBACK = [
    "I recommend checking your soil moisture levels.",
    "Use safe organic pesticides when possible.",
    "Ensure at least 6 hours of sunlight.",
    "Rotate crops to improve soil health.",
]


# =============================
# Knowledge base (unchanged)
# =============================
IRRIGATION = [
    {"id":"drip","title":"Drip Irrigation","summary":"Delivers water directly to the root zone via emitters; excellent water-use efficiency.","tags":["water-saving","precision","fertigation","India"],"img":"","details":"Best for orchards, vegetables, row crops. Reduces weed growth and evaporation. Can combine with fertigation.","links":[{"label":"Google Search","url":"https://www.google.com/search?q=drip+irrigation+India"},{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Drip_irrigation"}]},
    {"id":"sprinkler","title":"Sprinkler Irrigation","summary":"Sprays water into the air like rainfall; suitable for many crops and undulating fields.","tags":["uniform","portable","moderate-cost","India"],"img":"","details":"Avoid during high wind. Good for lawns, vegetables, and cereals. Can cause leaf wetting—watch foliar diseases.","links":[{"label":"Google Search","url":"https://www.google.com/search?q=sprinkler+irrigation+India"},{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Irrigation_sprinkler"}]},
    {"id":"furrow","title":"Furrow Irrigation","summary":"Water flows through small parallel channels (furrows) between crop rows.","tags":["low-cost","row-crops","traditional"],"img":"","details":"Suitable for row crops like maize, sugarcane, cotton. Requires land levelling and good infiltration control.","links":[{"label":"Google Search","url":"https://www.google.com/search?q=furrow+irrigation"}]},
    {"id":"flood","title":"Flood/Basin Irrigation","summary":"Entire field or basin is inundated. High losses due to percolation and evaporation.","tags":["traditional","low-efficiency"],"img":"","details":"Common in paddy. Low capital but poor water-use efficiency. Consider SRI or alternate wetting & drying.","links":[{"label":"SRI Method","url":"https://www.google.com/search?q=System+of+Rice+Intensification+India"}]},
    {"id":"subsurface","title":"Subsurface Irrigation","summary":"Water applied below the surface via buried laterals.","tags":["advanced","reduced-evaporation","high-cost"],"img":"","details":"High installation cost; excellent for arid zones where evaporation is critical.","links":[{"label":"Google Search","url":"https://www.google.com/search?q=subsurface+irrigation"}]},
]
SOILS = [
    {"id":"alluvial","title":"Alluvial Soil","summary":"Formed by river deposits in the Indo-Gangetic plains; generally fertile.","tags":["north+east+India","fertile","loam","neutral to alkaline"],"img":"","details":"Nutrients: rich in potash, poor in nitrogen. Best crops: rice, wheat, sugarcane, oilseeds, pulses, jute.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Alluvium"}]},
    {"id":"black","title":"Black (Regur) Soil","summary":"Clayey soil that cracks in summer; high moisture retention. Dominant in Deccan plateau.","tags":["Maharashtra","Madhya Pradesh","cotton","calcareous"],"img":"","details":"Nutrients: lime, iron, magnesium; poor in phosphorus. Best crops: cotton, soybean, sorghum, pulses.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Black_soil"}]},
    {"id":"red","title":"Red Soil","summary":"Sandy to loamy; reddish due to iron oxides; low in nitrogen and humus.","tags":["Tamil Nadu","Karnataka","Odisha","low organic matter"],"img":"","details":"Best crops: groundnut, millets, pulses, tobacco, vegetables with good manuring.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Red_soil"}]},
    {"id":"laterite","title":"Laterite Soil","summary":"Highly weathered; rich in iron/aluminium; acidic and low fertility.","tags":["Kerala","Karnataka","Assam","high rainfall"],"img":"","details":"Best crops: tea, coffee, cashew, rubber with proper management and manuring.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Laterite"}]},
    {"id":"arid","title":"Arid/Desert Soil","summary":"Sandy, low organic matter, saline; western Rajasthan & Kutch.","tags":["saline","low fertility","coarse texture"],"img":"","details":"Crops: bajra (pearl millet), pulses, guar; drip & mulching help.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Desert_soil"}]},
    {"id":"peaty","title":"Peaty/Marshy Soil","summary":"High organic matter; acidic; found in parts of Kerala, West Bengal.","tags":["organic","acidic"],"img":"","details":"Grow: paddy, jute; apply lime to reduce acidity.","links":[{"label":"Google Search","url":"https://www.google.com/search?q=peaty+soil+India"}]},
    {"id":"saline-alkaline","title":"Saline/Alkaline Soil","summary":"White salt crust; poor structure; pockets in UP, Punjab, Haryana.","tags":["salinity","sodicity","reclamation"],"img":"","details":"Reclamation: gypsum, leaching, drainage. Salt tolerant crops: barley, cotton, berseem.","links":[{"label":"Google Search","url":"https://www.google.com/search?q=saline+alkaline+soil+India+reclamation"}]},
]
PESTS = [
    {"id":"rice-bph","title":"Rice – Brown Planthopper","summary":"Sap-sucking insect causing 'hopper burn'.","tags":["rice","insect","planthopper","BPH"],"img":"","details":"Avoid excessive N; maintain field water; light traps; spray buprofezin/imidiacloprid as per label.","links":[{"label":"Search ICAR","url":"https://www.google.com/search?q=ICAR+brown+planthopper+management"}]},
    {"id":"cotton-bollworm","title":"Cotton – American Bollworm","summary":"Larvae bore into bolls and flowers.","tags":["cotton","lepidopteran","bollworm"],"img":"","details":"Pheromone traps; Trichogramma release; emamectin benzoate/spinosad as recommended.","links":[{"label":"Search TNAU","url":"https://www.google.com/search?q=TNAU+cotton+bollworm+management"}]},
    {"id":"tomato-late-blight","title":"Tomato – Late Blight","summary":"Dark lesions, fruit rot in cool humid weather.","tags":["tomato","fungal","blight","phytophthora"],"img":"","details":"Resistant varieties; avoid overhead irrigation; copper oxychloride/mancozeb as per label.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Phytophthora_infestans"}]},
    {"id":"potato-early-blight","title":"Potato – Early Blight","summary":"Concentric ring lesions on leaves; reduced yield.","tags":["potato","fungal","blight"],"img":"","details":"Rotation; remove debris; mancozeb/chlorothalonil as recommended.","links":[{"label":"Search","url":"https://www.google.com/search?q=potato+early+blight+management"}]},
    {"id":"powdery-mildew","title":"Powdery Mildew (Multiple crops)","summary":"White powdery patches on leaves/stems; dry weather favours.","tags":["fungal","mildew","vegetables","fruits"],"img":"","details":"Prune for airflow; avoid excess N; sulfur or potassium bicarbonate sprays as per label.","links":[{"label":"Wikipedia","url":"https://en.wikipedia.org/wiki/Powdery_mildew"}]},
]

def _search(items, q):
    if not q:
        return items, True
    q = q.lower().strip()
    out = []
    for it in items:
        blob = " ".join([
            it["title"], it.get("summary",""),
            " ".join(it.get("tags",[])), it.get("details",""),
        ]).lower()
        if q in blob:
            out.append(it)
    return out, (len(out) > 0)

def _fallback_links(q):
    if not q:
        q = "agriculture"
    q_enc = q.replace(" ", "+")
    return [
        {"label":"Google","url":f"https://www.google.com/search?q={q_enc}"},
        {"label":"Wikipedia","url":f"https://en.wikipedia.org/w/index.php?search={q_enc}"},
        {"label":"ICAR (India)","url":f"https://www.google.com/search?q=site%3Aicar.org.in+{q_enc}"},
        {"label":"TNAU Agritech","url":f"https://www.google.com/search?q=site%3Aagritech.tnau.ac.in+{q_enc}"},
    ]


# ==========================================================
# NEW: Offline RAG (no external API, no extra packages)
# ==========================================================
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z\-]+")

def _tokenize(text: str):
    return [w.lower() for w in _WORD_RE.findall(text or "")]

class SimpleRetrievalQA:
    """
    Tiny TF-IDF retriever + answer synthesizer.
    No external deps. Works anywhere.
    """
    def __init__(self, documents):
        """
        documents: list of dicts with keys:
          - id
          - text
          - title (optional)
          - topic (optional) -> e.g., irrigation/soil/pest
        """
        self.docs = documents
        self.N = len(documents)
        # DF
        df = Counter()
        self.doc_tf = []
        for d in documents:
            toks = _tokenize(d["text"])
            tf = Counter(toks)
            self.doc_tf.append(tf)
            for t in set(toks):
                df[t] += 1
        # IDF (smooth)
        self.idf = {t: math.log((self.N + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        # Precompute TF-IDF norms for cosine
        self.doc_tfidf = []
        self.doc_norm = []
        for tf in self.doc_tf:
            vec = {t: (tf[t] * self.idf.get(t, 0.0)) for t in tf}
            self.doc_tfidf.append(vec)
            self.doc_norm.append(math.sqrt(sum(v*v for v in vec.values())) or 1.0)

    def _tfidf_query(self, query: str):
        toks = _tokenize(query)
        tf = Counter(toks)
        vec = {t: (tf[t] * self.idf.get(t, 0.0)) for t in tf}
        norm = math.sqrt(sum(v*v for v in vec.values())) or 1.0
        return vec, norm

    def _cosine_scores(self, qvec, qnorm):
        scores = []
        for i, dvec in enumerate(self.doc_tfidf):
            # dot
            dot = 0.0
            for t, w in qvec.items():
                if t in dvec:
                    dot += w * dvec[t]
            score = dot / (qnorm * self.doc_norm[i])
            scores.append((score, i))
        scores.sort(reverse=True)  # high to low
        return scores

    def ask(self, question: str, k=3, threshold=0.05) -> str:
        qvec, qnorm = self._tfidf_query(question)
        ranked = self._cosine_scores(qvec, qnorm)

        picks = [self.docs[i] for s, i in ranked[:k] if s >= threshold]
        if not picks:
            return "Don't know."

        # Synthesize: prefer concise, authoritative snippets
        parts = []
        used = set()
        for d in picks:
            if d["id"] in used:
                continue
            used.add(d["id"])
            # take title + a compact sentence from the text
            text = d["text"].strip().replace("\n", " ")
            # aim for <= ~2 sentences worth
            snippet = text.split(". ")
            snippet = ". ".join(snippet[:2]).strip()
            if not snippet.endswith("."):
                snippet += "."
            if d.get("title"):
                parts.append(f"{d['title']}: {snippet}")
            else:
                parts.append(snippet)

        # Limit to ~100 words
        words = []
        for p in parts:
            for w in p.split():
                if len(words) >= 100:
                    break
                words.append(w)
            if len(words) >= 100:
                break
        return " ".join(words)


def build_offline_corpus():
    docs = []
    # Use your existing KB to form a decent corpus
    for x in IRRIGATION:
        docs.append({
            "id": f"irr-{x['id']}",
            "title": x["title"],
            "topic": "irrigation",
            "text": f"{x['title']}. {x.get('summary','')} {x.get('details','')} "
                     f"Tags: {' '.join(x.get('tags', []))}."
        })
    for x in SOILS:
        docs.append({
            "id": f"soil-{x['id']}",
            "title": x["title"],
            "topic": "soil",
            "text": f"{x['title']}. {x.get('summary','')} {x.get('details','')} "
                     f"Tags: {' '.join(x.get('tags', []))}."
        })
    for x in PESTS:
        docs.append({
            "id": f"pest-{x['id']}",
            "title": x["title"],
            "topic": "pest",
            "text": f"{x['title']}. {x.get('summary','')} {x.get('details','')} "
                     f"Tags: {' '.join(x.get('tags', []))}."
        })

    # A few general facts to help generic questions
    docs.extend([
        {
            "id": "gen-ipm",
            "title": "Integrated Pest Management",
            "topic": "general",
            "text": "Integrated Pest Management (IPM) combines monitoring, cultural practices "
                    "like crop rotation and sanitation, biological control, and targeted chemical "
                    "sprays at label rates after correct identification."
        },
        {
            "id": "gen-drip",
            "title": "Why drip irrigation",
            "topic": "irrigation",
            "text": "Drip irrigation saves water by delivering it directly to the root zone, "
                    "reduces evaporation and weed growth, and supports fertigation."
        },
        {
            "id": "gen-soilmatch",
            "title": "Match soil and crops",
            "topic": "soil",
            "text": "Alluvial soils support rice and wheat; black soils retain moisture for cotton and soybean; "
                    "red soils suit groundnut and millets with manuring; laterite soils need liming and organic matter."
        },
    ])
    return docs


# Build the offline retriever once
CHAT_READY = False
CHAT_ERR = None
QA = None
try:
    QA = SimpleRetrievalQA(build_offline_corpus())
    CHAT_READY = True
    CHAT_ERR = None
    print("✅ Offline chatbot ready")
except Exception as e:
    CHAT_READY = False
    CHAT_ERR = str(e)
    print("❌ Chat init failed:", e)


# =============================
# Flask app & routes
# =============================
app = Flask(__name__, static_url_path="", static_folder=".")
CORS(app)

@app.route("/health")
def health():
    return jsonify({
        "status":"ok",
        "model_loaded": MODEL is not None,
        "chat_ready": CHAT_READY,
        "chat_error": CHAT_ERR
    })

# ---- Disease detection (unchanged) ----
@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"status":"error","message":"Model not loaded on server"}), 500
    if "file" not in request.files:
        return jsonify({"status":"error","message":"No file uploaded"}), 400

    f = request.files["file"]
    suffix = os.path.splitext(f.filename)[1] or ".jpg"
    tmp_path = os.path.join(tempfile.gettempdir(), f"upl_%s%s" % (uuid.uuid4().hex, suffix))
    f.save(tmp_path)

    try:
        disease = predict_disease(tmp_path)
        return jsonify({"status":"success","predicted_disease": disease})
    except Exception as e:
        return jsonify({"status":"error","message": str(e)}), 500
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

# ---- Chat (replaces previous /chat, now offline RAG) ----
@app.route("/chat", methods=["POST"])
def chat():
    if not CHAT_READY or QA is None:
        return jsonify({"status":"error","message":"Chat not ready. " + (CHAT_ERR or "Unknown error")}), 500
    data = request.get_json(force=True) or {}
    msg = (data.get("message") or "").strip()
    if not msg:
        return jsonify({"status":"error","message":"Empty message"}), 400

    low = msg.lower()
    if low in {"who developed you?", "who created you?", "who made you?"}:
        return jsonify({"status":"success","answer":"I was developed by Jayesh Bhandarkar."})

    try:
        answer = QA.ask(msg)
        return jsonify({"status":"success","answer": answer})
    except Exception as e:
        return jsonify({"status":"error","message": str(e)}), 500

# ---- Knowledge endpoints (unchanged) ----
@app.route("/knowledge/<cat>", methods=["GET"])
def knowledge(cat):
    q = request.args.get("q","").strip()
    cat = cat.lower()
    if cat == "irrigation":
        items, matched = _search(IRRIGATION, q)
    elif cat == "soil":
        items, matched = _search(SOILS, q)
    elif cat == "pest":
        items, matched = _search(PESTS, q)
    else:
        return jsonify({"status":"error","message":"Unknown category"}), 404

    resp = {"status":"success", "matched": matched, "items": items}
    if not matched:
        resp["suggested_links"] = _fallback_links(q if q else cat)
    return jsonify(resp)

# ---- Serve your frontend if present (unchanged) ----
@app.route("/")
def root():
    filename = "webui.html"
    if os.path.exists(os.path.join(".", filename)):
        return send_from_directory(".", filename)
    return jsonify({"status":"ok","message":"Backend running. Put webui.html next to app.py to serve it from /"})

if __name__ == "__main__":
    # Run on :8000 to match your frontend config
    app.run(host="0.0.0.0", port=8000, debug=True)
