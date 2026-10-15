import sys, os
sys.path.insert(0, os.path.abspath("."))
import httpx, io, json
from PIL import Image
import numpy as np
from catboost import CatBoostClassifier
from backend.services.catboost_service import compute_physical_features

# Fetch a real tile in agricultural zone
r = httpx.get('https://mt1.google.com/vt/lyrs=s&x=372864&y=213812&z=19', timeout=10)
img = Image.open(io.BytesIO(r.content))
arr = np.array(img).transpose(2, 0, 1)

feats = compute_physical_features(arr)
print("Extracted Real Features:")
print("  VARI Mean:", round(feats['vari_mean'], 4))
print("  Soil Color Index:", round(feats['soil_color_index'], 4))
print("  Texture Roughness:", round(feats['texture_roughness'], 4))
print("  Canopy Homogeneity:", round(feats['canopy_homogeneity'], 4))

m = CatBoostClassifier()
m.load_model('models/catboost/best_model.cbm')
with open('models/catboost/real_feature_names.json') as f:
    fnames = json.load(f)

vec = np.array([[feats[fn] for fn in fnames]], dtype=np.float32)
probs = m.predict_proba(vec)[0]
best_idx = np.argmax(probs)
print("\nReal Model Prediction:")
print("  Predicted Crop:", m.classes_[best_idx])
print("  Confidence:", round(probs[best_idx], 4))
for c, p in zip(m.classes_, probs):
    print(f"    {c}: {round(p, 4)}")
