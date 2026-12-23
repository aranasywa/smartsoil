"""Buat data simulasi + latih model ringan + catat metrik efisiensi (Green Computing)."""
import json, os, time
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

FEATURES = ["ph", "kelembapan", "suhu", "N", "P", "K"]
rng = np.random.default_rng(42)

def label(r):
    s = 0 if 6.0 <= r.ph <= 7.0 else (1 if 5.5 <= r.ph <= 7.5 else 2)
    s += 0 if 40 <= r.kelembapan <= 70 else (1 if 25 <= r.kelembapan <= 80 else 2)
    s += 0 if 20 <= r.suhu <= 30 else (1 if 15 <= r.suhu <= 35 else 2)
    s += 3 - int((r.N >= 40) + (r.P >= 25) + (r.K >= 40))
    return "Baik" if s <= 2 else ("Perlu Perhatian" if s <= 4 else "Kritis")

def make_train(n=1500):
    df = pd.DataFrame({
        "ph": rng.normal(6.4, 0.9, n).clip(4, 9),
        "kelembapan": rng.normal(50, 20, n).clip(5, 95),
        "suhu": rng.normal(27, 5, n).clip(10, 42),
        "N": rng.uniform(5, 120, n), "P": rng.uniform(3, 80, n), "K": rng.uniform(5, 120, n)})
    df["status"] = df.apply(label, axis=1)
    return df

def make_demo(days=30):
    rows = []
    for loc in ["Lahan A", "Lahan B", "Lahan C", "Lahan D"]:
        base = rng.uniform(35, 65)
        for d in pd.date_range(end=pd.Timestamp.today().normalize(), periods=days):
            rows.append({"tanggal": d.date(), "lokasi": loc,
                "ph": round(rng.normal(6.4, 0.5), 2),
                "kelembapan": round(float(np.clip(base + rng.normal(0, 12), 5, 95)), 1),
                "suhu": round(rng.normal(27, 3), 1),
                "N": round(rng.uniform(15, 100), 1), "P": round(rng.uniform(8, 60), 1),
                "K": round(rng.uniform(15, 100), 1)})
    df = pd.DataFrame(rows)
    df["status"] = df.apply(label, axis=1)
    return df

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True); os.makedirs("data", exist_ok=True)
    make_demo().to_csv("data/soil_data.csv", index=False)
    df = make_train()
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df["status"], test_size=0.2, random_state=42)
    try:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(save_to_file=False, log_level="error"); tracker.start()
    except Exception:
        tracker = None
    results, best = {}, None
    for name, m in {"DecisionTree": DecisionTreeClassifier(max_depth=8, random_state=42),
                    "RandomForest": RandomForestClassifier(n_estimators=40, max_depth=8, random_state=42)}.items():
        t = time.perf_counter(); m.fit(Xtr, ytr); train_s = time.perf_counter() - t
        t = time.perf_counter(); acc = accuracy_score(yte, m.predict(Xte)); inf_ms = (time.perf_counter() - t) / len(Xte) * 1000
        path = f"models/{name}.pkl"; joblib.dump(m, path, compress=3)
        results[name] = {"akurasi": round(acc, 4), "waktu_training_detik": round(train_s, 3),
                         "inferensi_ms_per_sampel": round(inf_ms, 4), "ukuran_model_kb": round(os.path.getsize(path) / 1024, 1)}
        if best is None or acc > results[best]["akurasi"]: best = name
    co2 = tracker.stop() if tracker else None
    results["emisi_training_kgCO2e"] = co2
    results["model_terpilih"] = best
    os.replace(f"models/{best}.pkl", "models/model.pkl")
    for n in ("DecisionTree", "RandomForest"):
        if os.path.exists(f"models/{n}.pkl"): os.remove(f"models/{n}.pkl")
    json.dump(results, open("models/metrics.json", "w"), indent=2)
    print(json.dumps(results, indent=2))
