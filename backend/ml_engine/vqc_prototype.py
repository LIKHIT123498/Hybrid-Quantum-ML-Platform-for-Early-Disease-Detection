import time
import numpy as np
import pennylane as qml
import shap
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# 1. Reproducibility & Setup
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_default_dtype(torch.float32)

N_QUBITS = 4
N_LAYERS = 2
EPOCHS = 25
BATCH_SIZE = 32

# 2. Load & Preprocess Biomedical Dataset (30 features -> 4 qubits)
data = load_breast_cancer()
X, y = data.data, data.target  # 0 = malignant, 1 = benign in sklearn; flip so 1 = disease
y = 1 - y

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

std_scaler = StandardScaler()
pca = PCA(n_components=N_QUBITS, random_state=SEED)
angle_scaler = MinMaxScaler(feature_range=(0, np.pi))

X_train_q = angle_scaler.fit_transform(pca.fit_transform(std_scaler.fit_transform(X_train)))
X_test_q = angle_scaler.transform(pca.transform(std_scaler.transform(X_test)))

# 3. Define Quantum Device & Circuit
dev = qml.device("lightning.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Encode classical patient features into qubit rotation angles
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    # Trainable variational layers + CNOT entanglement
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    # Measure expectation value in [-1, 1] for each qubit
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# 4. Build Hybrid Quantum-Classical PyTorch Model
weight_shapes = {"weights": (N_LAYERS, N_QUBITS, 3)}
qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

hybrid_model = nn.Sequential(
    qlayer,
    nn.Linear(N_QUBITS, 1)
)

optimizer = torch.optim.Adam(hybrid_model.parameters(), lr=0.03)
criterion = nn.BCEWithLogitsLoss()

X_train_t = torch.tensor(X_train_q, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test_q, dtype=torch.float32)

# 5. Train Hybrid VQC
print(f"Training Hybrid VQC ({N_QUBITS} qubits, {N_LAYERS} layers)...")
t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    hybrid_model.train()
    perm = torch.randperm(len(X_train_t))
    epoch_loss = 0.0
    for i in range(0, len(X_train_t), BATCH_SIZE):
        idx = perm[i : i + BATCH_SIZE]
        optimizer.zero_grad()
        logits = hybrid_model(X_train_t[idx])
        loss = criterion(logits, y_train_t[idx])
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if epoch % 5 == 0 or epoch == 1:
        print(f"  Epoch {epoch:02d}/{EPOCHS} | Loss: {epoch_loss:.4f}")
vqc_train_time = time.time() - t0

# 6. Helper to Evaluate Any Model Consistently
def evaluate(name, y_true, y_prob, train_sec):
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    print(
        f"{name:<18} | Acc: {accuracy_score(y_true, y_pred):.3f} | "
        f"Sens: {recall_score(y_true, y_pred):.3f} | Spec: {specificity:.3f} | "
        f"AUC: {roc_auc_score(y_true, y_prob):.3f} | Time: {train_sec:.2f}s"
    )

print("\n--- Benchmark Results (Same Train/Test Split) ---")
hybrid_model.eval()
with torch.no_grad():
    vqc_probs = torch.sigmoid(hybrid_model(X_test_t)).squeeze().numpy()
evaluate("Hybrid VQC (4Q)", y_test, vqc_probs, vqc_train_time)

# 7. Train & Evaluate Classical Baselines on Identical Features
baselines = {
    "RBF-SVM": SVC(kernel="rbf", probability=True, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED),
}

for name, clf in baselines.items():
    t0 = time.time()
    clf.fit(X_train_q, y_train)
    elapsed = time.time() - t0
    probs = clf.predict_proba(X_test_q)[:, 1]
    evaluate(name, y_test, probs, elapsed)

# 8. Explain Single Patient Prediction with KernelSHAP
def hybrid_predict_proba(X_np):
    with torch.no_grad():
        tensor_in = torch.tensor(X_np, dtype=torch.float32)
        return torch.sigmoid(hybrid_model(tensor_in)).squeeze(-1).numpy()

background = shap.kmeans(X_train_q, 20)
explainer = shap.KernelExplainer(hybrid_predict_proba, background)
shap_values = explainer.shap_values(X_test_q[:1], nsamples=100)

print("\n--- Single-Patient Explainability ---")
print(f"Predicted Disease Risk: {vqc_probs[0]:.1%}")
for i, val in enumerate(shap_values[0]):
    print(f"  PCA_Component_{i+1} SHAP contribution: {val:+.4f}")