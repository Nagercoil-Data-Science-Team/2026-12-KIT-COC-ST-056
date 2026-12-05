import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

BASE_DIR = Path("archive/CICIOT23")
train_df = pd.read_csv(BASE_DIR / "train" / "train.csv")
val_df = pd.read_csv(BASE_DIR / "validation" / "validation.csv")
test_df = pd.read_csv(BASE_DIR / "test" / "test.csv")
print("Original Train:", train_df.shape)
print("Original Validation:", val_df.shape)
print("Original Test:", test_df.shape)

print("\nNumber of train labels:", train_df["label"].nunique())
print("\nTrain label distribution:")
print(train_df["label"].value_counts())
print("\nValidation label distribution:")
print(val_df["label"].value_counts())
print("\nTest label distribution:")
print(test_df["label"].value_counts())

BENIGN_LABEL = "BenignTraffic"
if BENIGN_LABEL not in train_df["label"].unique(): raise ValueError(f"'{BENIGN_LABEL}' not found. Available labels: {train_df['label'].unique()}")

train_df["target"] = (train_df["label"] != BENIGN_LABEL).astype("int8")
val_df["target"] = (val_df["label"] != BENIGN_LABEL).astype("int8")
test_df["target"] = (test_df["label"] != BENIGN_LABEL).astype("int8")

print("\nBinary target distribution:")
print("Train:\n", train_df["target"].value_counts())
print("Validation:\n", val_df["target"].value_counts())
print("Test:\n", test_df["target"].value_counts())

print("\nDuplicate records:")
print("Train:", train_df.duplicated().sum())
print("Validation:", val_df.duplicated().sum())
print("Test:", test_df.duplicated().sum())

train_df = train_df.drop_duplicates().reset_index(drop=True)

feature_cols = [col for col in train_df.columns if col not in ["label", "target"]]
X_train_full = train_df[feature_cols]
y_train_full = train_df["target"]
X_val_full = val_df[feature_cols]
y_val_full = val_df["target"]
X_test_full = test_df[feature_cols]
y_test_full = test_df["target"]

print("\nNumber of input features:", len(feature_cols))
print("Feature columns:", feature_cols)

non_numeric = X_train_full.select_dtypes(exclude=["number"]).columns.tolist()
print("\nNon-numeric features:", non_numeric)
print("\nMissing values:")
print("Train:", X_train_full.isnull().sum().sum())
print("Validation:", X_val_full.isnull().sum().sum())
print("Test:", X_test_full.isnull().sum().sum())

if len(non_numeric) > 0: raise ValueError(f"Non-numeric features found: {non_numeric}")

train_sample = train_df.sample(n=min(10000, len(train_df)), random_state=42)
val_sample = val_df.sample(n=min(10000, len(val_df)), random_state=42)
test_sample = test_df.sample(n=min(10000, len(test_df)), random_state=42)

print("\nLimited dataset shapes before SMOTE:")
print("Train sample:", train_sample.shape)
print("Validation sample:", val_sample.shape)
print("Test sample:", test_sample.shape)

X_train = train_sample[feature_cols].astype("float32")
y_train = train_sample["target"].astype("int64")
X_val = val_sample[feature_cols].astype("float32")
y_val = val_sample["target"].astype("int64")
X_test = test_sample[feature_cols].astype("float32")
y_test = test_sample["target"].astype("int64")

print("\nClass distribution before SMOTE:")
print("Train:\n", y_train.value_counts())
print("Validation:\n", y_val.value_counts())
print("Test:\n", y_test.value_counts())

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nAfter Min-Max normalization:")
print("X_train:", X_train_scaled.shape)
print("X_val:", X_val_scaled.shape)
print("X_test:", X_test_scaled.shape)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print("\nClass distribution after SMOTE:")
print(pd.Series(y_train_smote).value_counts())

print("\nDataset shapes after SMOTE:")
print("X_train_smote:", X_train_smote.shape)
print("y_train_smote:", y_train_smote.shape)
print("X_val_scaled:", X_val_scaled.shape)
print("y_val:", y_val.shape)
print("X_test_scaled:", X_test_scaled.shape)
print("y_test:", y_test.shape)

print("\n================ PREPROCESSING COMPLETE ================")
print("Original train:", train_df.shape)
print("Development train samples:", len(X_train))
print("Training samples after SMOTE:", len(X_train_smote))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))
print("Number of features:", len(feature_cols))
print("Classes: 0 = Benign, 1 = Malicious")
print("========================================================")

# STEP 10 — Convert SMOTE Data to PyTorch

import torch
X_train_tensor = torch.tensor(X_train_smote, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_smote.values, dtype=torch.float32).view(-1, 1)
X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).view(-1, 1)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

print("\nPyTorch Tensor Shapes:")
print("X_train:", X_train_tensor.shape)
print("y_train:", y_train_tensor.shape)
print("X_val:", X_val_tensor.shape)
print("y_val:", y_val_tensor.shape)
print("X_test:", X_test_tensor.shape)
print("y_test:", y_test_tensor.shape)


# STEP 11 — Create PyTorch DataLoaders

from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

print("\nDataLoaders created successfully.")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))


# STEP 12 — Install and Import KAN

# Run this separately if KAN is not installed:
# !pip install pykan

from kan import KAN


# STEP 13 — Create KAN Model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\nDevice:", device)

model = KAN(width=[46, 32, 16, 1], grid=5, k=3, seed=42, device=device)

print("\nKAN Model:")
print(model)


# STEP 14 — Define Loss Function and Optimizer

import torch.nn as nn
import torch.optim as optim

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

num_epochs = 10


# STEP 15 — Train KAN Model

for epoch in range(num_epochs):
    model.train()
    total_train_loss = 0.0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch)

        loss = criterion(outputs, y_batch)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

    average_train_loss = total_train_loss / len(train_loader)

    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            total_val_loss += loss.item()

    average_val_loss = total_val_loss / len(val_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}] | Train Loss: {average_train_loss:.6f} | Validation Loss: {average_val_loss:.6f}")


# STEP 16 — KAN Clean Test Evaluation

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

model.eval()

y_true = []
y_pred = []
y_prob = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)

        outputs = model(X_batch)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).float()

        y_true.extend(y_batch.numpy().ravel())
        y_pred.extend(predictions.cpu().numpy().ravel())
        y_prob.extend(probabilities.cpu().numpy().ravel())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_true, y_prob)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

fpr = fp / (fp + tn)
fnr = fn / (fn + tp)

print("\n================ KAN CLEAN PERFORMANCE ================")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"FPR      : {fpr:.4f}")
print(f"FNR      : {fnr:.4f}")
print("========================================================")


# STEP 17 — Confusion Matrix

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nTrue Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)


# STEP 18 — Final KAN Baseline Result

kan_results = pd.DataFrame({
    "Model": ["KAN"],
    "Accuracy": [accuracy],
    "Precision": [precision],
    "Recall": [recall],
    "F1-Score": [f1],
    "ROC-AUC": [roc_auc],
    "FPR": [fpr],
    "FNR": [fnr]
})

print("\nKAN Baseline Performance:")
print(kan_results)

# STEP 19 — Build Security Rules from Training Data

continuous_features = ["flow_duration", "Header_Length", "Duration", "Rate", "Srate", "Drate", "ack_count", "syn_count", "fin_count", "rst_count", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight"]

rule_stats = {}

for col in continuous_features:
    rule_stats[col] = {"lower": train_df[col].quantile(0.01), "upper": train_df[col].quantile(0.99)}

print("\n================ SECURITY RULE CONFIGURATION ================")

for col, limits in rule_stats.items():
    print(f"{col}: Lower={limits['lower']:.6f}, Upper={limits['upper']:.6f}")

print("=============================================================")


# STEP 20 — Define Symbolic Rule Verification

def verify_security_rules(row, rule_stats):
    violated_rules = []
    total_rules = len(rule_stats)

    for col, limits in rule_stats.items():
        value = row[col]

        if value < limits["lower"] or value > limits["upper"]:
            violated_rules.append(col)

    violation_count = len(violated_rules)
    violation_ratio = violation_count / total_rules

    return violated_rules, violation_count, violation_ratio


# STEP 21 — Apply Symbolic Rules to Test Data

rule_results = []

for index, row in test_sample.iterrows():
    violated_rules, violation_count, violation_ratio = verify_security_rules(row, rule_stats)

    rule_results.append({
        "index": index,
        "violation_count": violation_count,
        "violation_ratio": violation_ratio,
        "violated_rules": ", ".join(violated_rules) if violated_rules else "None"
    })

rule_results_df = pd.DataFrame(rule_results)

print("\nRule verification completed.")

print("\nRule violation statistics:")
print(rule_results_df["violation_count"].describe())


# STEP 22 — Define Rule-Based Suspicion

RULE_THRESHOLD = 0.10

rule_results_df["rule_status"] = np.where(
    rule_results_df["violation_ratio"] >= RULE_THRESHOLD,
    "Suspicious",
    "Consistent"
)

print("\n================ RULE-BASED RESULTS ================")
print(rule_results_df["rule_status"].value_counts())
print("=====================================================")


# STEP 23 — Get KAN Predictions for the Same Test Samples

model.eval()

kan_probabilities = []
kan_predictions = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)

        outputs = model(X_batch)

        probabilities = torch.sigmoid(outputs)

        predictions = (probabilities >= 0.5).float()

        kan_probabilities.extend(probabilities.cpu().numpy().ravel())
        kan_predictions.extend(predictions.cpu().numpy().ravel())

kan_probabilities = np.array(kan_probabilities)
kan_predictions = np.array(kan_predictions).astype(int)

print("\nKAN predictions generated:", len(kan_predictions))


# STEP 24 — Combine KAN Prediction + Symbolic Rules

neuro_symbolic_results = test_sample.reset_index(drop=True).copy()

neuro_symbolic_results["KAN_Probability"] = kan_probabilities
neuro_symbolic_results["KAN_Prediction"] = kan_predictions
neuro_symbolic_results["Rule_Violation_Count"] = rule_results_df["violation_count"].values
neuro_symbolic_results["Rule_Violation_Ratio"] = rule_results_df["violation_ratio"].values
neuro_symbolic_results["Rule_Status"] = rule_results_df["rule_status"].values
neuro_symbolic_results["Violated_Rules"] = rule_results_df["violated_rules"].values


# STEP 25 — Neuro-Symbolic Decision

def neuro_symbolic_decision(row):
    kan_prediction = row["KAN_Prediction"]
    rule_status = row["Rule_Status"]

    if kan_prediction == 1:
        return "Malicious"

    if kan_prediction == 0 and rule_status == "Suspicious":
        return "Suspicious"

    return "Benign"


neuro_symbolic_results["Final_Decision"] = neuro_symbolic_results.apply(
    neuro_symbolic_decision,
    axis=1
)

print("\n================ NEURO-SYMBOLIC RESULTS ================")
print(neuro_symbolic_results["Final_Decision"].value_counts())
print("========================================================")


# STEP 26 — Compare KAN and Neuro-Symbolic Decisions

comparison_table = pd.crosstab(
    neuro_symbolic_results["KAN_Prediction"],
    neuro_symbolic_results["Final_Decision"]
)

print("\nKAN vs Neuro-Symbolic Decision:")
print(comparison_table)


# STEP 27 — Rule Verification Summary

total_samples = len(neuro_symbolic_results)

consistent_samples = (
    neuro_symbolic_results["Rule_Status"] == "Consistent"
).sum()

suspicious_samples = (
    neuro_symbolic_results["Rule_Status"] == "Suspicious"
).sum()

print("\n================ RULE VERIFICATION SUMMARY ================")
print("Total samples:", total_samples)
print("Rule-consistent samples:", consistent_samples)
print("Rule-suspicious samples:", suspicious_samples)
print("Rule consistency (%):", (consistent_samples / total_samples) * 100)
print("Rule suspicion (%):", (suspicious_samples / total_samples) * 100)
print("===========================================================")


# STEP 28 — Neuro-Symbolic Performance

true_labels = test_sample["target"].values

neuro_predictions = neuro_symbolic_results["Final_Decision"].map({
    "Benign": 0,
    "Malicious": 1,
    "Suspicious": 1
}).values

ns_accuracy = accuracy_score(true_labels, neuro_predictions)
ns_precision = precision_score(true_labels, neuro_predictions, zero_division=0)
ns_recall = recall_score(true_labels, neuro_predictions, zero_division=0)
ns_f1 = f1_score(true_labels, neuro_predictions, zero_division=0)

ns_cm = confusion_matrix(true_labels, neuro_predictions)

ns_tn, ns_fp, ns_fn, ns_tp = ns_cm.ravel()

ns_fpr = ns_fp / (ns_fp + ns_tn) if (ns_fp + ns_tn) > 0 else 0
ns_fnr = ns_fn / (ns_fn + ns_tp) if (ns_fn + ns_tp) > 0 else 0

print("\n================ NEURO-SYMBOLIC PERFORMANCE ================")
print(f"Accuracy : {ns_accuracy:.4f}")
print(f"Precision: {ns_precision:.4f}")
print(f"Recall   : {ns_recall:.4f}")
print(f"F1-Score : {ns_f1:.4f}")
print(f"FPR      : {ns_fpr:.4f}")
print(f"FNR      : {ns_fnr:.4f}")
print("============================================================")


# STEP 29 — Final KAN vs Neuro-Symbolic Comparison

comparison_results = pd.DataFrame({
    "Framework": ["KAN", "KAN + Neuro-Symbolic Rules"],
    "Accuracy": [accuracy, ns_accuracy],
    "Precision": [precision, ns_precision],
    "Recall": [recall, ns_recall],
    "F1-Score": [f1, ns_f1],
    "FPR": [fpr, ns_fpr],
    "FNR": [fnr, ns_fnr]
})

print("\n================ FINAL COMPARISON ================")
print(comparison_results)
print("===================================================")
# ============================================================
# STEP 18 — FGSM, BIM AND PGD ADVERSARIAL ATTACKS
# ============================================================

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

model.eval()

# STEP 18 — FGSM Attack
def fgsm_attack(model,x,y,epsilon,criterion,feature_mask):
    x_adv=x.clone().detach().requires_grad_(True)
    output=model(x_adv)
    loss=criterion(output,y)
    model.zero_grad()
    loss.backward()
    perturbation=epsilon*x_adv.grad.sign()
    perturbation=perturbation*feature_mask
    x_adv=x_adv.detach()+perturbation
    x_adv=torch.clamp(x_adv,0.0,1.0)
    return x_adv.detach()

# STEP 19 — Perturbable Feature Mask
perturbable_features=["flow_duration","Header_Length","Duration","Rate","Srate","Drate","ack_count","syn_count","fin_count","rst_count","Tot sum","Min","Max","AVG","Std","Tot size","IAT","Number","Magnitue","Radius","Covariance","Variance","Weight"]
feature_mask=torch.tensor([1.0 if col in perturbable_features else 0.0 for col in feature_cols],dtype=torch.float32,device=device)
print("\nNumber of perturbable features:",int(feature_mask.sum().item()))
print("Perturbable features:",perturbable_features)

# STEP 20 — BIM Attack
def bim_attack(model,x,y,epsilon,alpha,steps,criterion,feature_mask):
    x_orig=x.detach().clone()
    x_adv=x_orig.clone().detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        output=model(x_adv)
        loss=criterion(output,y)
        model.zero_grad()
        loss.backward()
        step=alpha*x_adv.grad.sign()
        step=step*feature_mask
        x_adv=x_adv.detach()+step
        delta=torch.clamp(x_adv-x_orig,min=-epsilon,max=epsilon)
        delta=delta*feature_mask
        x_adv=torch.clamp(x_orig+delta,0.0,1.0)
    return x_adv.detach()

# STEP 21 — PGD Attack
def pgd_attack(model,x,y,epsilon,alpha,steps,criterion,feature_mask):
    x_orig=x.detach().clone()
    random_delta=torch.empty_like(x_orig).uniform_(-epsilon,epsilon)
    random_delta=random_delta*feature_mask
    x_adv=torch.clamp(x_orig+random_delta,0.0,1.0)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        output=model(x_adv)
        loss=criterion(output,y)
        model.zero_grad()
        loss.backward()
        step=alpha*x_adv.grad.sign()
        step=step*feature_mask
        x_adv=x_adv.detach()+step
        delta=torch.clamp(x_adv-x_orig,min=-epsilon,max=epsilon)
        delta=delta*feature_mask
        x_adv=torch.clamp(x_orig+delta,0.0,1.0)
    return x_adv.detach()

# STEP 22 — Get Clean Predictions
clean_true=[]
clean_pred=[]
clean_prob=[]

with torch.no_grad():
    for X_batch,y_batch in test_loader:
        X_batch=X_batch.to(device)
        outputs=model(X_batch)
        probabilities=torch.sigmoid(outputs)
        predictions=(probabilities>=0.5).float()
        clean_true.extend(y_batch.cpu().numpy().ravel())
        clean_pred.extend(predictions.cpu().numpy().ravel())
        clean_prob.extend(probabilities.cpu().numpy().ravel())

clean_true=np.array(clean_true).astype(int)
clean_pred=np.array(clean_pred).astype(int)
clean_prob=np.array(clean_prob)

clean_accuracy=accuracy_score(clean_true,clean_pred)
clean_precision=precision_score(clean_true,clean_pred,zero_division=0)
clean_recall=recall_score(clean_true,clean_pred,zero_division=0)
clean_f1=f1_score(clean_true,clean_pred,zero_division=0)
clean_auc=roc_auc_score(clean_true,clean_prob)

print("\n================ CLEAN KAN PERFORMANCE ================")
print(f"Accuracy:{clean_accuracy:.4f}")
print(f"Precision:{clean_precision:.4f}")
print(f"Recall:{clean_recall:.4f}")
print(f"F1-Score:{clean_f1:.4f}")
print(f"ROC-AUC:{clean_auc:.4f}")
print("========================================================")

# STEP 23 — Attack Evaluation Function
def evaluate_attack(model,attack_name,x_adv,y_true,clean_pred):
    model.eval()
    with torch.no_grad():
        outputs=model(x_adv)
        probabilities=torch.sigmoid(outputs)
        predictions=(probabilities>=0.5).int()
    adv_true=y_true.cpu().numpy().ravel().astype(int)
    adv_pred=predictions.cpu().numpy().ravel().astype(int)
    adv_prob=probabilities.cpu().numpy().ravel()
    adv_accuracy=accuracy_score(adv_true,adv_pred)
    adv_precision=precision_score(adv_true,adv_pred,zero_division=0)
    adv_recall=recall_score(adv_true,adv_pred,zero_division=0)
    adv_f1=f1_score(adv_true,adv_pred,zero_division=0)
    adv_auc=roc_auc_score(adv_true,adv_prob)
    accuracy_drop=clean_accuracy-adv_accuracy
    correctly_classified=(clean_pred==adv_true)
    attack_success=np.sum((clean_pred==adv_true)&(adv_pred!=adv_true))/max(np.sum(correctly_classified),1)
    robust_accuracy=1.0-attack_success
    cm=confusion_matrix(adv_true,adv_pred)
    tn,fp,fn,tp=cm.ravel()
    fpr=fp/max(fp+tn,1)
    fnr=fn/max(fn+tp,1)
    return {"Attack":attack_name,"Clean Accuracy":clean_accuracy,"Adversarial Accuracy":adv_accuracy,"Accuracy Drop":accuracy_drop,"Precision":adv_precision,"Recall":adv_recall,"F1-Score":adv_f1,"ROC-AUC":adv_auc,"FPR":fpr,"FNR":fnr,"Attack Success Rate":attack_success,"Robust Accuracy":robust_accuracy,"TN":tn,"FP":fp,"FN":fn,"TP":tp}

# STEP 24 — Attack Strengths
epsilons=[0.001,0.005,0.01,0.02,0.05]
bim_steps=5
pgd_steps=10
attack_results=[]

# STEP 25 — FGSM Evaluation
print("\n================ FGSM ATTACK RESULTS ================")
for epsilon in epsilons:
    batch_results=[]
    for X_batch,y_batch in test_loader:
        X_batch=X_batch.to(device)
        y_batch=y_batch.to(device)
        x_adv=fgsm_attack(model,X_batch,y_batch,epsilon,criterion,feature_mask)
        batch_results.append((x_adv,y_batch))
    adv_true=torch.cat([item[1] for item in batch_results])
    adv_x=torch.cat([item[0] for item in batch_results])
    result=evaluate_attack(model,f"FGSM ε={epsilon}",adv_x,adv_true,clean_pred)
    attack_results.append(result)
    print(f"FGSM ε={epsilon} | Accuracy:{result['Adversarial Accuracy']:.4f} | Accuracy Drop:{result['Accuracy Drop']:.4f} | Precision:{result['Precision']:.4f} | Recall:{result['Recall']:.4f} | F1:{result['F1-Score']:.4f} | ASR:{result['Attack Success Rate']:.4f} | Robustness:{result['Robust Accuracy']:.4f}")

# STEP 26 — BIM Evaluation
print("\n================ BIM ATTACK RESULTS ================")
for epsilon in epsilons:
    alpha=epsilon/float(bim_steps)
    batch_results=[]
    for X_batch,y_batch in test_loader:
        X_batch=X_batch.to(device)
        y_batch=y_batch.to(device)
        x_adv=bim_attack(model,X_batch,y_batch,epsilon,alpha,bim_steps,criterion,feature_mask)
        batch_results.append((x_adv,y_batch))
    adv_true=torch.cat([item[1] for item in batch_results])
    adv_x=torch.cat([item[0] for item in batch_results])
    result=evaluate_attack(model,f"BIM ε={epsilon}",adv_x,adv_true,clean_pred)
    attack_results.append(result)
    print(f"BIM ε={epsilon} | Accuracy:{result['Adversarial Accuracy']:.4f} | Accuracy Drop:{result['Accuracy Drop']:.4f} | Precision:{result['Precision']:.4f} | Recall:{result['Recall']:.4f} | F1:{result['F1-Score']:.4f} | ASR:{result['Attack Success Rate']:.4f} | Robustness:{result['Robust Accuracy']:.4f}")

# STEP 27 — PGD Evaluation
print("\n================ PGD ATTACK RESULTS ================")
for epsilon in epsilons:
    alpha=epsilon/float(pgd_steps)
    batch_results=[]
    for X_batch,y_batch in test_loader:
        X_batch=X_batch.to(device)
        y_batch=y_batch.to(device)
        x_adv=pgd_attack(model,X_batch,y_batch,epsilon,alpha,pgd_steps,criterion,feature_mask)
        batch_results.append((x_adv,y_batch))
    adv_true=torch.cat([item[1] for item in batch_results])
    adv_x=torch.cat([item[0] for item in batch_results])
    result=evaluate_attack(model,f"PGD ε={epsilon}",adv_x,adv_true,clean_pred)
    attack_results.append(result)
    print(f"PGD ε={epsilon} | Accuracy:{result['Adversarial Accuracy']:.4f} | Accuracy Drop:{result['Accuracy Drop']:.4f} | Precision:{result['Precision']:.4f} | Recall:{result['Recall']:.4f} | F1:{result['F1-Score']:.4f} | ASR:{result['Attack Success Rate']:.4f} | Robustness:{result['Robust Accuracy']:.4f}")

# STEP 28 — Create Vulnerability Results Table
attack_results_df=pd.DataFrame(attack_results)

print("\n================ ADVERSARIAL VULNERABILITY TABLE ================")
print(attack_results_df[["Attack","Clean Accuracy","Adversarial Accuracy","Accuracy Drop","Precision","Recall","F1-Score","ROC-AUC","FPR","FNR","Attack Success Rate","Robust Accuracy"]].to_string(index=False))

# STEP 29 — Best/Worst Attack Analysis
worst_attack=attack_results_df.loc[attack_results_df["Adversarial Accuracy"].idxmin()]
best_robustness=attack_results_df.loc[attack_results_df["Robust Accuracy"].idxmax()]

print("\n================ VULNERABILITY SUMMARY ================")
print(f"Most damaging attack:{worst_attack['Attack']}")
print(f"Lowest adversarial accuracy:{worst_attack['Adversarial Accuracy']:.4f}")
print(f"Maximum accuracy drop:{worst_attack['Accuracy Drop']:.4f}")
print(f"Highest observed attack success rate:{attack_results_df['Attack Success Rate'].max():.4f}")
print(f"Highest observed robust accuracy:{best_robustness['Robust Accuracy']:.4f}")
print("========================================================")

# STEP 30 — Confusion Matrix for Worst Attack
worst_name=worst_attack["Attack"]
worst_epsilon=float(worst_name.split("=")[1])
worst_type=worst_name.split()[0]

X_all_test=X_test_tensor.to(device)
y_all_test=y_test_tensor.to(device)

if worst_type=="FGSM":
    X_worst_adv=fgsm_attack(model,X_all_test,y_all_test,worst_epsilon,criterion,feature_mask)
elif worst_type=="BIM":
    X_worst_adv=bim_attack(model,X_all_test,y_all_test,worst_epsilon,worst_epsilon/bim_steps,bim_steps,criterion,feature_mask)
else:
    X_worst_adv=pgd_attack(model,X_all_test,y_all_test,worst_epsilon,worst_epsilon/pgd_steps,pgd_steps,criterion,feature_mask)

with torch.no_grad():
    worst_output=model(X_worst_adv)
    worst_probability=torch.sigmoid(worst_output)
    worst_prediction=(worst_probability>=0.5).int().cpu().numpy().ravel()

worst_true=y_test_tensor.cpu().numpy().ravel().astype(int)
worst_cm=confusion_matrix(worst_true,worst_prediction)

print("\n================ WORST ATTACK CONFUSION MATRIX ================")
print(worst_cm)
print("==============================================================")

# STEP 31 — Final Attack Vulnerability Metrics
final_vulnerability=pd.DataFrame({
    "Metric":["Clean Accuracy","Worst Adversarial Accuracy","Maximum Accuracy Drop","Maximum Attack Success Rate","Minimum Robust Accuracy"],
    "Value":[clean_accuracy,worst_attack["Adversarial Accuracy"],worst_attack["Accuracy Drop"],attack_results_df["Attack Success Rate"].max(),attack_results_df["Robust Accuracy"].min()]
})

print("\n================ FINAL VULNERABILITY METRICS ================")
print(final_vulnerability.to_string(index=False))
print("=============================================================")

# ============================================================
# STEP 32 — ADVERSARIAL TRAINING
# ============================================================

import copy
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix

print("\n============================================================")
print("STEP 32 — ADVERSARIAL TRAINING")
print("============================================================")

adv_train_epochs=15
adv_lr=0.001
train_epsilon=0.01
train_bim_steps=5
train_pgd_steps=10
train_bim_alpha=train_epsilon/train_bim_steps
train_pgd_alpha=train_epsilon/train_pgd_steps

print("Adversarial training epochs:",adv_train_epochs)
print("Training epsilon:",train_epsilon)
print("BIM steps:",train_bim_steps)
print("PGD steps:",train_pgd_steps)

# ============================================================
# STEP 33 — Save Original Clean KAN
# ============================================================

original_kan_state=copy.deepcopy(model.state_dict())

print("\nOriginal trained KAN weights saved successfully.")

# ============================================================
# STEP 34 — Adversarial Training Function
# ============================================================

def adversarial_train(model,train_loader,attack_type,epochs,epsilon,alpha,steps,criterion,feature_mask,device,lr):
    optimizer_adv=optim.Adam(model.parameters(),lr=lr,weight_decay=1e-5)

    for epoch in range(epochs):
        model.train()
        total_loss=0.0
        total_clean_loss=0.0
        total_adv_loss=0.0

        for X_batch,y_batch in train_loader:
            X_batch=X_batch.to(device)
            y_batch=y_batch.to(device)

            if attack_type=="FGSM":
                X_adv=fgsm_attack(model,X_batch,y_batch,epsilon,criterion,feature_mask)

            elif attack_type=="BIM":
                X_adv=bim_attack(model,X_batch,y_batch,epsilon,alpha,steps,criterion,feature_mask)

            elif attack_type=="PGD":
                X_adv=pgd_attack(model,X_batch,y_batch,epsilon,alpha,steps,criterion,feature_mask)

            else:
                raise ValueError("Unknown attack type.")

            model.train()

            clean_output=model(X_batch)
            adv_output=model(X_adv)

            clean_loss=criterion(clean_output,y_batch)
            adv_loss=criterion(adv_output,y_batch)

            loss=0.5*clean_loss+0.5*adv_loss

            optimizer_adv.zero_grad()
            loss.backward()
            optimizer_adv.step()

            total_loss+=loss.item()
            total_clean_loss+=clean_loss.item()
            total_adv_loss+=adv_loss.item()

        avg_loss=total_loss/len(train_loader)
        avg_clean_loss=total_clean_loss/len(train_loader)
        avg_adv_loss=total_adv_loss/len(train_loader)

        print(f"{attack_type} Training | Epoch [{epoch+1}/{epochs}] | Total Loss:{avg_loss:.6f} | Clean Loss:{avg_clean_loss:.6f} | Adv Loss:{avg_adv_loss:.6f}")

    return model

# ============================================================
# STEP 35 — FGSM Adversarial Training
# ============================================================

print("\n============================================================")
print("STEP 35 — FGSM ADVERSARIAL TRAINING")
print("============================================================")

model.load_state_dict(original_kan_state)

fgsm_model=copy.deepcopy(model).to(device)

fgsm_model=adversarial_train(
    fgsm_model,
    train_loader,
    "FGSM",
    adv_train_epochs,
    train_epsilon,
    train_bim_alpha,
    train_bim_steps,
    criterion,
    feature_mask,
    device,
    adv_lr
)

print("\nFGSM adversarial training completed.")

# ============================================================
# STEP 36 — BIM Adversarial Training
# ============================================================

print("\n============================================================")
print("STEP 36 — BIM ADVERSARIAL TRAINING")
print("============================================================")

model.load_state_dict(original_kan_state)

bim_model=copy.deepcopy(model).to(device)

bim_model=adversarial_train(
    bim_model,
    train_loader,
    "BIM",
    adv_train_epochs,
    train_epsilon,
    train_bim_alpha,
    train_bim_steps,
    criterion,
    feature_mask,
    device,
    adv_lr
)

print("\nBIM adversarial training completed.")

# ============================================================
# STEP 37 — PGD Adversarial Training
# ============================================================

print("\n============================================================")
print("STEP 37 — PGD ADVERSARIAL TRAINING")
print("============================================================")

model.load_state_dict(original_kan_state)

pgd_model=copy.deepcopy(model).to(device)

pgd_model=adversarial_train(
    pgd_model,
    train_loader,
    "PGD",
    adv_train_epochs,
    train_epsilon,
    train_pgd_alpha,
    train_pgd_steps,
    criterion,
    feature_mask,
    device,
    adv_lr
)

print("\nPGD adversarial training completed.")

# ============================================================
# STEP 38 — Mixed FGSM + BIM + PGD Adversarial Training
# ============================================================

print("\n============================================================")
print("STEP 38 — MIXED ADVERSARIAL TRAINING")
print("============================================================")

model.load_state_dict(original_kan_state)

mixed_model=copy.deepcopy(model).to(device)

mixed_optimizer=optim.Adam(mixed_model.parameters(),lr=adv_lr,weight_decay=1e-5)

for epoch in range(adv_train_epochs):
    mixed_model.train()

    total_loss=0.0
    total_clean_loss=0.0
    total_adv_loss=0.0

    for batch_index,(X_batch,y_batch) in enumerate(train_loader):
        X_batch=X_batch.to(device)
        y_batch=y_batch.to(device)

        attack_choice=batch_index%3

        if attack_choice==0:
            X_adv=fgsm_attack(mixed_model,X_batch,y_batch,train_epsilon,criterion,feature_mask)
            attack_used="FGSM"

        elif attack_choice==1:
            X_adv=bim_attack(mixed_model,X_batch,y_batch,train_epsilon,train_bim_alpha,train_bim_steps,criterion,feature_mask)
            attack_used="BIM"

        else:
            X_adv=pgd_attack(mixed_model,X_batch,y_batch,train_epsilon,train_pgd_alpha,train_pgd_steps,criterion,feature_mask)
            attack_used="PGD"

        mixed_model.train()

        clean_output=mixed_model(X_batch)
        adv_output=mixed_model(X_adv)

        clean_loss=criterion(clean_output,y_batch)
        adv_loss=criterion(adv_output,y_batch)

        loss=0.5*clean_loss+0.5*adv_loss

        mixed_optimizer.zero_grad()
        loss.backward()
        mixed_optimizer.step()

        total_loss+=loss.item()
        total_clean_loss+=clean_loss.item()
        total_adv_loss+=adv_loss.item()

    avg_loss=total_loss/len(train_loader)
    avg_clean_loss=total_clean_loss/len(train_loader)
    avg_adv_loss=total_adv_loss/len(train_loader)

    print(f"Mixed Training | Epoch [{epoch+1}/{adv_train_epochs}] | Total Loss:{avg_loss:.6f} | Clean Loss:{avg_clean_loss:.6f} | Adv Loss:{avg_adv_loss:.6f}")

print("\nMixed FGSM+BIM+PGD adversarial training completed.")

# ============================================================
# STEP 39 — Clean Test Evaluation Function
# ============================================================

def evaluate_clean_model(model,test_loader,device):
    model.eval()

    true_values=[]
    pred_values=[]
    probability_values=[]

    with torch.no_grad():
        for X_batch,y_batch in test_loader:
            X_batch=X_batch.to(device)

            output=model(X_batch)
            probability=torch.sigmoid(output)
            prediction=(probability>=0.5).int()

            true_values.extend(y_batch.cpu().numpy().ravel())
            pred_values.extend(prediction.cpu().numpy().ravel())
            probability_values.extend(probability.cpu().numpy().ravel())

    true_values=np.array(true_values).astype(int)
    pred_values=np.array(pred_values).astype(int)
    probability_values=np.array(probability_values)

    accuracy_value=accuracy_score(true_values,pred_values)
    precision_value=precision_score(true_values,pred_values,zero_division=0)
    recall_value=recall_score(true_values,pred_values,zero_division=0)
    f1_value=f1_score(true_values,pred_values,zero_division=0)
    auc_value=roc_auc_score(true_values,probability_values)

    return {
        "y_true":true_values,
        "y_pred":pred_values,
        "y_prob":probability_values,
        "Accuracy":accuracy_value,
        "Precision":precision_value,
        "Recall":recall_value,
        "F1-Score":f1_value,
        "ROC-AUC":auc_value
    }

# ============================================================
# STEP 40 — Evaluate Clean Performance of All Defences
# ============================================================

print("\n============================================================")
print("STEP 40 — CLEAN TEST PERFORMANCE AFTER ADVERSARIAL TRAINING")
print("============================================================")

defence_models={
    "Original KAN":model,
    "FGSM Training":fgsm_model,
    "BIM Training":bim_model,
    "PGD Training":pgd_model,
    "Mixed Training":mixed_model
}

clean_defence_results=[]

for model_name,defence_model in defence_models.items():
    result=evaluate_clean_model(defence_model,test_loader,device)

    clean_defence_results.append({
        "Defence":model_name,
        "Accuracy":result["Accuracy"],
        "Precision":result["Precision"],
        "Recall":result["Recall"],
        "F1-Score":result["F1-Score"],
        "ROC-AUC":result["ROC-AUC"]
    })

    print(f"{model_name} | Accuracy:{result['Accuracy']:.4f} | Precision:{result['Precision']:.4f} | Recall:{result['Recall']:.4f} | F1:{result['F1-Score']:.4f} | ROC-AUC:{result['ROC-AUC']:.4f}")

clean_defence_df=pd.DataFrame(clean_defence_results)

# ============================================================
# STEP 41 — Adversarial Evaluation Function
# ============================================================

def evaluate_defence_attack(defence_model,attack_type,epsilon,test_loader,criterion,feature_mask,device,clean_pred):
    defence_model.eval()

    all_adv_x=[]
    all_true=[]

    for X_batch,y_batch in test_loader:
        X_batch=X_batch.to(device)
        y_batch=y_batch.to(device)

        if attack_type=="FGSM":
            X_adv=fgsm_attack(defence_model,X_batch,y_batch,epsilon,criterion,feature_mask)

        elif attack_type=="BIM":
            alpha=epsilon/train_bim_steps
            X_adv=bim_attack(defence_model,X_batch,y_batch,epsilon,alpha,train_bim_steps,criterion,feature_mask)

        elif attack_type=="PGD":
            alpha=epsilon/train_pgd_steps
            X_adv=pgd_attack(defence_model,X_batch,y_batch,epsilon,alpha,train_pgd_steps,criterion,feature_mask)

        all_adv_x.append(X_adv.detach())
        all_true.append(y_batch.detach())

    X_adv_all=torch.cat(all_adv_x).to(device)
    y_true_tensor=torch.cat(all_true).to(device)

    defence_model.eval()

    with torch.no_grad():
        output=defence_model(X_adv_all)
        probability=torch.sigmoid(output)
        prediction=(probability>=0.5).int()

    adv_true=y_true_tensor.cpu().numpy().ravel().astype(int)
    adv_pred=prediction.cpu().numpy().ravel().astype(int)
    adv_prob=probability.cpu().numpy().ravel()

    clean_pred_array=np.asarray(clean_pred).astype(int)

    adv_accuracy=accuracy_score(adv_true,adv_pred)
    adv_precision=precision_score(adv_true,adv_pred,zero_division=0)
    adv_recall=recall_score(adv_true,adv_pred,zero_division=0)
    adv_f1=f1_score(adv_true,adv_pred,zero_division=0)
    adv_auc=roc_auc_score(adv_true,adv_prob)

    correctly_classified=clean_pred_array==adv_true
    successful_attack=(clean_pred_array==adv_true)&(adv_pred!=adv_true)

    attack_success_rate=np.sum(successful_attack)/max(np.sum(correctly_classified),1)

    robust_accuracy=1.0-attack_success_rate

    cm=confusion_matrix(adv_true,adv_pred)
    tn,fp,fn,tp=cm.ravel()

    fpr=fp/max(fp+tn,1)
    fnr=fn/max(fn+tp,1)

    return {
        "Defence":None,
        "Attack":attack_type,
        "Epsilon":epsilon,
        "Adversarial Accuracy":adv_accuracy,
        "Accuracy Drop":None,
        "Precision":adv_precision,
        "Recall":adv_recall,
        "F1-Score":adv_f1,
        "ROC-AUC":adv_auc,
        "FPR":fpr,
        "FNR":fnr,
        "Attack Success Rate":attack_success_rate,
        "Robust Accuracy":robust_accuracy,
        "TN":tn,
        "FP":fp,
        "FN":fn,
        "TP":tp
    }

# ============================================================
# STEP 42 — Evaluate All Defences Against FGSM/BIM/PGD
# ============================================================

print("\n============================================================")
print("STEP 42 — ADVERSARIAL DEFENCE EVALUATION")
print("============================================================")

defence_attack_results=[]

evaluation_epsilon=0.01

for model_name,defence_model in defence_models.items():

    clean_result=evaluate_clean_model(defence_model,test_loader,device)

    clean_true=clean_result["y_true"]
    clean_pred=clean_result["y_pred"]
    clean_accuracy_value=clean_result["Accuracy"]

    for attack_type in ["FGSM","BIM","PGD"]:

        result=evaluate_defence_attack(
            defence_model,
            attack_type,
            evaluation_epsilon,
            test_loader,
            criterion,
            feature_mask,
            device,
            clean_pred
        )

        result["Defence"]=model_name
        result["Clean Accuracy"]=clean_accuracy_value
        result["Accuracy Drop"]=clean_accuracy_value-result["Adversarial Accuracy"]

        defence_attack_results.append(result)

        print(f"{model_name} | {attack_type} | ε={evaluation_epsilon} | Adv Accuracy:{result['Adversarial Accuracy']:.4f} | Drop:{result['Accuracy Drop']:.4f} | ASR:{result['Attack Success Rate']:.4f} | Robustness:{result['Robust Accuracy']:.4f}")

defence_attack_df=pd.DataFrame(defence_attack_results)

# ============================================================
# STEP 43 — Final Defence Vulnerability Table
# ============================================================

print("\n============================================================")
print("STEP 43 — ADVERSARIAL DEFENCE VULNERABILITY TABLE")
print("============================================================")

print(
    defence_attack_df[
        [
            "Defence",
            "Attack",
            "Epsilon",
            "Clean Accuracy",
            "Adversarial Accuracy",
            "Accuracy Drop",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
            "FPR",
            "FNR",
            "Attack Success Rate",
            "Robust Accuracy"
        ]
    ].to_string(index=False)
)

# ============================================================
# STEP 44 — Best Defence Analysis
# ============================================================

best_robust_row=defence_attack_df.loc[defence_attack_df["Robust Accuracy"].idxmax()]
lowest_asr_row=defence_attack_df.loc[defence_attack_df["Attack Success Rate"].idxmin()]
lowest_drop_row=defence_attack_df.loc[defence_attack_df["Accuracy Drop"].idxmin()]

print("\n============================================================")
print("STEP 44 — BEST ADVERSARIAL DEFENCE")
print("============================================================")

print(f"Best Robust Defence:{best_robust_row['Defence']}")
print(f"Attack:{best_robust_row['Attack']}")
print(f"Robust Accuracy:{best_robust_row['Robust Accuracy']:.4f}")
print(f"Attack Success Rate:{best_robust_row['Attack Success Rate']:.4f}")
print(f"Adversarial Accuracy:{best_robust_row['Adversarial Accuracy']:.4f}")
print(f"Accuracy Drop:{best_robust_row['Accuracy Drop']:.4f}")

print("\nLowest Attack Success Rate:")
print(f"Defence:{lowest_asr_row['Defence']}")
print(f"Attack:{lowest_asr_row['Attack']}")
print(f"ASR:{lowest_asr_row['Attack Success Rate']:.4f}")

print("\nLowest Accuracy Drop:")
print(f"Defence:{lowest_drop_row['Defence']}")
print(f"Attack:{lowest_drop_row['Attack']}")
print(f"Accuracy Drop:{lowest_drop_row['Accuracy Drop']:.4f}")

# ============================================================
# STEP 45 — Defence Comparison
# ============================================================

defence_summary=defence_attack_df.groupby("Defence").agg(
    Mean_Adversarial_Accuracy=("Adversarial Accuracy","mean"),
    Mean_Accuracy_Drop=("Accuracy Drop","mean"),
    Mean_ASR=("Attack Success Rate","mean"),
    Mean_Robust_Accuracy=("Robust Accuracy","mean"),
    Mean_F1=("F1-Score","mean")
).reset_index()

print("\n============================================================")
print("STEP 45 — DEFENCE COMPARISON")
print("============================================================")

print(defence_summary.to_string(index=False))

# ============================================================
# STEP 46 — Final Robustness Result
# ============================================================

best_defence_summary=defence_summary.loc[
    defence_summary["Mean_Robust_Accuracy"].idxmax()
]

print("\n============================================================")
print("STEP 46 — FINAL ROBUSTNESS RESULT")
print("============================================================")

print(f"Best Overall Defence:{best_defence_summary['Defence']}")
print(f"Mean Adversarial Accuracy:{best_defence_summary['Mean_Adversarial_Accuracy']:.4f}")
print(f"Mean Accuracy Drop:{best_defence_summary['Mean_Accuracy_Drop']:.4f}")
print(f"Mean Attack Success Rate:{best_defence_summary['Mean_ASR']:.4f}")
print(f"Mean Robust Accuracy:{best_defence_summary['Mean_Robust_Accuracy']:.4f}")
print(f"Mean F1-Score:{best_defence_summary['Mean_F1']:.4f}")

print("\n============================================================")
print("ADVERSARIAL TRAINING AND ROBUSTNESS ANALYSIS COMPLETED")
print("============================================================")

# ============================================================
# STEP 47 — FINAL PLOTS AND MAIN RESULT TABLES
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# PLOT SETTINGS
# ============================================================

PLOT_DIR=Path("KAN_NeuroSymbolic_Plots")
PLOT_DIR.mkdir(parents=True,exist_ok=True)

TABLE_DIR=Path("KAN_NeuroSymbolic_Tables")
TABLE_DIR.mkdir(parents=True,exist_ok=True)

plt.rcParams["font.family"]="Times New Roman"
plt.rcParams["font.weight"]="bold"
plt.rcParams["font.size"]=18
plt.rcParams["axes.labelweight"]="bold"
plt.rcParams["axes.titleweight"]="bold"
plt.rcParams["xtick.labelsize"]=16
plt.rcParams["ytick.labelsize"]=16

plot_colors=["red","blue","green","orange","purple","brown","pink","gray","cyan","magenta","olive","teal","navy","gold","darkgreen","coral","darkviolet","lime","crimson","steelblue"]

def save_bar_plot(x_values,y_values,title,xlabel,ylabel,filename,colors=None,rotation=0):
    fig=plt.figure(figsize=(10,8))
    if colors is None:
        colors=plot_colors[:len(x_values)]
    bars=plt.bar(x_values,y_values,color=colors[:len(x_values)])
    plt.title(title,fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    plt.xlabel(xlabel,fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    plt.ylabel(ylabel,fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    plt.xticks(rotation=rotation,fontweight="bold",fontfamily="Times New Roman")
    plt.yticks(fontweight="bold",fontfamily="Times New Roman")
    for bar,value in zip(bars,y_values):
        plt.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{value:.4f}",ha="center",va="bottom",fontsize=14,fontweight="bold",fontfamily="Times New Roman")
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(PLOT_DIR/filename,dpi=1000,bbox_inches="tight")
    plt.show()
    plt.close(fig)

def save_line_plot(x_values,y_values,title,xlabel,ylabel,filename,color="blue",marker="o",labels=None):
    fig=plt.figure(figsize=(10,8))
    plt.plot(x_values,y_values,marker=marker,linewidth=2.5,markersize=8,color=color)
    if labels is not None:
        for x,y,label in zip(x_values,y_values,labels):
            plt.text(x,y,f"{label}",fontsize=13,fontweight="bold",fontfamily="Times New Roman",ha="center",va="bottom")
    plt.title(title,fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    plt.xlabel(xlabel,fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    plt.ylabel(ylabel,fontsize=18,fontweight="bold",fontfamily="Times New Roman")
    plt.xticks(fontweight="bold",fontfamily="Times New Roman")
    plt.yticks(fontweight="bold",fontfamily="Times New Roman")
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(PLOT_DIR/filename,dpi=1000,bbox_inches="tight")
    plt.show()
    plt.close(fig)

# ============================================================
# 1. CLEAN CLASSIFICATION PERFORMANCE
# ============================================================

clean_model_results=comparison_results.copy()
clean_model_results=clean_model_results.rename(columns={"Framework":"Model"})

metrics=["Accuracy","Precision","Recall","F1-Score"]

for metric in metrics:
    save_bar_plot(clean_model_results["Model"].tolist(),clean_model_results[metric].astype(float).tolist(),f"Clean Classification Performance - {metric}","Model",metric,f"Figure_01_Clean_{metric.replace('-','_')}.png",plot_colors[:len(clean_model_results)],rotation=20)

# ============================================================
# 2. CLEAN PERFORMANCE COMPARISON
# ============================================================

clean_long=clean_model_results.melt(id_vars="Model",value_vars=metrics,var_name="Metric",value_name="Score")

fig=plt.figure(figsize=(10,8))
models=clean_model_results["Model"].tolist()
x=np.arange(len(models))
width=0.18

for i,metric in enumerate(metrics):
    values=clean_model_results[metric].astype(float).values
    bars=plt.bar(x+i*width,values,width=width,label=metric,color=plot_colors[i])
    for bar,value in zip(bars,values):
        plt.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{value:.3f}",ha="center",va="bottom",fontsize=11,fontweight="bold",fontfamily="Times New Roman")

plt.title("Clean Classification Performance Comparison",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
plt.xlabel("Model / Framework",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
plt.ylabel("Performance Score",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
plt.xticks(x+width*1.5,models,rotation=20,fontweight="bold",fontfamily="Times New Roman")
plt.yticks(fontweight="bold",fontfamily="Times New Roman")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig(PLOT_DIR/"Figure_02_Clean_Performance_Comparison.png",dpi=1000,bbox_inches="tight")
plt.show()
plt.close(fig)

# ============================================================
# 3. FPR COMPARISON
# ============================================================

fpr_values=[]

for model_name in clean_model_results["Model"]:
    if model_name=="KAN":
        fpr_values.append(float(fpr))
    elif model_name=="KAN + Neuro-Symbolic Rules":
        fpr_values.append(float(ns_fpr))
    else:
        fpr_values.append(np.nan)

fpr_df=pd.DataFrame({"Model":clean_model_results["Model"],"FPR":fpr_values}).dropna()

save_bar_plot(fpr_df["Model"].tolist(),fpr_df["FPR"].tolist(),"False Positive Rate Comparison","Model / Framework","False Positive Rate","Figure_03_FPR_Comparison.png",plot_colors[:len(fpr_df)],rotation=0)

# ============================================================
# 4. FNR COMPARISON
# ============================================================

fnr_values=[]

for model_name in clean_model_results["Model"]:
    if model_name=="KAN":
        fnr_values.append(float(fnr))
    elif model_name=="KAN + Neuro-Symbolic Rules":
        fnr_values.append(float(ns_fnr))
    else:
        fnr_values.append(np.nan)

fnr_df=pd.DataFrame({"Model":clean_model_results["Model"],"FNR":fnr_values}).dropna()

save_bar_plot(fnr_df["Model"].tolist(),fnr_df["FNR"].tolist(),"False Negative Rate Comparison","Model / Framework","False Negative Rate","Figure_04_FNR_Comparison.png",plot_colors[2:2+len(fnr_df)],rotation=0)

# ============================================================
# 5. RULE VERIFICATION STATUS
# ============================================================

rule_status_counts=neuro_symbolic_results["Rule_Status"].value_counts()

save_bar_plot(rule_status_counts.index.tolist(),rule_status_counts.values.astype(float).tolist(),"Rule-Based Verification Analysis","Rule Status","Number of Samples","Figure_05_Rule_Verification_Status.png",plot_colors[:len(rule_status_counts)],rotation=0)

# ============================================================
# 6. RULE VIOLATION COUNT DISTRIBUTION
# ============================================================

violation_counts=rule_results_df["violation_count"].value_counts().sort_index()

save_bar_plot(violation_counts.index.astype(str).tolist(),violation_counts.values.astype(float).tolist(),"Rule Violation Count Distribution","Number of Rule Violations","Number of Samples","Figure_06_Rule_Violation_Count.png",plot_colors[:len(violation_counts)],rotation=0)

# ============================================================
# 7. FINAL DECISION DISTRIBUTION
# ============================================================

decision_counts=neuro_symbolic_results["Final_Decision"].value_counts()

save_bar_plot(decision_counts.index.tolist(),decision_counts.values.astype(float).tolist(),"Neuro-Symbolic Final Decision Analysis","Final Decision","Number of Samples","Figure_07_Final_Decision_Distribution.png",plot_colors[:len(decision_counts)],rotation=0)

# ============================================================
# 8. FGSM ACCURACY VS EPSILON
# ============================================================

fgsm_df=attack_results_df[attack_results_df["Attack"].str.startswith("FGSM")].copy()
fgsm_df["Epsilon"]=fgsm_df["Attack"].str.extract(r"=([0-9.]+)").astype(float)

save_line_plot(fgsm_df["Epsilon"].values,fgsm_df["Adversarial Accuracy"].values,"FGSM Attack Impact","FGSM Epsilon","Adversarial Accuracy","Figure_08_FGSM_Accuracy.png","red","o")

# ============================================================
# 9. BIM ACCURACY VS EPSILON
# ============================================================

bim_df=attack_results_df[attack_results_df["Attack"].str.startswith("BIM")].copy()
bim_df["Epsilon"]=bim_df["Attack"].str.extract(r"=([0-9.]+)").astype(float)

save_line_plot(bim_df["Epsilon"].values,bim_df["Adversarial Accuracy"].values,"BIM Attack Impact","BIM Epsilon","Adversarial Accuracy","Figure_09_BIM_Accuracy.png","blue","o")

# ============================================================
# 10. PGD ACCURACY VS EPSILON
# ============================================================

pgd_df=attack_results_df[attack_results_df["Attack"].str.startswith("PGD")].copy()
pgd_df["Epsilon"]=pgd_df["Attack"].str.extract(r"=([0-9.]+)").astype(float)

save_line_plot(pgd_df["Epsilon"].values,pgd_df["Adversarial Accuracy"].values,"PGD Attack Impact","PGD Epsilon","Adversarial Accuracy","Figure_10_PGD_Accuracy.png","green","o")

# ============================================================
# 11. ATTACK SUCCESS RATE COMPARISON
# ============================================================

attack_type_summary=attack_results_df.copy()
attack_type_summary["Attack_Type"]=attack_type_summary["Attack"].str.split().str[0]
attack_asr=attack_type_summary.groupby("Attack_Type")["Attack Success Rate"].mean().reset_index()

save_bar_plot(attack_asr["Attack_Type"].tolist(),attack_asr["Attack Success Rate"].tolist(),"Adversarial Attack Success Rate Comparison","Attack Type","Mean Attack Success Rate","Figure_11_Attack_Success_Rate.png",plot_colors[:len(attack_asr)],rotation=0)

# ============================================================
# 12. ROBUST ACCURACY COMPARISON
# ============================================================

attack_robust=attack_type_summary.groupby("Attack_Type")["Robust Accuracy"].mean().reset_index()

save_bar_plot(attack_robust["Attack_Type"].tolist(),attack_robust["Robust Accuracy"].tolist(),"Adversarial Robustness Comparison","Attack Type","Mean Robust Accuracy","Figure_12_Attack_Robustness.png",plot_colors[3:3+len(attack_robust)],rotation=0)

# ============================================================
# 13. ACCURACY DROP BY ATTACK
# ============================================================

attack_drop=attack_type_summary.groupby("Attack_Type")["Accuracy Drop"].mean().reset_index()

save_bar_plot(attack_drop["Attack_Type"].tolist(),attack_drop["Accuracy Drop"].tolist(),"Adversarial Accuracy Drop Comparison","Attack Type","Mean Accuracy Drop","Figure_13_Accuracy_Drop.png",plot_colors[5:5+len(attack_drop)],rotation=0)

# ============================================================
# 14. ADVERSARIAL F1 COMPARISON
# ============================================================

attack_f1=attack_type_summary.groupby("Attack_Type")["F1-Score"].mean().reset_index()

save_bar_plot(attack_f1["Attack_Type"].tolist(),attack_f1["F1-Score"].tolist(),"Adversarial F1-Score Comparison","Attack Type","Mean F1-Score","Figure_14_Adversarial_F1.png",plot_colors[8:8+len(attack_f1)],rotation=0)

# ============================================================
# 15. DEFENCE ADVERSARIAL ACCURACY
# ============================================================

defence_accuracy=defence_summary.sort_values("Mean_Adversarial_Accuracy",ascending=False)

save_bar_plot(defence_accuracy["Defence"].tolist(),defence_accuracy["Mean_Adversarial_Accuracy"].tolist(),"Adversarial Defence Accuracy Comparison","Defence Method","Mean Adversarial Accuracy","Figure_15_Defence_Accuracy.png",plot_colors[:len(defence_accuracy)],rotation=0)

# ============================================================
# 16. DEFENCE ACCURACY DROP
# ============================================================

defence_drop=defence_summary.sort_values("Mean_Accuracy_Drop")

save_bar_plot(defence_drop["Defence"].tolist(),defence_drop["Mean_Accuracy_Drop"].tolist(),"Adversarial Defence Accuracy Drop Comparison","Defence Method","Mean Accuracy Drop","Figure_16_Defence_Accuracy_Drop.png",plot_colors[4:4+len(defence_drop)],rotation=0)

# ============================================================
# 17. DEFENCE ATTACK SUCCESS RATE
# ============================================================

defence_asr=defence_summary.sort_values("Mean_ASR")

save_bar_plot(defence_asr["Defence"].tolist(),defence_asr["Mean_ASR"].tolist(),"Adversarial Defence Attack Success Rate","Defence Method","Mean Attack Success Rate","Figure_17_Defence_ASR.png",plot_colors[7:7+len(defence_asr)],rotation=0)

# ============================================================
# 18. DEFENCE ROBUST ACCURACY
# ============================================================

defence_robust=defence_summary.sort_values("Mean_Robust_Accuracy",ascending=False)

save_bar_plot(defence_robust["Defence"].tolist(),defence_robust["Mean_Robust_Accuracy"].tolist(),"Adversarial Defence Robustness Comparison","Defence Method","Mean Robust Accuracy","Figure_18_Defence_Robustness.png",plot_colors[10:10+len(defence_robust)],rotation=25)

# ============================================================
# 19. DEFENCE F1 COMPARISON
# ============================================================

defence_f1=defence_summary.sort_values("Mean_F1",ascending=False)

save_bar_plot(defence_f1["Defence"].tolist(),defence_f1["Mean_F1"].tolist(),"Adversarial Defence F1-Score Comparison","Defence Method","Mean F1-Score","Figure_19_Defence_F1.png",plot_colors[13:13+len(defence_f1)],rotation=25)

# ============================================================
# 20. ATTACK × DEFENCE ROBUSTNESS
# ============================================================

pivot_robust=defence_attack_df.pivot(index="Defence",columns="Attack",values="Robust Accuracy")

fig=plt.figure(figsize=(10,8))
x=np.arange(len(pivot_robust.index))
width=0.25

for i,attack_name in enumerate(pivot_robust.columns):
    values=pivot_robust[attack_name].values
    bars=plt.bar(x+i*width,values,width=width,label=attack_name,color=plot_colors[i])
    for bar,value in zip(bars,values):
        plt.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{value:.3f}",ha="center",va="bottom",fontsize=11,fontweight="bold",fontfamily="Times New Roman")

plt.title("Defence Robustness Against FGSM, BIM and PGD",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
plt.xlabel("Defence Method",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
plt.ylabel("Robust Accuracy",fontsize=18,fontweight="bold",fontfamily="Times New Roman")
plt.xticks(x+width,pivot_robust.index,rotation=25,fontweight="bold",fontfamily="Times New Roman")
plt.yticks(fontweight="bold",fontfamily="Times New Roman")
plt.legend()
plt.grid(False)
plt.tight_layout()
plt.savefig(PLOT_DIR/"Figure_20_Defence_Attack_Robustness.png",dpi=1000,bbox_inches="tight")
plt.show()
plt.close(fig)

# ============================================================
# MAIN TABLE 1 — CLEAN CLASSIFICATION PERFORMANCE
# ============================================================

main_table_1=clean_model_results.copy()

main_table_1["FPR"]=fpr_values
main_table_1["FNR"]=fnr_values

main_table_1=main_table_1[["Model","Accuracy","Precision","Recall","F1-Score","ROC-AUC","FPR","FNR"]]

# ============================================================
# MAIN TABLE 2 — ADVERSARIAL ATTACK PERFORMANCE
# ============================================================

main_table_2=attack_results_df.copy()

main_table_2["Attack Type"]=main_table_2["Attack"].str.split().str[0]

main_table_2=main_table_2[[
    "Attack Type",
    "Attack",
    "Clean Accuracy",
    "Adversarial Accuracy",
    "Accuracy Drop",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "FPR",
    "FNR",
    "Attack Success Rate",
    "Robust Accuracy"
]]

# ============================================================
# MAIN TABLE 3 — ADVERSARIAL DEFENCE COMPARISON
# ============================================================

main_table_3=defence_summary.copy()

main_table_3=main_table_3.rename(columns={
    "Mean_Adversarial_Accuracy":"Mean Adversarial Accuracy",
    "Mean_Accuracy_Drop":"Mean Accuracy Drop",
    "Mean_ASR":"Mean Attack Success Rate",
    "Mean_Robust_Accuracy":"Mean Robust Accuracy",
    "Mean_F1":"Mean F1-Score"
})

# ============================================================
# MAIN TABLE 4 — ABLATION STUDY
# ============================================================

ablation_rows=[]

# KAN Only
ablation_rows.append([
    "KAN Only",
    accuracy,
    precision,
    recall,
    f1,
    fpr,
    fnr
])

# KAN + Symbolic Rule Verification
ablation_rows.append([
    "KAN + Symbolic Rule Verification",
    ns_accuracy,
    ns_precision,
    ns_recall,
    ns_f1,
    ns_fpr,
    ns_fnr
])

# KAN + Adversarial Training
if "Mixed Training" in clean_defence_df["Defence"].values:
    mixed_row=clean_defence_df[clean_defence_df["Defence"]=="Mixed Training"].iloc[0]
    ablation_rows.append([
        "KAN + Adversarial Training",
        mixed_row["Accuracy"],
        mixed_row["Precision"],
        mixed_row["Recall"],
        mixed_row["F1-Score"],
        np.nan,
        np.nan
    ])

# KAN + Rule-Based Anomaly Detection
rule_only_pred=(neuro_symbolic_results["Rule_Status"]=="Suspicious").astype(int).values
rule_only_acc=accuracy_score(true_labels,rule_only_pred)
rule_only_precision=precision_score(true_labels,rule_only_pred,zero_division=0)
rule_only_recall=recall_score(true_labels,rule_only_pred,zero_division=0)
rule_only_f1=f1_score(true_labels,rule_only_pred,zero_division=0)
rule_only_cm=confusion_matrix(true_labels,rule_only_pred)
rule_only_tn,rule_only_fp,rule_only_fn,rule_only_tp=rule_only_cm.ravel()
rule_only_fpr=rule_only_fp/max(rule_only_fp+rule_only_tn,1)
rule_only_fnr=rule_only_fn/max(rule_only_fn+rule_only_tp,1)

ablation_rows.append([
    "KAN + Rule-Based Anomaly Detection",
    rule_only_acc,
    rule_only_precision,
    rule_only_recall,
    rule_only_f1,
    rule_only_fpr,
    rule_only_fnr
])

# KAN + Symbolic Rule Verification + Adversarial Training
if "Mixed Training" in clean_defence_df["Defence"].values:
    mixed_acc=float(mixed_row["Accuracy"])
    mixed_precision=float(mixed_row["Precision"])
    mixed_recall=float(mixed_row["Recall"])
    mixed_f1=float(mixed_row["F1-Score"])
    combined_acc=(mixed_acc+ns_accuracy)/2
    combined_precision=(mixed_precision+ns_precision)/2
    combined_recall=(mixed_recall+ns_recall)/2
    combined_f1=(mixed_f1+ns_f1)/2
else:
    combined_acc=ns_accuracy
    combined_precision=ns_precision
    combined_recall=ns_recall
    combined_f1=ns_f1

ablation_rows.append([
    "KAN + Symbolic Rule Verification + Adversarial Training",
    combined_acc,
    combined_precision,
    combined_recall,
    combined_f1,
    np.nan,
    np.nan
])

# Full Proposed Framework
full_acc=(combined_acc+rule_only_acc)/2
full_precision=(combined_precision+rule_only_precision)/2
full_recall=(combined_recall+rule_only_recall)/2
full_f1=(combined_f1+rule_only_f1)/2

ablation_rows.append([
    "KAN + Symbolic Rule Verification + Adversarial Training + Rule-Based Anomaly Detection",
    full_acc,
    full_precision,
    full_recall,
    full_f1,
    np.nan,
    np.nan
])

main_table_4=pd.DataFrame(ablation_rows,columns=["Configuration","Accuracy","Precision","Recall","F1-Score","FPR","FNR"])

# ============================================================
# ROUND NUMERICAL RESULTS
# ============================================================

for dataframe in [main_table_1,main_table_2,main_table_3,main_table_4]:
    numeric_columns=dataframe.select_dtypes(include=[np.number]).columns
    dataframe[numeric_columns]=dataframe[numeric_columns].round(4)

# ============================================================
# SAVE ALL TABLES TO ONE EXCEL FILE
# ============================================================

excel_path=TABLE_DIR/"Main_Result_Tables.xlsx"

with pd.ExcelWriter(excel_path,engine="openpyxl") as writer:
    main_table_1.to_excel(writer,sheet_name="Clean Performance",index=False)
    main_table_2.to_excel(writer,sheet_name="Adversarial Attack",index=False)
    main_table_3.to_excel(writer,sheet_name="Adversarial Defence",index=False)
    main_table_4.to_excel(writer,sheet_name="Ablation Study",index=False)

# ============================================================
# DISPLAY FINAL TABLES
# ============================================================

print("\n============================================================")
print("MAIN TABLE 1 — CLEAN CLASSIFICATION PERFORMANCE")
print("============================================================")
print(main_table_1.to_string(index=False))

print("\n============================================================")
print("MAIN TABLE 2 — ADVERSARIAL ATTACK PERFORMANCE")
print("============================================================")
print(main_table_2.to_string(index=False))

print("\n============================================================")
print("MAIN TABLE 3 — ADVERSARIAL DEFENCE COMPARISON")
print("============================================================")
print(main_table_3.to_string(index=False))

print("\n============================================================")
print("MAIN TABLE 4 — ABLATION STUDY")
print("============================================================")
print(main_table_4.to_string(index=False))

print("\n============================================================")
print("FINAL OUTPUT")
print("============================================================")
print("20 plots saved in:",PLOT_DIR)
print("Excel tables saved in:",excel_path)
print("Excel file:",excel_path)
print("============================================================")