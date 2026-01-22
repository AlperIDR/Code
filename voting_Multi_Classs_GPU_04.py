# ================== IMPORTS ==================
from sklearn.ensemble import VotingClassifier
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # kept to avoid changing behavior

import ReadHC_PD_COPD_Data as rd
import Write_Metric_To_Excel as wte  # kept (not used)

# Classifiers
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    KFold
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import joblib
import os
import multiprocessing

# ================== ENV / GLOBALS ==================
os.environ["LOKY_MAX_CPU_COUNT"] = "16"  # upper bound, split per task

f_NR = 1
PC_NAME = "GPU_Multi_V01_1010cv_NoDur"
pathEx = "Reports"
CV = 11

# GPUs available on the server
GPU_IDS = [0, 1, 2, 3]      # adapt if fewer/more GPUs
N_CPU_INNER = 4             # CPU threads per task for RF/SVM grid search

# ================== FEATURE / LABEL NAMES ==================
MODEL_FEATURES = [
    'Age', 'Gender',
    'mean_F0_list', 'sd_F0_list', 'hnr_list',
    'localJitter', 'localabsoluteJitter', 'rapJitter', 'ppq5Jitter', 'ddpJitter',
    'localShimmer', 'localdbShimmer', 'apq3Shimmer', 'apq5Shimmer',
    'apq11Shimmer', 'ddaShimmer',
    'f1_mean', 'f2_mean', 'f3_mean', 'f4_mean',
    'f1_median', 'f2_median', 'f3_median', 'f4_median',
    'MFCC1_mean', 'MFCC2_mean', 'MFCC3_mean', 'MFCC4_mean', 'MFCC5_mean',
    'MFCC6_mean', 'MFCC7_mean', 'MFCC8_mean', 'MFCC9_mean', 'MFCC10_mean',
    'MFCC11_mean', 'MFCC12_mean', 'MFCC13_mean',
    'DMFCC1_mean', 'DMFCC2_mean', 'DMFCC3_mean', 'DMFCC4_mean', 'DMFCC5_mean',
    'DMFCC6_mean', 'DMFCC7_mean', 'DMFCC8_mean', 'DMFCC9_mean', 'DMFCC10_mean',
    'DMFCC11_mean', 'DMFCC12_mean', 'DMFCC13_mean',
    'D2MFCC1_mean', 'D2MFCC2_mean', 'D2MFCC3_mean', 'D2MFCC4_mean',
    'D2MFCC5_mean', 'D2MFCC6_mean', 'D2MFCC7_mean', 'D2MFCC8_mean',
    'D2MFCC9_mean', 'D2MFCC10_mean', 'D2MFCC11_mean', 'D2MFCC12_mean',
    'D2MFCC13_mean',
    'MFCC1_std', 'MFCC2_std', 'MFCC3_std', 'MFCC4_std', 'MFCC5_std',
    'MFCC6_std', 'MFCC7_std', 'MFCC8_std', 'MFCC9_std', 'MFCC10_std',
    'MFCC11_std', 'MFCC12_std', 'MFCC13_std',
    'DMFCC1_std', 'DMFCC2_std', 'DMFCC3_std', 'DMFCC4_std', 'DMFCC5_std',
    'DMFCC6_std', 'DMFCC7_std', 'DMFCC8_std', 'DMFCC9_std', 'DMFCC10_std',
    'DMFCC11_std', 'DMFCC12_std', 'DMFCC13_std',
    'D2MFCC1_std', 'D2MFCC2_std', 'D2MFCC3_std', 'D2MFCC4_std',
    'D2MFCC5_std', 'D2MFCC6_std', 'D2MFCC7_std', 'D2MFCC8_std',
    'D2MFCC9_std', 'D2MFCC10_std', 'D2MFCC11_std', 'D2MFCC12_std',
    'D2MFCC13_std'
]

LABEL_NAMES = ["HC", "COPD", "PD"]  # 0, 1, 2
voting_type = 'soft'


# ================== STATIC PARAM GRIDS ==================
param_grid_RF = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10]
}

param_grid_SVM = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf', 'poly'],
    'degree': [2, 3, 4],
}

param_grid_CB = {
    'iterations': [100, 200, 300],
    'learning_rate': [0.01, 0.1, 0.2],
    'depth': [4, 6, 8],
    'l2_leaf_reg': [1, 3, 5]
}

param_grid_LGB = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.1, 0.2],
    'num_leaves': [20, 31, 50],
    'max_depth': [-1, 10, 20],
    'lambda_l1': [0, 0.1, 0.2],
    'min_child_samples': [20, 30, 40]
}


def count_labels(labels, label_name):
    unique, counts = np.unique(labels, return_counts=True)
    label_counts = dict(zip(unique, counts))
    print(f"Counts in {label_name}:")
    for lab in sorted(label_counts.keys()):
        name = LABEL_NAMES[lab] if lab < len(LABEL_NAMES) else f"Class_{lab}"
        print(f"  Label {lab} ({name}): {label_counts[lab]}")
    print("\n")


# ================== CSV HELPERS (NEW) ==================
CSV_COLUMNS = [
    "PC_NAME", "nested_config", "gpu_id", "outer_folds", "inner_folds",
    "precision_macro", "recall_macro", "f1_macro", "accuracy"
]

def _append_one_row_csv(csv_path, row_dict):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    df = pd.DataFrame([row_dict], columns=CSV_COLUMNS)
    df.to_csv(csv_path, mode="a", header=not file_exists, index=False)

def append_one_row_csv_locked(csv_path, row_dict, lock):
    # Make append safe when multiple processes write at the same time
    with lock:
        _append_one_row_csv(csv_path, row_dict)


# ================== WORKER: RUN ONE (i, j) ON ONE GPU ==================
def run_nested_for_config(i, j,
                          gpu_id,
                          X_train_Main, y_train_Main,
                          X_val_Main, y_val_Main,
                          TestDF, TestLabels,
                          csv_lock,
                          csv_val_path, csv_test_path, csv_train_path):
    """
    Runs the full nested CV for a single (i, j) configuration
    on a specific GPU (gpu_id) and returns metrics for that config.
    """
    # Each worker sees only its assigned GPU as "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"[PID {os.getpid()}] Running nested {i}X{j} on GPU {gpu_id}")

    # Base estimators INSIDE worker (after CUDA_VISIBLE_DEVICES is set)
    RF_Classifier_base = RandomForestClassifier()
    SVM_Classifier_base = SVC(probability=True)

    CB_Classifier_base = CatBoostClassifier(
        task_type="GPU",
        devices="0",     # refers to the single visible GPU in this process
        verbose=False
    )

    LGB_Classifier_base = LGBMClassifier(
        device_type="gpu",
        verbose=-1
    )

    # Outer CV
    outer_cv = KFold(n_splits=i, shuffle=True, random_state=42)
    outer_scores_Vote = []

    voting_clf = None
    best_rf_model = None
    best_svm_model = None
    best_cb_model = None
    best_lgb_model = None

    for train_idx, test_idx in outer_cv.split(X_train_Main):
        X_train = X_train_Main.iloc[train_idx]
        X_test = X_train_Main.iloc[test_idx]
        y_train = y_train_Main[train_idx]
        y_test = y_train_Main[test_idx]

        inner_cv = KFold(n_splits=j, shuffle=True, random_state=42)

        # RF & SVM with CPU parallelism
        grid_search_RF = GridSearchCV(
            estimator=RF_Classifier_base,
            param_grid=param_grid_RF,
            cv=inner_cv,
            n_jobs=N_CPU_INNER,
            refit=False
        )
        grid_search_SVM = GridSearchCV(
            estimator=SVM_Classifier_base,
            param_grid=param_grid_SVM,
            cv=inner_cv,
            n_jobs=N_CPU_INNER,
            refit=False
        )

        # CB & LGB use GPU internally
        grid_search_CB = GridSearchCV(
            estimator=CB_Classifier_base,
            param_grid=param_grid_CB,
            cv=inner_cv,
            n_jobs=1,
            refit=False
        )
        grid_search_LGB = GridSearchCV(
            estimator=LGB_Classifier_base,
            param_grid=param_grid_LGB,
            cv=inner_cv,
            n_jobs=1,
            refit=False
        )

        # Fit grid searches
        grid_search_RF.fit(X_train, y_train)
        grid_search_SVM.fit(X_train, y_train)
        grid_search_CB.fit(X_train, y_train)
        grid_search_LGB.fit(X_train, y_train)

        # Refit best models once on full outer-train set
        best_rf_model = RandomForestClassifier(**grid_search_RF.best_params_)
        best_rf_model.fit(X_train, y_train)

        best_svm_model = SVC(probability=True, **grid_search_SVM.best_params_)
        best_svm_model.fit(X_train, y_train)

        best_cb_model = CatBoostClassifier(
            task_type="GPU",
            devices="0",
            verbose=False,
            **grid_search_CB.best_params_
        )
        best_cb_model.fit(X_train, y_train)

        best_lgb_model = LGBMClassifier(
            device_type="gpu",
            verbose=-1,
            **grid_search_LGB.best_params_
        )
        best_lgb_model.fit(X_train, y_train)

        voting_clf = VotingClassifier(
            estimators=[
                ('rf', best_rf_model),
                ('svm', best_svm_model),
                ('cb', best_cb_model),
                ('lgb', best_lgb_model)
            ],
            voting=voting_type
        )
        voting_clf.fit(X_train, y_train)

        outer_score_Vote = voting_clf.score(X_test, y_test)
        outer_scores_Vote.append(outer_score_Vote)

    # ================== SAVE MODEL BUNDLE ==================
    rng = np.random.default_rng(42)
    bg_size = min(200, X_train_Main.shape[0])
    bg_idx = rng.choice(X_train_Main.shape[0], size=bg_size, replace=False)
    X_background = X_train_Main.iloc[bg_idx].values

    model_bundle = {
        "voting_clf": voting_clf,
        "best_rf": best_rf_model,
        "best_svm": best_svm_model,
        "best_cb": best_cb_model,
        "best_lgb": best_lgb_model,
        "outer_scores_vote": outer_scores_Vote,
        "feature_names": MODEL_FEATURES,
        "label_names": LABEL_NAMES,
        "X_background": X_background,
        "PC_NAME": PC_NAME,
        "nested_config": f"{i}X{j}",
    }

    os.makedirs("./TrainedModels", exist_ok=True)
    joblib.dump(
        model_bundle,
        f'./TrainedModels/Analyse_Vote_Nested_{i}X{j}_{PC_NAME}.pkl'
    )

    os.makedirs("Reports/Nested_Reports", exist_ok=True)
    with open(f"Reports/Nested_Reports/Voting_OuterPerfomance_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot :\n{outer_scores_Vote}\n")

    # ================== EVALUATION (same as your original) ==================
    # Validation
    predicted_classes_Vote = voting_clf.predict(X_val_Main)
    report_Vote = classification_report(
        y_val_Main,
        predicted_classes_Vote,
        target_names=LABEL_NAMES
    )
    print(f"[{i}X{j}] Classification Report For Voting Classifier (Validation):")
    print(report_Vote)

    precisionVal = precision_score(y_val_Main, predicted_classes_Vote, average='macro')
    recallVal = recall_score(y_val_Main, predicted_classes_Vote, average='macro')
    f1Val = f1_score(y_val_Main, predicted_classes_Vote, average='macro')
    accVal = accuracy_score(y_val_Main, predicted_classes_Vote)

    # Test (unseen)
    predicted_classes_VoteU = voting_clf.predict(TestDF)
    report_VoteU = classification_report(
        TestLabels,
        predicted_classes_VoteU,
        target_names=LABEL_NAMES
    )
    print(f"[{i}X{j}] Classification Report For Voting Classifier (UNSEEN Test):")
    print(report_VoteU)

    precisionTest = precision_score(TestLabels, predicted_classes_VoteU, average='macro')
    recallTest = recall_score(TestLabels, predicted_classes_VoteU, average='macro')
    f1Test = f1_score(TestLabels, predicted_classes_VoteU, average='macro')
    accTest = accuracy_score(TestLabels, predicted_classes_VoteU)

    # Training (full)
    predicted_classes_VoteTR = voting_clf.predict(X_train_Main)
    report_VoteTR = classification_report(
        y_train_Main,
        predicted_classes_VoteTR,
        target_names=LABEL_NAMES
    )
    print(f"[{i}X{j}] Classification Report For Voting Classifier (Training):")
    print(report_VoteTR)

    precisionTrain = precision_score(y_train_Main, predicted_classes_VoteTR, average='macro')
    recallTrain = recall_score(y_train_Main, predicted_classes_VoteTR, average='macro')
    f1Train = f1_score(y_train_Main, predicted_classes_VoteTR, average='macro')
    accTrain = accuracy_score(y_train_Main, predicted_classes_VoteTR)

    # ================== REPORTS TO FILES ==================
    with open(f"Reports/Nested_Reports/Validation_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot :\n{report_Vote}\n")

    with open(f"Reports/Nested_Reports/Test_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot :\n{report_VoteU}\n")

    with open(f"Reports/Nested_Reports/Training_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot :\n{report_VoteTR}\n")

    with open(f"Reports/Nested_Reports/Conf_Validation_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot:\n{report_Vote}\n")
        cm_Vot_val = confusion_matrix(y_val_Main, predicted_classes_Vote)
        outfile.write(f"Confusion Matrix Vot Validation:\n{cm_Vot_val}\n")

    with open(f"Reports/Nested_Reports/Conf_Test_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot:\n{report_VoteU}\n")
        cm_Vot_test = confusion_matrix(TestLabels, predicted_classes_VoteU)
        outfile.write(f"Confusion Matrix Vot Test:\n{cm_Vot_test}\n")

    with open(f"Reports/Nested_Reports/Conf_Training_{f_NR}_{PC_NAME}_data.txt", "a") as outfile:
        outfile.write(f"Nested: {i}X{j} : \nVot:\n{report_VoteTR}\n")
        cm_Vot_train = confusion_matrix(y_train_Main, predicted_classes_VoteTR)
        outfile.write(f"Confusion Matrix Vot Training:\n{cm_Vot_train}\n")

    # ================== CSV WRITE IMMEDIATELY (NEW) ==================
    nested_key = f"{i}X{j}"
    row_base = {
        "PC_NAME": PC_NAME,
        "nested_config": nested_key,
        "gpu_id": gpu_id,
        "outer_folds": i,
        "inner_folds": j
    }

    append_one_row_csv_locked(csv_val_path, {
        **row_base,
        "precision_macro": precisionVal,
        "recall_macro": recallVal,
        "f1_macro": f1Val,
        "accuracy": accVal
    }, csv_lock)

    append_one_row_csv_locked(csv_test_path, {
        **row_base,
        "precision_macro": precisionTest,
        "recall_macro": recallTest,
        "f1_macro": f1Test,
        "accuracy": accTest
    }, csv_lock)

    append_one_row_csv_locked(csv_train_path, {
        **row_base,
        "precision_macro": precisionTrain,
        "recall_macro": recallTrain,
        "f1_macro": f1Train,
        "accuracy": accTrain
    }, csv_lock)

    print(f"[{nested_key}] CSV appended (Val/Test/Train)")

    # Return everything needed for aggregation (kept)
    return {
        "kFoldKey": nested_key,
        "precisionVal": precisionVal,
        "recallVal": recallVal,
        "f1Val": f1Val,
        "accVal": accVal,
        "precisionTest": precisionTest,
        "recallTest": recallTest,
        "f1Test": f1Test,
        "accTest": accTest,
        "precisionTrain": precisionTrain,
        "recallTrain": recallTrain,
        "f1Train": f1Train,
        "accTrain": accTrain
    }


# ================== MAIN ==================
def main():
    # Ensure folders exist
    os.makedirs("./TrainedModels", exist_ok=True)
    os.makedirs("Reports/Nested_Reports", exist_ok=True)
    os.makedirs(pathEx, exist_ok=True)

    # CSV output paths (NEW)
    csv_val_path = os.path.join(pathEx, f"VoteVal{PC_NAME}.csv")
    csv_test_path = os.path.join(pathEx, f"VoteTest{PC_NAME}.csv")
    csv_train_path = os.path.join(pathEx, f"VoteTrain{PC_NAME}.csv")

    # ----- DATA LOADING -----
    TrainingData, TrainingLabels, TestData, TestLabels = rd.Read_All_Data()

    print(len(TrainingData))
    print(len(TrainingLabels))
    print(len(TestData))
    print(len(TestLabels))

    TrainingData = np.array(TrainingData)
    TrainingLabels = np.array(TrainingLabels)
    TestData = np.array(TestData)
    TestLabels = np.array(TestLabels)

    print("Train Atr len", TrainingData.shape[1])
    print("Test Atr len", TestData.shape[1])

    X_df = pd.DataFrame(TrainingData, columns=MODEL_FEATURES)
    TestDF = pd.DataFrame(TestData, columns=MODEL_FEATURES)

    count_labels(TrainingLabels, "TrainingLabels")
    count_labels(TestLabels, "TestLabels")

    X_train_Main, X_val_Main, y_train_Main, y_val_Main = train_test_split(
        X_df, TrainingLabels, test_size=0.2, random_state=42
    )

    # ----- BUILD LIST OF (i, j, gpu_id) TASKS -----
    configs = []
    for i in range(2, CV):      # outer folds
        for j in range(2, CV):  # inner folds
            configs.append((i, j))

    tasks = []
    for idx, (i, j) in enumerate(configs):
        gpu_id = GPU_IDS[idx % len(GPU_IDS)]
        tasks.append((i, j, gpu_id))

    # Shared lock for safe CSV append across processes (NEW)
    csv_lock = multiprocessing.Manager().Lock()

    # ----- RUN TASKS IN PARALLEL (ONE PROCESS PER GPU) -----
    n_jobs = min(len(GPU_IDS), len(tasks))
    results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(run_nested_for_config)(
            i, j, gpu_id,
            X_train_Main, y_train_Main,
            X_val_Main, y_val_Main,
            TestDF, TestLabels,
            csv_lock,
            csv_val_path, csv_test_path, csv_train_path
        )
        for (i, j, gpu_id) in tasks
    )

    # ----- (Optional) old Excel aggregation removed on purpose -----
    # You asked: CSV, not at end.
    # We keep 'results' in memory only so nothing else breaks.

    print("DONE. Rows were appended to:")
    print(" -", csv_val_path)
    print(" -", csv_test_path)
    print(" -", csv_train_path)


if __name__ == "__main__":
    main()
