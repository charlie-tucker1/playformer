
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)

warnings.filterwarnings("ignore")

LABEL_NAMES = {0: "pass", 1: "run", 2: "punt", 3: "field_goal"}

def prepare_splits(train_df, val_df, test_df):
    def _extract(df):
        df = df.copy()

        # Derived features
        df["is_fourth_down"] = (df["down_idx"] == 3).astype(np.float32)
        df["fourth_and_long"] = ((df["down_idx"] == 3) & (df["yards_to_go_norm"] > 0.17)).astype(np.float32)
        df["deep_in_own_territory"] = (df["yard_line_norm"] > 0.6).astype(np.float32)
        df["punt_situation"] = (
            (df["down_idx"] == 3) & (df["yard_line_norm"] > 0.4) & (df["yards_to_go_norm"] > 0.1)
        ).astype(np.float32)
        df["fg_situation"] = (
            (df["down_idx"] >= 2) & (df["yard_line_norm"] < 0.35)
        ).astype(np.float32)

        feature_cols = [
            "down_idx",
            "yards_to_go_norm",
            "yard_line_norm",
            "score_diff_norm",
            "half_seconds_norm",
            "game_seconds_norm",
            "timeouts_pos_norm",
            "timeouts_def_norm",
            "wp",
            "season_progress",
            "shotgun",
            "no_huddle_idx",
            "prev_play_type",
            "prev_yards_norm",
            "prev_success",
            "play_num_norm",
            "drive_pass_ratio",
            "cum_drive_yards_norm",
            "n_rb_norm",
            "n_te_norm",
            "n_wr_norm",
            "defenders_in_box_norm",

            "is_fourth_down",
            "fourth_and_long",
            "deep_in_own_territory",
            "punt_situation",
            "fg_situation",
        ]

        X = df[feature_cols].fillna(0).astype(np.float32)
        y = df["label"].values.astype(np.int64)
        return X, y, feature_cols

    X_train, y_train, feature_cols = _extract(train_df)
    X_val,   y_val,   _            = _extract(val_df)
    X_test,  y_test,  _            = _extract(test_df)

    print(f"Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols


PARAM_GRID = {
    "max_depth":        [6, 8, 10, 12],
    "min_samples_leaf": [25, 50, 100],
    "criterion":        ["gini", "entropy"],
    "class_weight": [
        "balanced",
        {0: 1, 1: 1, 2: 4, 3: 2},
        {0: 1, 1: 1, 2: 6, 3: 2},
        {0: 1, 1: 1, 2: 8, 3: 2},
    ],
}


def tune_tree(X_train, y_train):
    base = DecisionTreeClassifier(random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(
        base, PARAM_GRID,
        scoring="f1_macro",
        cv=cv, n_jobs=-1, verbose=1,
    )
    gs.fit(X_train, y_train)
    print(f"Best params:  {gs.best_params_}")
    print(f"CV F1-macro:  {gs.best_score_:.4f}")
    return gs.best_estimator_


def evaluate(model, X, y, split_name="Test"):
    preds = model.predict(X)
    acc = accuracy_score(y, preds)
    print(f"\n── {split_name} results ──────────────────────────")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(
        y, preds,
        target_names=[LABEL_NAMES[i] for i in sorted(LABEL_NAMES)],
        digits=4,
    ))
    return preds


def plot_confusion_matrix(y_true, y_pred):
    labels = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion matrix (test)")
    plt.tight_layout()
    plt.savefig("confusion_matrix_v2.png", dpi=150)
    plt.show()


def plot_tree_viz(model, feature_cols, max_depth=3):
    class_names = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]
    fig, ax = plt.subplots(figsize=(22, 10))
    plot_tree(
        model,
        max_depth=max_depth,
        feature_names=feature_cols,
        class_names=class_names,
        filled=True,
        rounded=True,
        proportion=True,
        impurity=False,
        precision=2,
        fontsize=10,
        ax=ax,
    )
    ax.set_title(f"Decision tree (top {max_depth} levels)", fontsize=14)
    plt.tight_layout()
    plt.savefig("tree_structure_v2.png", dpi=200, bbox_inches="tight")
    plt.savefig("tree_structure_v2.svg", bbox_inches="tight")
    plt.show()


def plot_feature_importance(model, feature_cols, top_n=15):
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=True).tail(top_n)
    fig, ax = plt.subplots(figsize=(7, 5))
    importances.plot.barh(ax=ax, color="#4A90D9")
    ax.set_xlabel("Gini importance")
    ax.set_title(f"Top {top_n} feature importances")
    plt.tight_layout()
    plt.savefig("feature_importance_v2.png", dpi=150)
    plt.show()


def main():
    from dataset import build_datasets
    print("=" * 55)
    print("NFL Play-Type Decision Tree Classifier v2")
    print("=" * 55)

    _, _, _, train_df, val_df, test_df = build_datasets()
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = prepare_splits(
        train_df, val_df, test_df
    )

    print("\nRunning grid search...")
    model = tune_tree(X_train, y_train)

    evaluate(model, X_val,  y_val,  split_name="Validation")
    evaluate(model, X_test, y_test, split_name="Test")

    plot_confusion_matrix(y_test, model.predict(X_test))
    plot_feature_importance(model, feature_cols)
    plot_tree_viz(model, feature_cols)

    tree_text = export_text(model, feature_names=feature_cols, max_depth=3)
    print("\nTop of tree:\n")
    print(tree_text)

    return model

model = main()
