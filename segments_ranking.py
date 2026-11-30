import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import spearmanr, kendalltau
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, ndcg_score

# Reutilizamos vuestros archivos
from data import load_data
from preprocessing import prepare_data

# Modelos
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor


# Carregar i preparar les dades
df = load_data()

# Filtrar 2015
df = df[df["year"] == 2015].copy()

X, y = prepare_data(df)
y = pd.to_numeric(y)

# DEFINIM ELS SEGMENT
bins = [0, 100, 300, 600, np.inf]
labels = [
    "Top 100",
    "101-300",
    "301-600",
    "601+"
]

segments = pd.cut(
    y,
    bins=bins,
    labels=labels,
    include_lowest=True
)


# DIVIDIR TRAIN I TEST
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=segments
)

print("\nDistribució dels segments en TEST:")

test_segments = pd.cut(
    y_test,
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(test_segments.value_counts().sort_index())


# DEFINIR ELS MODELS

models = {
    "Linear Regression": LinearRegression(),

    "KNN": KNeighborsRegressor(),

    "Random Forest": RandomForestRegressor(
        random_state=42
    )
}


# ENTRENAR I PREDIR

predictions = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    print(f"{name}: entrenament complet")


# AVALUAR ELS MODELS PER SEGMENTS

results = []

for model_name, y_pred in predictions.items():

    results_df = pd.DataFrame({
        "real": y_test.to_numpy(),
        "predicted": y_pred
    })

    results_df["segment"] = pd.cut(
        results_df["real"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    for segment in labels:

        segment_data = results_df[
            results_df["segment"] == segment
        ]

        real = segment_data["real"]
        predicted = segment_data["predicted"]

        if len(real) < 2:
            continue

        mae = mean_absolute_error(
            real,
            predicted
        )

        spearman = spearmanr(
            real,
            predicted
        ).statistic

        kendall = kendalltau(
            real,
            predicted
        ).statistic

        results.append({
            "Model": model_name,
            "Segment": segment,
            "N": len(real),
            "MAE": mae,
            "Spearman": spearman,
            "Kendall": kendall
        })


# Desar resultats
results_df = pd.DataFrame(results)

print("\nRESULTADOS POR SEGMENTO:")
print(results_df.to_string(index=False))



# CALCULAR I GRAFICAR NDCG PER SEGMENT

def plot_NDCG_segments(y_test, predictions, max_rank):

    y_test = np.asarray(y_test).ravel()

    relevance = 1 - (
        (y_test - 1) / (max_rank - 1)
    )

    groups = {
        "Top 100": (1, 100),
        "101-300": (101, 300),
        "301-600": (301, 600),
        "601+": (601, np.inf)
    }

    results = []

    for name, y_pred in predictions.items():

        y_pred = np.asarray(y_pred).ravel()

        for group_name, (lower, upper) in groups.items():

            mask = (
                (y_test >= lower) &
                (y_test <= upper)
            )

            relevance_group = relevance[mask]
            predictions_group = y_pred[mask]

            if len(relevance_group) < 2:
                score = np.nan

            else:
                score = ndcg_score(
                    [relevance_group],
                    [-predictions_group]
                )

            results.append({
                "Model": name,
                "Segment": group_name,
                "NDCG": score
            })

    df_results = pd.DataFrame(results)

    plt.figure(figsize=(10, 5))

    sns.lineplot(
        data=df_results,
        x="Segment",
        y="NDCG",
        hue="Model",
        marker="o",
        markersize=8,
        linewidth=2.5
    )

    plt.title("NDCG across university ranking segments")
    plt.xlabel("Ranking segment")
    plt.ylabel("NDCG")

    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)

    plt.legend(title="Model")
    plt.tight_layout()
    plt.show()

    return df_results


# Executar NDCG
max_rank = df["world_rank"].max()

ndcg_results = plot_NDCG_segments(
    y_test,
    predictions,
    max_rank
)

print("\nNDCG RESULTS:")
print(ndcg_results.to_string(index=False))


# GRAFICAR LAS METRIQUES

def plot_segment_metrics(results_df):

    metrics = [
        ("MAE", "MAE by ranking segment", "MAE (lower is better)"),
        ("Spearman", "Spearman by ranking segment", "Spearman"),
        ("Kendall", "Kendall by ranking segment", "Kendall")
    ]

    for metric, title, ylabel in metrics:

        plt.figure(figsize=(10, 5))

        sns.lineplot(
            data=results_df,
            x="Segment",
            y=metric,
            hue="Model",
            marker="o",
            markersize=8,
            linewidth=2.5
        )

        plt.title(title)
        plt.xlabel("Ranking segment")
        plt.ylabel(ylabel)

        plt.grid(alpha=0.3)
        plt.legend(title="Model")
        plt.tight_layout()
        plt.show()


# Executar grafiques
plot_segment_metrics(results_df)
