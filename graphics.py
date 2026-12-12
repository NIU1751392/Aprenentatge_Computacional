import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as ticker
from sklearn.metrics import ndcg_score
import seaborn as sns


def plot_rankings(y_test, prediccions):
    
    # 1. Filtrem les dades perquè només agafin el Top 100 real (<= 100)
    # Comprovem si y_test és una sèrie de pandas o un array de numpy
    mask = y_test <= 1000
    y_test_filtered = y_test[mask]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 2. Netegem les prediccions i apliquem el mateix filtre a cadascuna
    prediccions_neteades = {}
    for name, y_pred in prediccions.items():
        arr = np.array(y_pred)
        # Netegem (enters >= 1) i apliquem la màscara del Top 100
        arr_net = np.clip(arr, 1, None).round().astype(int)
        prediccions_neteades[name] = arr_net[mask]

    for ax, (name, y_pred) in zip(axes, prediccions_neteades.items()):

        # Dibuixem els punts filtrats
        ax.scatter(y_test_filtered, y_pred, alpha=0.6, s=20)

        # Línia de predicció perfecta adaptada al rang 1-100
        ax.plot(
            [0.5, 1000.5],
            [0.5, 1000.5],
            'r--',
            label="Predicció perfecta"
        )

        ax.set_title(f"{name}")
        ax.set_xlabel("Ranking real")
        ax.set_ylabel("Ranking predit")

        # Posem els límits del gràfic del 0.5 al 100.5
        ax.set_xlim(0.5, 1000.5)
        ax.set_ylim(0.5, 1000.5)

        #ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
        #ax.yaxis.set_major_locator(ticker.MultipleLocator(1))

        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle("Ranking real vs. ranking predit")
    plt.tight_layout()
    plt.show()


def plot_metrics_by_percentage(results):

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (model_name, model_results) in zip(axes, results.items()):

        if not model_results:
            continue

        porcentajes = sorted(model_results.keys())

        metricas = model_results[porcentajes[0]].keys()

        for metrica in metricas:

            valores = [
                model_results[p][metrica]
                for p in porcentajes
            ]

            ax.plot(
                porcentajes,
                valores,
                marker='o',
                linewidth=2,
                label=metrica
            )

        ax.set_title(model_name)
        ax.set_xlabel("Porcentaje de entrenamiento (%)")
        ax.set_ylabel("Valor de la métrica")

        ax.set_xticks(porcentajes)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Comparación del rendimiento según el porcentaje de entrenamiento",
                 fontsize=14)

    plt.tight_layout()
    plt.show()


def plot_segments_metrics(results_df):

    # Orden de los segmentos
    segment_order = ["Top 100", "101-300", "301-600", "601+"]

    # Métricas que queremos representar
    metrics = ["Spearman", "Kendall", "NDCG", "MAE"]

    # Modelos disponibles
    models = results_df["Model"].unique()

    # Crear una figura con 4 gráficas (2 filas x 2 columnas)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    axes = axes.flatten()

    for ax, metric in zip(axes, metrics):

        for model in models:

            data = results_df[
                results_df["Model"] == model
            ].copy()

            # Mantener el orden correcto de los segmentos
            data["Segment"] = pd.Categorical(
                data["Segment"],
                categories=segment_order,
                ordered=True
            )

            data = data.sort_values("Segment")

            ax.plot(
                data["Segment"],
                data[metric],
                marker="o",
                linewidth=2,
                label=model
            )

        ax.set_title(metric)
        ax.set_xlabel("Segmento del ranking")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(
        "Comparación de modelos por segmentos del ranking",
        fontsize=15
    )

    plt.tight_layout()

    # Guardar las cuatro gráficas en una sola imagen
    plt.savefig(
        "ranking_segments_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()