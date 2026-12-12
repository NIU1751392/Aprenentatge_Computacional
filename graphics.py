import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as ticker
from sklearn.metrics import ndcg_score
import seaborn as sns

paleta_colors = {
    "principal": "#4B472D",    # Oliva oscuro
    "secundario": "#C5BE9E",   # Beige arena
    "terciario": "#716C4E",    # Oliva medio
    "neutro": "#A7A9AC",       # Gris claro
    "texto": "#333126",        # Marrón carbón
    "fondo": "#FFFFFF",        # Blanco

    # Colores adicionales
    "oliva_claro": "#969078",
    "arena_claro": "#E5E0D1"
}
def configurar_grafico(ax):
    ax.set_facecolor(paleta_colors["fondo"])

    # Color de los ejes y bordes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color(paleta_colors["neutro"])
    ax.spines["bottom"].set_color(paleta_colors["neutro"])

    # Color del texto
    ax.tick_params(colors=paleta_colors["texto"])
    ax.xaxis.label.set_color(paleta_colors["texto"])
    ax.yaxis.label.set_color(paleta_colors["texto"])
    ax.title.set_color(paleta_colors["principal"])

    # Cuadrícula discreta
    ax.grid(
        True,
        color=paleta_colors["neutro"],
        alpha=0.25,
        linestyle="--"
    )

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

    for i, (ax, (name, y_pred)) in enumerate(
        zip(axes, prediccions_neteades.items())
    ):

        ax.scatter(
            y_test_filtered,
            y_pred,
            color=paleta_colors["terciario"],
            alpha=0.65,
            s=22,
            edgecolors="none"
        )

        ax.plot(
            [0.5, 1000.5],
            [0.5, 1000.5],
            linestyle="--",
            color=paleta_colors["secundario"],
            linewidth=2,
            label="Predicción perfecta"
        )

        ax.set_title(name)
        ax.set_xlabel("Ranking real")
        ax.set_ylabel("Ranking predicho")

        ax.set_xlim(0.5, 1000.5)
        ax.set_ylim(0.5, 1000.5)

        configurar_grafico(ax)

        ax.legend()

    plt.suptitle("Ranking real vs. ranking predit")
    plt.tight_layout()
    plt.show()


colors = [
    paleta_colors["principal"],
    paleta_colors["terciario"],
    paleta_colors["secundario"],
    paleta_colors["oliva_claro"]
]

def plot_metrics_by_percentage(results):

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, (model_name, model_results) in zip(axes, results.items()):

        if not model_results:
            continue

        porcentajes = sorted(model_results.keys())

        metricas = model_results[porcentajes[0]].keys()

        for i, metrica in enumerate(metricas):

            valores = [
                model_results[p][metrica]
                for p in porcentajes
            ]

            ax.plot(
                porcentajes,
                valores,
                marker="o",
                markersize=6,
                linewidth=2,
                color=colors[i % len(colors)],
                label=metrica
            )

        ax.set_title(model_name)
        ax.set_xlabel("Porcentaje de entrenamiento (%)")
        ax.set_ylabel("Valor de la métrica")

        ax.set_xticks(porcentajes)
        ax.grid(True, alpha=0.3)

        configurar_grafico(ax)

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
            markersize=6,
            linewidth=2,
            color=colors[list(models).index(model)],
            label=model
)

        ax.set_title(metric)
        ax.set_xlabel("Segmento del ranking")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        configurar_grafico(ax)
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