import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.ticker as ticker
from sklearn.metrics import ndcg_score
import seaborn as sns

paleta_colors = {
    "principal": "#526B35",       # Verde oliva intenso
    "secundario": "#789447",      # Verde hoja
    "terciario": "#A3B18A",       # Verde salvia
    "arena": "#D4C5A3",           # Beige arena
    "contraste": "#C47755",       # Terracota
    "mostaza": "#C5A34E",         # Mostaza
    "texto": "#33352B",           # Carbón
    "fondo": "#FAFAF6"            # Blanco cálido
}

def configurar_grafico(ax):
    ax.set_facecolor(paleta_colors["fondo"])

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#C8C8BC")
    ax.spines["bottom"].set_color("#C8C8BC")

    ax.tick_params(colors=paleta_colors["texto"])

    ax.xaxis.label.set_color(paleta_colors["texto"])
    ax.yaxis.label.set_color(paleta_colors["texto"])
    ax.title.set_color(paleta_colors["principal"])

    ax.grid(
        True,
        color="#B8BBAE",
        alpha=0.35,
        linestyle="--",
        linewidth=0.8
    )

def plot_rankings(y_test, prediccions):
    
    # 1. Filtrem les dades perquè només agafin el Top 100 real (<= 100)
    # Comprovem si y_test és una sèrie de pandas o un array de numpy
    mask = y_test <= 100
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
            color=paleta_colors["principal"],
            alpha=0.75,
            s=25,
            edgecolors="none"
        )

        ax.plot(
            [0, 100.5],
            [0, 100.5],
            linestyle="--",
            color=paleta_colors["contraste"],
            linewidth=2.5,
            label="Predicción perfecta"
        )

        ax.set_title(name)
        ax.set_xlabel("Ranking real")
        ax.set_ylabel("Ranking predit")

        ax.set_xlim(0, 100.5)
        ax.set_ylim(0, 110.5)

        configurar_grafico(ax)

        ax.legend()

    plt.suptitle("TOP 100:Ranking real vs. predit")
    plt.tight_layout()
    plt.show()


colors = [
    paleta_colors["principal"],
    paleta_colors["contraste"],
    paleta_colors["mostaza"],
    paleta_colors["secundario"]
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
        ax.set_xlabel("Percentatge d'entrenament (%)")
        ax.set_ylabel("Valor de la mètrica")
        ax.set_xlim(5, 105)
        ax.set_ylim(0.8, 1.01)

        ax.set_xticks(porcentajes)
        ax.grid(True, alpha=0.3)

        configurar_grafico(ax)

        ax.legend()
        

    fig.suptitle("Comparació del rendiment segons el percentatge d'entrenament",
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
        ax.set_xlabel("Segment del ranking")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        configurar_grafico(ax)
        ax.legend()

    fig.suptitle(
        "Comparació de models per segments del ranking",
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


def plot_importance(resultats_importancia):

    indicadores = list(
        next(iter(resultats_importancia.values()))["Indicador"]
    )

    modelos = list(resultats_importancia.keys())

    x = np.arange(len(indicadores))
    ancho = 0.25

    fig, ax = plt.subplots(figsize=(12, 7))

    # Mateixos colors que la resta de grafics
    colores_modelos = [
        paleta_colors["principal"],
        paleta_colors["mostaza"],
        paleta_colors["contraste"]
    ]

    for i, modelo in enumerate(modelos):

        tabla = resultats_importancia[modelo]

        # Mateix ordre d'indicadors per a tots els models
        tabla = tabla.set_index("Indicador").loc[indicadores]

        ax.barh(
            x + (i - 1) * ancho,
            tabla["Importancia"],
            height=ancho,
            xerr=tabla["Desviacion"],
            capsize=3,
            label=modelo,
            color=colores_modelos[i % len(colores_modelos)]
        )

    # Línia vertical al zero
    ax.axvline(
        0,
        color=paleta_colors["texto"],
        linewidth=1
    )

    ax.set_yticks(x)
    ax.set_yticklabels(indicadores)

    ax.set_xlabel("Augment de l'error MAE en desordenar l'indicador")
    ax.set_ylabel("Indicadors")

    ax.set_title("Importància dels indicadors segons el model")

    configurar_grafico(ax)

    ax.legend(title="Models")

    plt.tight_layout()
    plt.show()

