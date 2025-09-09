import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats.mstats import trimmed_var

# Load your dataset
df = pd.read_csv("SCFP2019.csv")

# Function to get high variance features
def get_high_var_features(trimmed=True, return_feat_names=True):
    if trimmed:
        top_five = df.apply(trimmed_var).sort_values().tail(5)
    else:
        top_five = df.var().sort_values().tail(5)

    if return_feat_names:
        return top_five.index.to_list()
    return top_five

# Function to build KMeans model and return metrics
def get_model_metrics(trimmed=True, k=2, return_metrics=False):
    features = get_high_var_features(trimmed=trimmed, return_feat_names=True)
    X = df[features]

    model = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=k, random_state=42)
    )
    model.fit(X)

    if return_metrics:
        inertia = model.named_steps["kmeans"].inertia_
        ss = silhouette_score(X, model.named_steps["kmeans"].labels_)
        return {"inertia": round(inertia), "Silhouette": round(ss, 3)}
    return model

# Initialize Dash app
app = Dash(__name__)
server = app.server  # required for Plotly Cloud

# Layout
app.layout = html.Div(
    [
        html.H1("Survey of Consumer Finances"),

        html.H2("High Variance Features"),
        dcc.Graph(id="Bar-chart"),
        dcc.RadioItems(
            options=[
                {"label": "Trimmed", "value": True},
                {"label": "Not Trimmed", "value": False},
            ],
            value=True,
            id="trim-button",
        ),

        html.H2("K-means Clustering"),
        html.H3("Number of Clusters (k)"),
        dcc.Slider(min=2, max=12, step=1, value=2, id="k-slider"),
        html.Div(id="metrics"),
        dcc.Graph(id="pca-scatter"),
    ]
)

# Callback: Bar chart
@app.callback(
    Output("Bar-chart", "figure"),
    Input("trim-button", "value")
)
def serve_bar_chart(trimmed=True):
    variances = get_high_var_features(trimmed=trimmed, return_feat_names=False)
    fig = px.bar(
        x=variances,
        y=variances.index,
        orientation="h"
    )
    fig.update_layout(xaxis_title="Variance", yaxis_title="Features")
    return fig

# Callback: Metrics
@app.callback(
    Output("metrics", "children"),
    Input("trim-button", "value"),
    Input("k-slider", "value")
)
def serve_metrics(trimmed=True, k=2):
    metrics = get_model_metrics(trimmed=trimmed, k=k, return_metrics=True)
    return [
        html.H3(f"Inertia: {metrics['inertia']}"),
        html.H3(f"Silhouette Score: {metrics['Silhouette']}"),
    ]

# Callback: PCA scatter
@app.callback(
    Output("pca-scatter", "figure"),
    Input("trim-button", "value"),
    Input("k-slider", "value")
)
def serve_scatter_plot(trimmed=True, k=2):
    features = get_high_var_features(trimmed=trimmed, return_feat_names=True)
    X = df[features]

    transformer = PCA(n_components=2, random_state=42)
    X_t = transformer.fit_transform(X)
    X_pca = pd.DataFrame(X_t, columns=["PC1", "PC2"])

    model = get_model_metrics(trimmed=trimmed, k=k, return_metrics=False)
    X_pca["labels"] = model.named_steps["kmeans"].labels_.astype(str)

    fig = px.scatter(
        data_frame=X_pca,
        x="PC1",
        y="PC2",
        color="labels",
        title="PCA Representation of Clusters"
    )
    fig.update_layout(xaxis_title="PC1", yaxis_title="PC2")
    return fig
