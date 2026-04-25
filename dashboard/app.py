import json
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc


df = pd.read_csv("data/health_data.csv")
clf = joblib.load("models/risk_classifier.pkl")
reg = joblib.load("models/risk_regressor.pkl")
with open("models/model_metadata.json") as f:
    meta = json.load(f)

FEATURES = meta["features"]
LABEL_MAP = {0: "Low", 1: "Medium", 2: "High"}
RISK_COLORS = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}
PALETTE = ["#6366f1", "#06b6d4", "#f59e0b", "#ef4444", "#22c55e", "#a78bfa"]


app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="PulseIQ · Health Analytics",
    suppress_callback_exceptions=True
)


def risk_badge(category):
    color = RISK_COLORS.get(category, "#6366f1")
    return html.Span(category, style={
        "background": color, "color": "#fff", "borderRadius": "6px",
        "padding": "2px 12px", "fontWeight": "700", "fontSize": "0.85rem"
    })

def stat_card(title, value, sub="", color="#6366f1"):
    return dbc.Card([
        dbc.CardBody([
            html.P(title, style={"color": "#94a3b8", "fontSize": "0.78rem",
                                 "marginBottom": "4px", "textTransform": "uppercase",
                                 "letterSpacing": "1px"}),
            html.H3(value, style={"color": color, "marginBottom": "2px", "fontWeight": "800"}),
            html.P(sub, style={"color": "#64748b", "fontSize": "0.75rem", "marginBottom": "0"}),
        ])
    ], style={"background": "#1e293b", "border": "1px solid #334155", "borderRadius": "12px"})


def fig_risk_donut():
    counts = df["risk_category"].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values,
        hole=0.6, marker_colors=[RISK_COLORS[l] for l in counts.index],
        textinfo="label+percent", hovertemplate="<b>%{label}</b><br>%{value} patients<extra></extra>"
    ))
    fig.update_layout(**dark_layout("Risk Distribution", height=300))
    return fig

def fig_age_risk():
    fig = px.box(df, x="risk_category", y="age", color="risk_category",
                 color_discrete_map=RISK_COLORS,
                 category_orders={"risk_category": ["Low", "Medium", "High"]})
    fig.update_layout(**dark_layout("Age by Risk Category", height=300))
    return fig

def fig_feature_importance():
    fi = meta["feature_importances"]
    labels = [k.replace("_", " ").title() for k in fi.keys()]
    vals = list(fi.values())
    fig = go.Figure(go.Bar(
        x=vals[::-1], y=labels[::-1], orientation="h",
        marker=dict(color=vals[::-1], colorscale="Viridis"),
        hovertemplate="<b>%{y}</b>: %{x:.4f}<extra></extra>"
    ))
    fig.update_layout(**dark_layout("Feature Importance", height=360))
    return fig

def fig_bmi_glucose():
    sample = df.sample(800, random_state=1)
    fig = px.scatter(sample, x="bmi", y="glucose", color="risk_category",
                     size="risk_score", opacity=0.7,
                     color_discrete_map=RISK_COLORS,
                     hover_data=["age", "systolic_bp"],
                     labels={"bmi": "BMI", "glucose": "Glucose (mg/dL)"})
    fig.update_layout(**dark_layout("BMI vs Glucose", height=340))
    return fig

def fig_correlation():
    num_cols = ["age","bmi","systolic_bp","diastolic_bp","heart_rate",
                "glucose","cholesterol","risk_score"]
    corr = df[num_cols].corr().round(2)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale="RdBu_r", zmid=0,
        text=corr.values.round(2), texttemplate="%{text}",
        hovertemplate="<b>%{x} × %{y}</b><br>r = %{z:.2f}<extra></extra>"
    ))
    fig.update_layout(**dark_layout("Correlation Matrix", height=380))
    return fig

def fig_risk_score_hist():
    fig = px.histogram(df, x="risk_score", nbins=40, color="risk_category",
                       color_discrete_map=RISK_COLORS, barmode="overlay", opacity=0.8)
    fig.update_layout(**dark_layout("Risk Score Distribution", height=300))
    return fig

def dark_layout(title="", height=320):
    return dict(
        title=dict(text=title, font=dict(color="#e2e8f0", size=14)),
        height=height,
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font=dict(color="#94a3b8", size=11),
        xaxis=dict(gridcolor="#1e293b", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#1e293b", zerolinecolor="#334155"),
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        showlegend=True
    )


HEADER = html.Div([
    html.Div([
        html.Span("⚡", style={"fontSize": "2rem"}),
        html.Div([
            html.H1("PulseIQ", style={"margin": "0", "fontSize": "1.8rem",
                                       "fontWeight": "900", "color": "#e2e8f0",
                                       "letterSpacing": "-1px"}),
            html.P("Health Analytics & Risk Prediction Platform",
                   style={"margin": "0", "color": "#64748b", "fontSize": "0.8rem"})
        ])
    ], style={"display": "flex", "alignItems": "center", "gap": "12px"}),
    html.Div([
        html.Span("🟢", style={"fontSize": "0.6rem"}),
        html.Span(f" {len(df):,} Patients  •  93.9% Accuracy  •  AUC 0.986",
                  style={"color": "#64748b", "fontSize": "0.78rem"})
    ])
], style={
    "background": "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)",
    "borderBottom": "1px solid #334155",
    "padding": "16px 24px",
    "display": "flex", "justifyContent": "space-between", "alignItems": "center"
})

TABS = dbc.Tabs([
    dbc.Tab(label="📊 Overview", tab_id="overview"),
    dbc.Tab(label="🔬 Analytics", tab_id="analytics"),
    dbc.Tab(label="🤖 Predict Risk", tab_id="predict"),
    dbc.Tab(label="📋 Patient Data", tab_id="data"),
], id="tabs", active_tab="overview",
   style={"background": "#0f172a", "borderBottom": "1px solid #334155", "padding": "0 24px"})


def overview_layout():
    low  = (df["risk_category"] == "Low").sum()
    med  = (df["risk_category"] == "Medium").sum()
    high = (df["risk_category"] == "High").sum()

    return html.Div([
        dbc.Row([
            dbc.Col(stat_card("Total Patients", f"{len(df):,}", "In dataset", "#6366f1"), md=3),
            dbc.Col(stat_card("Low Risk", f"{low:,}", f"{low/len(df):.1%} of patients", "#22c55e"), md=3),
            dbc.Col(stat_card("Medium Risk", f"{med:,}", f"{med/len(df):.1%} of patients", "#f59e0b"), md=3),
            dbc.Col(stat_card("High Risk", f"{high:,}", f"{high/len(df):.1%} of patients", "#ef4444"), md=3),
        ], className="mb-4"),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_risk_donut(), config={"displayModeBar": False}), md=4),
            dbc.Col(dcc.Graph(figure=fig_age_risk(), config={"displayModeBar": False}), md=4),
            dbc.Col(dcc.Graph(figure=fig_risk_score_hist(), config={"displayModeBar": False}), md=4),
        ], className="mb-4"),
        dbc.Row([
            dbc.Col([
                dbc.Card([dbc.CardBody([
                    html.H6("Model Performance", style={"color": "#94a3b8", "fontSize": "0.78rem",
                                                         "textTransform": "uppercase", "letterSpacing": "1px"}),
                    html.Div([
                        html.Div([
                            html.Span("Classifier Accuracy", style={"color": "#94a3b8"}),
                            html.Span(f"{meta['classifier_metrics']['accuracy']:.2%}",
                                      style={"color": "#6366f1", "fontWeight": "700"})
                        ], style={"display": "flex", "justifyContent": "space-between", "padding": "6px 0",
                                  "borderBottom": "1px solid #334155"}),
                        html.Div([
                            html.Span("AUC-ROC Score", style={"color": "#94a3b8"}),
                            html.Span(f"{meta['classifier_metrics']['auc_roc']:.4f}",
                                      style={"color": "#06b6d4", "fontWeight": "700"})
                        ], style={"display": "flex", "justifyContent": "space-between", "padding": "6px 0",
                                  "borderBottom": "1px solid #334155"}),
                        html.Div([
                            html.Span("Regressor R²", style={"color": "#94a3b8"}),
                            html.Span(f"{meta['regressor_metrics']['r2']:.4f}",
                                      style={"color": "#22c55e", "fontWeight": "700"})
                        ], style={"display": "flex", "justifyContent": "space-between", "padding": "6px 0",
                                  "borderBottom": "1px solid #334155"}),
                        html.Div([
                            html.Span("Mean Abs. Error", style={"color": "#94a3b8"}),
                            html.Span(f"{meta['regressor_metrics']['mae']:.2f}",
                                      style={"color": "#f59e0b", "fontWeight": "700"})
                        ], style={"display": "flex", "justifyContent": "space-between", "padding": "6px 0"}),
                    ])
                ])], style={"background": "#1e293b", "border": "1px solid #334155", "borderRadius": "12px", "height": "100%"})
            ], md=4),
            dbc.Col(dcc.Graph(figure=fig_feature_importance(), config={"displayModeBar": False}), md=8),
        ])
    ], style={"padding": "24px"})


def analytics_layout():
    return html.Div([
        dbc.Row([
            dbc.Col(dcc.Graph(figure=fig_bmi_glucose(), config={"displayModeBar": False}), md=6),
            dbc.Col(dcc.Graph(figure=fig_correlation(), config={"displayModeBar": False}), md=6),
        ], className="mb-4"),
        dbc.Row([
            dbc.Col([
                html.Label("X Axis", style={"color": "#94a3b8", "fontSize": "0.8rem"}),
                dcc.Dropdown(
                    id="scatter-x",
                    options=[{"label": c.replace("_"," ").title(), "value": c}
                              for c in ["age","bmi","systolic_bp","glucose","cholesterol","heart_rate","sleep_hours","stress_level"]],
                    value="age", clearable=False,
                    style={"background": "#1e293b", "color": "#fff"}
                )
            ], md=3),
            dbc.Col([
                html.Label("Y Axis", style={"color": "#94a3b8", "fontSize": "0.8rem"}),
                dcc.Dropdown(
                    id="scatter-y",
                    options=[{"label": c.replace("_"," ").title(), "value": c}
                              for c in ["bmi","systolic_bp","glucose","cholesterol","heart_rate","sleep_hours","stress_level","risk_score"]],
                    value="risk_score", clearable=False,
                    style={"background": "#1e293b"}
                )
            ], md=3),
            dbc.Col([
                html.Label("Color", style={"color": "#94a3b8", "fontSize": "0.8rem"}),
                dcc.Dropdown(
                    id="scatter-color",
                    options=[{"label": "Risk Category", "value": "risk_category"},
                              {"label": "Gender", "value": "gender"},
                              {"label": "Smoking", "value": "smoking"}],
                    value="risk_category", clearable=False,
                    style={"background": "#1e293b"}
                )
            ], md=3),
        ], className="mb-3"),
        dbc.Row([dbc.Col(dcc.Graph(id="custom-scatter", config={"displayModeBar": False}), md=12)])
    ], style={"padding": "24px"})


def predict_layout():
    slider = lambda id, label, mn, mx, val, step=1: html.Div([
        html.Div([
            html.Label(label, style={"color": "#94a3b8", "fontSize": "0.8rem"}),
            html.Span(id=f"val-{id}", style={"color": "#6366f1", "fontWeight": "700", "fontSize": "0.85rem"})
        ], style={"display": "flex", "justifyContent": "space-between"}),
        dcc.Slider(id=id, min=mn, max=mx, value=val, step=step,
                   tooltip={"always_visible": False},
                   marks=None,
                   className="mb-3")
    ])

    return html.Div([
        dbc.Row([
            dbc.Col([
                dbc.Card([dbc.CardBody([
                    html.H5("Patient Parameters", style={"color": "#e2e8f0", "marginBottom": "20px"}),
                    slider("age", "Age", 18, 90, 45),
                    slider("bmi", "BMI", 15, 50, 26, 0.1),
                    slider("systolic-bp", "Systolic BP", 80, 200, 120),
                    slider("diastolic-bp", "Diastolic BP", 50, 130, 80),
                    slider("heart-rate", "Heart Rate", 45, 130, 75),
                    slider("glucose", "Glucose (mg/dL)", 60, 300, 95, 0.5),
                    slider("cholesterol", "Cholesterol (mg/dL)", 100, 400, 200),
                    slider("exercise", "Exercise hrs/week", 0, 20, 3, 0.5),
                    slider("sleep", "Sleep Hours", 3, 12, 7, 0.5),
                    slider("stress", "Stress Level (1–10)", 1, 10, 5),
                    html.Div([
                        dbc.Row([
                            dbc.Col([
                                html.Label("Smoking", style={"color": "#94a3b8", "fontSize": "0.8rem"}),
                                dcc.RadioItems(id="smoking",
                                    options=[{"label": " No", "value": 0}, {"label": " Yes", "value": 1}],
                                    value=0, inline=True, inputStyle={"marginRight": "4px"},
                                    style={"color": "#e2e8f0"})
                            ], md=6),
                            dbc.Col([
                                html.Label("Family History", style={"color": "#94a3b8", "fontSize": "0.8rem"}),
                                dcc.RadioItems(id="family-history",
                                    options=[{"label": " No", "value": 0}, {"label": " Yes", "value": 1}],
                                    value=0, inline=True, inputStyle={"marginRight": "4px"},
                                    style={"color": "#e2e8f0"})
                            ], md=6),
                        ])
                    ], style={"marginBottom": "20px"}),
                    dbc.Button("Predict Risk", id="predict-btn", color="primary", size="lg",
                               style={"width": "100%", "background": "#6366f1", "border": "none",
                                      "borderRadius": "8px", "fontWeight": "700"})
                ])], style={"background": "#1e293b", "border": "1px solid #334155", "borderRadius": "12px"})
            ], md=5),
            dbc.Col([
                html.Div(id="prediction-output", children=[
                    html.Div([
                        html.Div("🔮", style={"fontSize": "4rem", "marginBottom": "16px"}),
                        html.P("Adjust parameters and click Predict Risk",
                               style={"color": "#475569", "fontSize": "1.1rem"})
                    ], style={"textAlign": "center", "padding": "80px 40px"})
                ])
            ], md=7)
        ])
    ], style={"padding": "24px"})


def data_layout():
    sample = df.head(200).copy()
    cols = ["patient_id","age","gender","bmi","systolic_bp","glucose",
            "cholesterol","smoking","risk_score","risk_category"]
    return html.Div([
        html.P(f"Showing first 200 of {len(df):,} patients",
               style={"color": "#64748b", "fontSize": "0.8rem", "marginBottom": "12px"}),
        html.Div([
            html.Table([
                html.Thead(html.Tr([
                    html.Th(c.replace("_"," ").upper(),
                            style={"color": "#64748b", "fontSize": "0.7rem", "padding": "8px 12px",
                                   "borderBottom": "1px solid #334155", "textAlign": "left",
                                   "whiteSpace": "nowrap"})
                    for c in cols
                ])),
                html.Tbody([
                    html.Tr([
                        html.Td(
                            risk_badge(str(row[c])) if c == "risk_category"
                            else html.Span(str(round(row[c], 1)) if isinstance(row[c], float) else str(row[c])),
                            style={"padding": "7px 12px", "fontSize": "0.8rem",
                                   "borderBottom": "1px solid #1e293b", "color": "#94a3b8"}
                        )
                        for c in cols
                    ], style={"background": "#0f172a" if i % 2 == 0 else "#1e293b"})
                    for i, (_, row) in enumerate(sample.iterrows())
                ])
            ], style={"width": "100%", "borderCollapse": "collapse"})
        ], style={"overflowX": "auto", "overflowY": "auto", "maxHeight": "600px",
                  "border": "1px solid #334155", "borderRadius": "12px"})
    ], style={"padding": "24px"})


app.layout = html.Div([
    HEADER, TABS,
    html.Div(id="tab-content")
], style={"background": "#0f172a", "minHeight": "100vh", "fontFamily": "'Segoe UI', sans-serif"})


@app.callback(Output("tab-content", "children"), Input("tabs", "active_tab"))
def render_tab(tab):
    if tab == "overview":   return overview_layout()
    if tab == "analytics":  return analytics_layout()
    if tab == "predict":    return predict_layout()
    if tab == "data":       return data_layout()

@app.callback(
    Output("custom-scatter", "figure"),
    [Input("scatter-x", "value"), Input("scatter-y", "value"), Input("scatter-color", "value")]
)
def update_scatter(x, y, color):
    sample = df.sample(600, random_state=42)
    color_map = RISK_COLORS if color == "risk_category" else {}
    fig = px.scatter(sample, x=x, y=y, color=color,
                     color_discrete_map=color_map, opacity=0.7,
                     labels={x: x.replace("_"," ").title(), y: y.replace("_"," ").title()})
    fig.update_layout(**dark_layout(f"{x.replace('_',' ').title()} vs {y.replace('_',' ').title()}", height=380))
    return fig


for sid in ["age","bmi","systolic-bp","diastolic-bp","heart-rate","glucose","cholesterol","exercise","sleep","stress"]:
    @app.callback(Output(f"val-{sid}", "children"), Input(sid, "value"), prevent_initial_call=False)
    def show_val(val, _sid=sid):
        return str(val)

@app.callback(
    Output("prediction-output", "children"),
    Input("predict-btn", "n_clicks"),
    [State("age","value"), State("bmi","value"),
     State("systolic-bp","value"), State("diastolic-bp","value"),
     State("heart-rate","value"), State("glucose","value"),
     State("cholesterol","value"), State("smoking","value"),
     State("exercise","value"), State("sleep","value"),
     State("stress","value"), State("family-history","value")],
    prevent_initial_call=True
)
def predict(n, age, bmi, sbp, dbp, hr, gluc, chol, smoke, ex, sleep, stress, fam):
    X = np.array([[age, bmi, sbp, dbp, hr, gluc, chol, smoke, ex, sleep, stress, fam]])
    cat_idx = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    score = float(reg.predict(X)[0])
    category = LABEL_MAP[cat_idx]
    color = RISK_COLORS[category]

    proba_bars = []
    for i, (lab, p) in enumerate(zip(["Low","Medium","High"], proba)):
        proba_bars.append(html.Div([
            html.Div([
                html.Span(lab, style={"color": "#94a3b8", "fontSize":"0.8rem", "width":"60px","display":"inline-block"}),
                html.Div(style={
                    "display":"inline-block","height":"10px","borderRadius":"5px",
                    "width": f"{p*100:.0f}%","background": RISK_COLORS[lab],"marginLeft":"8px","verticalAlign":"middle"
                }),
                html.Span(f"{p:.2%}", style={"color":RISK_COLORS[lab],"fontSize":"0.8rem","marginLeft":"8px"})
            ], style={"marginBottom":"8px"})
        ]))

    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": "/100", "font": {"color": color, "size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#475569"},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#1e293b",
            "steps": [
                {"range": [0, 33], "color": "#14532d"},
                {"range": [33, 66], "color": "#713f12"},
                {"range": [66, 100], "color": "#7f1d1d"},
            ],
            "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.75, "value": score}
        }
    ))
    gauge.update_layout(
        paper_bgcolor="#0f172a", font=dict(color="#e2e8f0"),
        height=220, margin=dict(l=20, r=20, t=20, b=10)
    )

    tips = {
        "Low": ["✅ Keep up your healthy habits", "🏃 Regular exercise is great — keep it up!", "🥗 Maintain balanced nutrition"],
        "Medium": ["⚠️ Consider reducing processed food intake", "🧘 Stress management techniques recommended", "💊 Schedule a routine health checkup"],
        "High": ["🚨 Consult a physician immediately", "🩺 Detailed cardiovascular screening advised", "🚭 Smoking cessation is critical" if smoke else "💉 Blood sugar monitoring essential"]
    }

    return dbc.Card([dbc.CardBody([
        html.H5("Prediction Result", style={"color": "#e2e8f0", "marginBottom": "16px"}),
        html.Div([
            html.Span("Risk Category: ", style={"color": "#94a3b8"}),
            risk_badge(category)
        ], style={"marginBottom": "16px"}),
        dcc.Graph(figure=gauge, config={"displayModeBar": False}),
        html.H6("Class Probabilities", style={"color": "#94a3b8", "fontSize": "0.78rem",
                                               "textTransform": "uppercase", "marginBottom": "8px"}),
        *proba_bars,
        html.Hr(style={"borderColor": "#334155"}),
        html.H6("Recommendations", style={"color": "#94a3b8", "fontSize": "0.78rem",
                                            "textTransform": "uppercase", "marginBottom": "8px"}),
        html.Ul([html.Li(t, style={"color": "#e2e8f0", "fontSize": "0.85rem", "marginBottom": "4px"})
                 for t in tips[category]])
    ])], style={"background": "#1e293b", "border": f"1px solid {color}", "borderRadius": "12px"})

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  ⚡ PulseIQ — Health Analytics Dashboard")
    print("  🌐 http://127.0.0.1:8050")
    print("="*50 + "\n")
    app.run(debug=True, port=8050)