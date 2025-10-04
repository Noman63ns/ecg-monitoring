import base64
import io
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import neurokit2 as nk

# --- App setup ---
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)
server = app.server

# --- MODIFIED CIRCLE STYLE (Smaller Height/Size) ---
CIRCLE_STYLE = {
    "width": "100px",  # Reduced width
    "height": "100px",  # Reduced height
    "borderRadius": "50px",
    "display": "flex",
    "flexDirection": "column",
    "alignItems": "center",
    "justifyContent": "center",
    "margin": "5px",  # Reduced margin
    "boxShadow": "0 2px 4px rgba(0,0,0,0.15)",
    "textAlign": "center"
}

# --- Circle Color Map (NEW) ---
COLOR_MAP = {
    "RR": "#4CAF50",  # Green (Success)
    "PP": "#2196F3",  # Blue (Primary)
    "QRS": "#FF9800",  # Orange (Warning)
    "TT": "#9E9E9E",  # Grey (Neutral)
    "HR": "#E91E63",  # Pink (Accent)
}


# --- Helpers ---
def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def circle_indicator(label, value, unit="s"):
    color = COLOR_MAP.get(label, "#f8f9fa")

    style = CIRCLE_STYLE.copy()
    style["backgroundColor"] = color
    style["color"] = "white" if color in ["#4CAF50", "#2196F3",
                                          "#E91E63"] else "black"  # Adjust text color for contrast

    if value is None or (isinstance(value, float) and np.isnan(value)):
        val_text, unit_text = "—", ""
    else:
        if unit == "s":
            val_text = f"{value:.3f}"
        elif unit == "ms":
            val_text = f"{value * 1000:.0f}"
        elif unit == "bpm":
            val_text = f"{value:.1f}"
        else:
            val_text = str(value)
        unit_text = unit

    # Reduced font size for smaller circle
    return html.Div([
        html.Div(label, style={"fontSize": "11px", "opacity": 0.8, "fontWeight": "bold"}),
        html.Div(val_text, style={"fontSize": "18px", "fontWeight": "600"}),  # Reduced size
        html.Div(unit_text, style={"fontSize": "10px", "opacity": 0.7}),  # Reduced size
    ], style=style)


# --- Layout ---
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H3("ECG monitoring Dashboard "), width=8),
        dbc.Col(html.Div(id="upload-status"), width=4, style={"textAlign": "right"})
    ], className="my-2"),

    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Upload ECG CSV"),
                    dcc.Upload(
                        id="upload-data",
                        children=html.Div(["Drag and Drop or ", html.A("Select File")]),
                        style={"width": "100%", "height": "50px", "lineHeight": "50px",  # Reduced upload height
                               "borderWidth": "1px", "borderStyle": "dashed", "borderRadius": "5px",
                               "textAlign": "center"},
                        multiple=False
                    ),
                    html.Br(),
                    html.Label("Select ECG column", style={'fontSize': '14px'}),
                    dcc.Dropdown(id="col-dropdown", options=[], placeholder="Upload CSV to populate"),
                    html.Div(id="selected-col-text", className="mt-2", style={'fontSize': '12px'}),
                    html.Br(),
                    html.Label("Sampling Frequency (Hz)", style={'fontSize': '14px'}),
                    dbc.Input(id="sfreq-input", type="number", placeholder="Enter sampling frequency", size="sm"),
                    dbc.Button("Enter", id="sfreq-button", color="primary", className="mt-2", size="sm"),
                    html.Div(id="sfreq-text", className="mt-2", style={'fontSize': '12px'})
                ], style={'padding': '10px'})  # Reduced card padding
            ])
        ], width=7),

        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("Intervals & Heart Rate",
                            style={"textAlign": "center", "marginBottom": "5px", "fontSize": "16px"}),
                    dbc.Row([
                        dbc.Col(html.Div(id="rr-indicator"), width=6),
                        dbc.Col(html.Div(id="pp-indicator"), width=6)
                    ], justify="center", className="g-0"),  # g-0 reduces gutter (spacing)
                    dbc.Row([
                        dbc.Col(html.Div(id="qrs-indicator"), width=6),
                        dbc.Col(html.Div(id="tt-indicator"), width=6)
                    ], justify="center", className="g-0"),
                    dbc.Row([
                        dbc.Col(html.Div(id="hr-indicator"), width=6)
                    ], justify="center", className="g-0")
                ], style={'padding': '10px'})
            ])
        ], width=5)
    ], className="mb-3"),  # mb-3 adds spacing below the top row

    # Plots section (Plots will be smaller due to adjusted figsize in the callback)
    dbc.Row([
        dbc.Col(html.Div(id="raw-ecg-plot"), width=6, className="mb-2"),
        dbc.Col(html.Div(id="clean-ecg-plot"), width=6, className="mb-2")
    ]),
    dbc.Row([
        dbc.Col(html.Div(id="delineated-plot"), width=6),
        dbc.Col(html.Div(id="hr-plot"), width=6)
    ]),

    dcc.Store(id="stored-data"),
    dcc.Store(id="stored-sfreq")
], fluid=True, style={'padding': '5px'})  # Reduced container padding


# --- Callbacks ---
@app.callback(
    [Output("upload-status", "children"),
     Output("stored-data", "data"),
     Output("col-dropdown", "options")],
    Input("upload-data", "contents"),
    State("upload-data", "filename")
)
def upload_csv(contents, filename):
    if contents is None:
        return "", None, []
    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    df = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
    options = [{"label": col, "value": col} for col in df.columns]
    return f"CSV '{filename}' uploaded successfully!", df.to_dict("records"), options


@app.callback(
    Output("selected-col-text", "children"),
    Input("col-dropdown", "value")
)
def select_column(col):
    if not col:
        return ""
    return f"Selected column: {col}"


@app.callback(
    [Output("sfreq-text", "children"),
     Output("stored-sfreq", "data")],
    Input("sfreq-button", "n_clicks"),
    State("sfreq-input", "value")
)
def set_sfreq(n, sfreq):
    if not n:
        return "", None
    if not sfreq or sfreq <= 0:
        return "Please enter a valid sampling frequency (>0)", None
    return f"Sampling freq: {sfreq} Hz", sfreq


@app.callback(
    [Output("raw-ecg-plot", "children"),
     Output("clean-ecg-plot", "children"),
     Output("delineated-plot", "children"),
     Output("hr-plot", "children"),
     Output("rr-indicator", "children"),
     Output("pp-indicator", "children"),
     Output("qrs-indicator", "children"),
     Output("tt-indicator", "children"),
     Output("hr-indicator", "children")],
    Input("stored-data", "data"),
    Input("col-dropdown", "value"),
    Input("stored-sfreq", "data")
)
def update_plots(data, column, sfreq):
    # Initialize all outputs to empty/None
    if data is None or column is None or sfreq is None:
        return [""] * 9

    df = pd.DataFrame(data)
    ecg_signal = pd.to_numeric(df[column].values, errors="coerce")
    n_samples = min(len(ecg_signal), int(sfreq * 10))  # first 10 seconds
    ecg_signal = ecg_signal[:n_samples]
    t = np.arange(len(ecg_signal)) / sfreq

    # Initialize interval values and rpeaks
    mean_rr, mean_hr = None, None
    mean_pp_interval, mean_qrs_duration, mean_tt_interval = None, None, None
    rpeaks = []

    # --- Raw ECG Plot ---
    # MODIFIED figsize for smaller plots
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t, ecg_signal)
    ax.set_title("Raw ECG (first 10s)", fontsize=10)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude", fontsize=8)
    ax.tick_params(axis='both', which='major', labelsize=7)
    raw_img = html.Img(src="data:image/png;base64," + fig_to_base64(fig), style={"width": "100%"})

    # --- Clean ECG Plot ---
    clean = nk.ecg_clean(ecg_signal, sampling_rate=sfreq)
    # MODIFIED figsize for smaller plots
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t, clean)
    ax.set_title("Cleaned ECG", fontsize=10)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Amplitude", fontsize=8)
    ax.tick_params(axis='both', which='major', labelsize=7)
    clean_img = html.Img(src="data:image/png;base64," + fig_to_base64(fig), style={"width": "100%"})

    # --- R-peaks + Delineation (DWT) ---
    try:
        # 1. R-peaks detection
        peaks, info = nk.ecg_peaks(clean, sampling_rate=sfreq)
        rpeaks = info["ECG_R_Peaks"]

        # 2. Delineation
        _, waves_dwt = nk.ecg_delineate(clean, rpeaks, sampling_rate=sfreq, method="dwt", show=False)

        # 3. Delineation Plot (FIXED for list/int comparison error and NaN handling)
        # MODIFIED figsize for smaller plots
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(t, clean, label="Clean ECG")

        peak_map = {
            'ECG_P_Peaks': ('magenta', 'P'),
            'ECG_Q_Peaks': ('blue', 'Q'),
            'ECG_R_Peaks': ('red', 'R'),
            'ECG_S_Peaks': ('cyan', 'S'),
            'ECG_T_Peaks': ('green', 'T')
        }

        for key, (color, label) in peak_map.items():
            if key in waves_dwt:
                # Explicitly convert to NumPy array of integers and remove NaNs
                idxs = np.array(waves_dwt[key])
                idxs = idxs[~np.isnan(idxs)].astype(int)

                # Filter indices to ensure they are within the clean signal length
                if len(idxs) > 0:
                    idxs = idxs[idxs < len(clean)]

                if len(idxs) > 0:
                    t_idxs = idxs / sfreq
                    amplitudes = clean[idxs]

                    ax.scatter(t_idxs, amplitudes, color=color, label=f'{label} Peak', zorder=5,
                               s=20)  # s=20 for smaller dots

        ax.set_title("ECG Delineation (PQRST) - First 10s", fontsize=10)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Amplitude", fontsize=8)
        ax.tick_params(axis='both', which='major', labelsize=7)
        ax.legend(loc='upper right', fontsize=6)  # Smaller legend
        deline_img = html.Img(src="data:image/png;base64," + fig_to_base64(fig), style={"width": "100%"})

        # 4. Interval Calculations

        # RR and HR
        if len(rpeaks) > 1:
            rr_samples = np.diff(rpeaks)
            mean_rr = np.mean(rr_samples / sfreq)
            mean_hr = 60.0 / mean_rr if mean_rr else None

        # PP Interval (P-peak to P-peak)
        if 'ECG_P_Peaks' in waves_dwt:
            p_peaks = np.array(waves_dwt['ECG_P_Peaks'], dtype=int)
            if len(p_peaks) > 1:
                pp_diff_samples = np.diff(p_peaks)
                mean_pp_interval = np.mean(pp_diff_samples) / sfreq

        # QRS Duration (Approximation: S-peak index - Q-peak index)
        if 'ECG_Q_Peaks' in waves_dwt and 'ECG_S_Peaks' in waves_dwt and len(rpeaks) > 1:
            q_peaks = np.array(waves_dwt['ECG_Q_Peaks'], dtype=int)
            s_peaks = np.array(waves_dwt['ECG_S_Peaks'], dtype=int)

            min_len = min(len(q_peaks), len(s_peaks))
            if min_len > 0:
                qrs_durations = (s_peaks[:min_len] - q_peaks[:min_len])
                qrs_durations = qrs_durations[qrs_durations > 0]

                if len(qrs_durations) > 0:
                    mean_qrs_duration = np.mean(qrs_durations) / sfreq

        # TT Interval (T-peak to T-peak)
        if 'ECG_T_Peaks' in waves_dwt:
            t_peaks = np.array(waves_dwt['ECG_T_Peaks'], dtype=int)
            if len(t_peaks) > 1:
                tt_diff_samples = np.diff(t_peaks)
                mean_tt_interval = np.mean(tt_diff_samples) / sfreq


    except Exception as e:
        print(f"Delineate error: {e}")
        deline_img = html.Div(f"Delineation Error: {e}. Check data integrity or sampling frequency.",
                              style={'color': 'red', 'padding': '20px'})
        rpeaks, mean_rr, mean_hr, mean_pp_interval, mean_qrs_duration, mean_tt_interval = [], None, None, None, None, None

    # --- Heart Rate Plot ---
    if len(rpeaks) > 1:
        rr_samples = np.diff(rpeaks)
        hr_values = 60 / (rr_samples / sfreq)

        hr_times = rpeaks[:-1] / sfreq
        # MODIFIED figsize for smaller plots
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(hr_times, hr_values, "-o", markersize=3)
        ax.set_title("Instantaneous HR", fontsize=10)
        ax.set_ylabel("BPM", fontsize=8)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(axis='both', which='major', labelsize=7)
        hr_img = html.Img(src="data:image/png;base64," + fig_to_base64(fig), style={"width": "100%"})
    else:
        hr_img = html.Div("Insufficient R-peaks for HR calculation.")
        mean_hr = None

    # --- Indicators (Using NEW color map and style) ---
    rr_circle = circle_indicator("RR", mean_rr, "s")
    pp_circle = circle_indicator("PP", mean_pp_interval, "s")
    qrs_circle = circle_indicator("QRS", mean_qrs_duration, "ms")
    tt_circle = circle_indicator("TT", mean_tt_interval, "s")
    hr_circle = circle_indicator("HR", mean_hr, "bpm")

    return raw_img, clean_img, deline_img, hr_img, rr_circle, pp_circle, qrs_circle, tt_circle, hr_circle


if __name__ == "__main__":
    app.run(debug=True)