import gradio as gr
import pandas as pd
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# define boundaries for each variable
INPUTS = [
    ("Vibration - X", 0, 1.3),
    ("Vibration - Y", 0, 1.3),
    ("Vibration - Z", 0, 1.3),
    ("Acoustic Level", 10, 110),
    ("Temperature", 50, 110),
]

# prevents re-opening the model every time this file is reloaded
if gr.NO_RELOAD:
    with open('./model/model.sav', 'rb') as f: 
        model = pickle.load(f)
    columns = ['Vibration_X', 'Vibration_Y', 'Vibration_Z', 'Acoustic_Level', 'Temperature']

# processes inputs, runs the model, and returns predicted machine condition
def fault_predictor(v_x, v_y, v_z, al, temp):
    values, invalid = [], []
    for (name, low, high), val in zip(INPUTS, (v_x, v_y, v_z, al, temp)):
        try:
            v = float(val)
        except (TypeError, ValueError):
            invalid.append(name)
            continue
        if not low <= v <= high:
            invalid.append(name)
            continue
        values.append(v)

    if invalid:
        if len(invalid) <= 2:
            msg = " and ".join(invalid)
        else:
            msg = ", ".join(invalid[:-1]) + ", and " + invalid[-1]
        raise gr.Error(f"Please enter a numeric value for {msg} within range.")
    
    x = pd.DataFrame([values], columns = columns)
    result = str(model.predict(x)[0])

    color = "#10b981" if result == "Normal" else "#f52727"

    html = f"<h1 style='text-align: center;'>Machine Status: <span style='color: {color};'>{result}</span></h1>"
    
    return html, result

# resets status to "undetermined"
def reset_status():
    return gr.Markdown("<h1 style = 'text-align: center;'>Machine Status: Undetermined</h1>")

# adds each new run to the history variable and calls build_figure
def visualizer(v_x, v_y, v_z, al, temp, history, last_label):
    vals = [float(v) for v in (v_x, v_y, v_z, al, temp)]
    vals.append(last_label)
    history = history + [vals]
    return build_figure(history), history

# creates charts
def build_figure(history):
    parameters = ["X Vibration<br>(Normalized)", "Y Vibration<br>(Normalized)", "Z Vibration<br>(Normalized)", "Acoustic Level<br>(dB)", "Temperature<br>(ºC)"]
    status_dict = {"Normal":"N", "Bearing Fault":"BF", "Imbalance":"I", "Overheating":"OH"}

    fig = make_subplots(rows = 5, cols = 1, shared_xaxes = True, vertical_spacing = 0.01)
    runs = list(range(1, len(history) + 1))

    for i, name in enumerate(parameters, start = 1):
        fig.add_trace(
            go.Scatter(
                x = runs,
                y = [row[i - 1] for row in history],
                mode = "lines+markers+text",
                name = name,
                showlegend = False,
                text = [status_dict.get(row[-1], str(row[-1])) for row in history],
                cliponaxis=False
            ),
            row = i,
            col = 1,
        )
        fig.update_yaxes(title_text = name, row = i, col = 1)

    fig.update_traces(textposition = 'top center')
    fig.update_xaxes(title_text = "Run Number", row = len(parameters), col = 1)

    if len(runs) <= 20:
        fig.update_xaxes(dtick = 1)

    fig.update_yaxes(tickformat = ".2f")

    fig.update_layout(
        hoverlabel_namelength=-1,
        autosize = True,
        height = 800,
        margin = dict(l = 60, r = 20, t = 20, b = 50),
        hovermode = "x unified",
        template = "plotly_white",
    )

    fig.add_annotation(
        align = "left",
        showarrow = False,
        x = 1,
        xref = "paper",
        # xanchor = "right",
        y = 2.1,
        yref = "y",
        bgcolor = "white",
        bordercolor = "black",
        text = "N: Normal<br>BF: Bearing Fault<br>I: Imbalance<br>OH: Overheating"
    )
    
    return fig

# reloads the charts each time the visualize tab is opened to prevent formatting issues
def render_history(history):
    return build_figure(history)

# UI design
with gr.Blocks() as demo:
    history = gr.BrowserState([])

    title = gr.Markdown("<h1 style = 'text-align: center; font-size: 30px'>Rotating Industrial Equipment Fault Prediction</h1>")

    with gr.Tabs():
        with gr.Tab("Predict") as predict_tab:
            status = gr.Markdown("<h1 style = 'text-align: center;'>Machine Status: Undetermined</h1>")

            with gr.Row():
                with gr.Column():
                    submit_instructions = gr.Markdown("##### To assess your equipment's condition, enter the following values and press submit:")

                    # units are extrapolated
                    x = gr.Textbox(label = 'Vibration - X (Normalized)', info = 'Between 0 - 1.3') 
                    y = gr.Textbox(label = 'Vibration - Y (Normalized)', info = 'Between 0 - 1.3') 
                    z = gr.Textbox(label = 'Vibration - Z (Normalized)', info = 'Between 0 - 1.3') 
                    acoustic = gr.Textbox(label = 'Acoustic Level - dB', info = 'Between 10 - 110') 
                    temp = gr.Textbox(label = 'Temperature - ºC', info = 'Between 50 - 110') 
                
                with gr.Column():
                    example_instructions = gr.Markdown("##### Or, pre-populate an example by clicking a row of values:")
                    with gr.Accordion("Show/hide examples"):
                        examples = gr.Examples(examples = "examples", inputs = [x, y, z, acoustic, temp], examples_per_page = 9)
            
            with gr.Row():
                gr.Column()
                submit = gr.Button("Submit", variant="primary", scale = 0, min_width = 200)
                clear = gr.ClearButton([x, y, z, acoustic, temp], scale = 0, min_width = 200)
                gr.Column()

                clear.click(
                    fn = reset_status,
                    inputs = [],
                    outputs = status,
                    api_name = "reset"
                )
            
        with gr.Tab("Visualize") as visualize_tab:
            last_label = gr.State("")
            
            with gr.Column():
                with gr.Row():
                    gr.Markdown("# Your Machine History")

                    download = gr.Button("Download .csv", variant = "primary", scale = 0, min_width = 250)

                    download.click(
                        fn = None,
                        inputs = history,
                        outputs = None,
                        js = r"""
                        (history) => {
                            const header = ['Vibration_X_Normalized', 'Vibration_Y_Normalized', 'Vibration_Z_Normalized', 'Acoustic_Level_dB', 'Temperature_C', 'Status'];
                            const esc = (v) => '"' + String(v).replace(/"/g, '""') + '"';
                            const rows = (history || []).map(row => row.map(esc).join(','));
                            const csv = [header.join(','), ...rows].join('\n');

                            const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
                            const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
                            const url = URL.createObjectURL(blob);

                            const a = document.createElement('a');
                            a.href = url;
                            a.download = 'runs_' + stamp + '.csv';
                            document.body.appendChild(a);
                            a.click();
                            a.remove();
                            URL.revokeObjectURL(url);
                        }
                        """,
                    )
                
                plot = gr.Plot()
    
            visualize_tab.select(fn=lambda: None, outputs=plot).then(fn = render_history, inputs = history, outputs = plot)
    
    submit.click(
        fn = fault_predictor,
        inputs = [x, y, z, acoustic, temp],
        outputs = [status, last_label],
        api_name = "predict",
        show_progress="hidden"
    ).success(
        fn = visualizer,
        inputs = [x, y, z, acoustic, temp, history, last_label],
        outputs = [plot, history],
        api_name = "visualize"
    )

demo.launch(theme = gr.themes.Ocean(), css=".gradio-container {background-color: #E9F6F6}")