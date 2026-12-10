import gradio as gr
import pandas as pd
import pickle
import sklearn
import datetime
import math
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# prevents re-opening the model every time this file is reloaded
if gr.NO_RELOAD:
    model = pickle.load(open('./model/model.sav', 'rb'))
    columns = ['Vibration_X', 'Vibration_Y', 'Vibration_Z', 'Acoustic_Level', 'Temperature']

# processes inputs, runs the model, and returns predicted machine condition
def fault_predictor(v_x, v_y, v_z, al, temp):
    try:
        x_name = "Vibration - X"
        y_name = "Vibration - Y"
        z_name = "Vibration - Z"
        al_name = "Acoustic Level"
        temp_name = "Temperature"
        params = []

        try:
            v_x = float(v_x)
            if not 0 <= v_x <= 1.3:
                params.append(x_name)
        except (TypeError, ValueError):
            params.append(x_name)
        try:
            v_y = float(v_y)
            if not 0 <= (v_y) <= 1.3:
                params.append(y_name)
        except (TypeError, ValueError):
            params.append(y_name)
        try:
            v_z = float(v_z)
            if not 0 <= (v_z) <= 1.3:
                params.append(z_name)
        except (TypeError, ValueError):
            params.append(z_name)
        try:
            al = float(al)
            if not 10 <= (al) <= 110:
                params.append(al_name)
        except (TypeError, ValueError):
            params.append(al_name)
        try:
            temp = float(temp)
            if not 50 < (temp) <= 110:
                params.append(temp_name)
        except (TypeError, ValueError):
            params.append(temp_name)
        
        if params:         
            raise ValueError()

        values = [v_x, v_y, v_z, al, temp]
    except ValueError:
        params = list(dict.fromkeys(params))

        vals = params[0]

        if len(params) > 1:
            params[-1] = "and " + params[-1]
            vals = " ".join(params)
        if len(params) > 2:
            vals = ", ".join(params)
        raise gr.Error("Please enter a numeric value for " + vals + " within range.") 
    
    x = pd.DataFrame([values], columns = columns)
    result = model.predict(x)[0]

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
                text = [row[-1] for row in history],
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
    return fig

# reloads the charts each time the visualize tab is opened to prevent formatting issues
def render_history(history):
    return build_figure(history)

# exports history as a CSV
def export_history(history):
    display_columns = ['Vibration_X_Normalized', 'Vibration_Y_Normalized', 'Vibration_Z_Normalized', 'Acoustic_Level_dB', 'Temperature_C', 'Status']

    try:
        df = pd.DataFrame(history)
        df.columns = display_columns
    except ValueError:
        df = pd.DataFrame(columns = display_columns)

    title = "runs" + "_" + str(datetime.datetime.now()) + ".csv"
    df.to_csv(title)
    gr.Info("History downloaded to active directory.")

    return

# UI design
with gr.Blocks() as demo:
    history = gr.BrowserState([], storage_key = "machine_history", secret = "pick-any-fixed-string")

    fn = fault_predictor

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
                    download = gr.DownloadButton(label = "Download .csv", variant = "primary", scale = 0, min_width = 250)
                    download.click(fn = export_history, inputs = history)
                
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