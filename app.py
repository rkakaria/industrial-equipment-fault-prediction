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
        v_x = float(v_x)
        v_y = float(v_y)
        v_z = float(v_z)
        al = float(al)
        temp = float(temp)
        values = [v_x, v_y, v_z, al, temp]
    except (TypeError, ValueError):
        raise gr.Error("Please enter a number in every field.")
    
    if v_x < 0 or v_x > 1.3 or math.isnan(v_x):
        raise gr.Error("Please enter a value for Vibration - X within range.")
    elif v_y < 0 or v_y > 1.3 or math.isnan(v_y):
        raise gr.Error("Please enter a value for Vibration - Y within range.")
    elif v_z < 0 or v_z > 1.3 or math.isnan(v_z):
        raise gr.Error("Please enter a value for Vibration - Z within range.")
    elif al < 10 or al > 110 or math.isnan(al):
        raise gr.Error("Please enter a value for Acoustic Level within range.")
    elif temp < 50 or temp > 110 or math.isnan(temp):
        raise gr.Error("Please enter a value for Temperature within range.")

    x = pd.DataFrame([values], columns = columns)
    result = str(model.predict(x))[2:-2]

    if result == "Normal":
        return f"<h1 style = 'text-align: center;'>Machine Status: <span style='color: #10b981;'>{result}</span></h1>"
    else:
        return f"<h1 style = 'text-align: center;'>Machine Status: <span style='color: #f52727;'>{result}</span></h1>"

# resets status to "undetermined"
def reset_status():
    return gr.Markdown("<h1 style = 'text-align: center;'>Machine Status: Undetermined</h1>")

# adds each new run to the history variable and calls build_figure
def visualizer(v_x, v_y, v_z, al, temp, history, status):
    status = str(status)[80:-12]
    vals = [float(v) for v in (v_x, v_y, v_z, al, temp)]
    vals.append(status)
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
    fig, _ = visualizer("", "", "", "", "", history)
    return fig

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
            history = gr.BrowserState([])
            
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
        outputs = status,
        api_name = "predict",
    ).success(
        fn = visualizer,
        inputs = [x, y, z, acoustic, temp, history, status],
        outputs = [plot, history],
        api_name = "visualize"
    )
            
demo.launch(theme = gr.themes.Ocean(), css=".gradio-container {background-color: #E9F6F6}")