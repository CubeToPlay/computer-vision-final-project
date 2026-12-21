import gradio as gr
import plotly.graph_objects as go
import numpy as np
import shutil
from pathlib import Path
from datetime import datetime
import time
import pandas as pd
import model_util

css = """
.centered-md, .centered-md * {
    text-align: center;
    display: flex;
    justify-content: center;
    align-items: center;
}

.loading-dots::after {
    content: '';
    animation: dots 1.5s steps(4, end) infinite;
    display: inline-block;
    width: 1.5em;
    text-align: left;
}

@keyframes dots {
    0%, 20% { content: ''; }
    40% { content: '.'; }
    60% { content: '..'; }
    80%, 100% { content: '...'; }
}

#full-html {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}
#full-html > div,
#full-html .prose,
#full-html .full-box {
    flex: 1 1 auto;
    height: 100%;
    display: flex;
    flex-direction: column;
}

#score_text, #score_text * {
    font-size: 1rem;
    font-weight: 700;
}
"""

SAVE_ROOT = model_util.ROOT / "evals"


def load_frame_scores(csv_path):
    if not csv_path.is_file():
        return None
    df = pd.read_csv(csv_path)
    num = df.select_dtypes("number")
    if num.empty:
        return None
    col = next((c for c in num.columns if "total" in c.lower()), num.columns[-1])
    return pd.DataFrame({"frame": range(len(df)), "score": df[col].to_numpy()})

def makePlot(points):
    y = np.array(points)
    fig = go.Figure(go.Scatter(y=y, mode="lines"))
    fig.update_layout(
        height=150,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="seconds",
        template="plotly_dark"
    )
    return fig

def saveVideos(teacher_path, student_path):
    run_dir = SAVE_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    teacher_saved = run_dir / f"teacher{Path(teacher_path).suffix}"
    student_saved = run_dir / f"student{Path(student_path).suffix}"
    shutil.copy(teacher_path, teacher_saved)
    shutil.copy(student_path, student_saved)
    return run_dir, str(teacher_saved), str(student_saved)

def onEvaluateButtonClick(teacher_video_path, student_video_path, stationary, offset):
    if teacher_video_path is None or student_video_path is None:
        yield (gr.skip(),) * 9
        return

    yield (gr.update(interactive=False), gr.update(interactive=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False), gr.skip(), gr.skip(), gr.skip(), gr.update(label="Waiting for 3D Reconstruction... (may take a while)", interactive=False))

    # Save the videos in a directory
    try:
        _, teacher_saved_path, student_saved_path = saveVideos(teacher_video_path, student_video_path)
        result = model_util.run_job(teacher_saved_path, student_saved_path, bool(stationary), int(offset or 0))
    except Exception as e:
        yield (gr.skip(), gr.update(interactive=True), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.skip(), gr.skip(), gr.skip(), gr.skip())
        raise gr.Error(str(e))
    # result = model_util.run_job(teacher_saved_path, student_saved_path, bool(stationary), int(offset or 0))

    # summary = result["summary"]
    # score = find_score(summary)
    # evaluated_zip_path = shutil.make_archive(str(model_util.RESULTS / f"{result['run']}_results"), "zip", root_dir=result["dir"])

    # assumed result types
    # time.sleep(3)

    # score_list = load_frame_scores(Path("./user-interface/frame_scores.csv"))
    score_list = load_frame_scores(result["frame_scores"])

    evaluated_video_path = str(result["video"])

    yield (gr.update(interactive=False), gr.update(interactive=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), evaluated_video_path, f"**Score:** {result['summary'].get('total', 0):.1f}/100", score_list, gr.update(label="Waiting for 3D Reconstruction... (may take a while)"))

    # Render SMPL
    time.sleep(10)

    # zip the evaluated directory
    # evaluated_zip_path = shutil.make_archive(str(SAVE_ROOT / f"{saved_dir_path.name}_results"), "zip", root_dir=saved_dir_path)
    evaluated_zip_path = shutil.make_archive(str(model_util.RESULTS / f"{result['run']}_results"), "zip", root_dir=result["dir"])

    yield (gr.update(interactive=True), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.update(label="Download Results", value=evaluated_zip_path, interactive=True))

def onStopButtonClick():
    model_util.cancel()
    return gr.update(interactive=True), gr.update(visible=False)

with gr.Blocks() as interface:
    gr.Markdown("# Dance Coreography Assessment")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            teacher_video_input = gr.Video(sources=["upload", "webcam"], label="Teacher Video", webcam_options=gr.WebcamOptions(mirror=True))
            student_video_input = gr.Video(sources=["upload", "webcam"], label="Student Video", webcam_options=gr.WebcamOptions(mirror=True))

            stationary_checkbox_input = gr.Checkbox(True, label="Camera is stationary (GVHMR -s)")
            offset_number_input = gr.Number(0, precision=0, minimum=0, label="Student offset (frames)")

            with gr.Row():
                run_btn = gr.Button("Evaluate", variant="primary")
                stop_btn = gr.Button("Stop")
            
        with gr.Column(scale=3, visible=False) as results_column:
            with gr.Column():
                with gr.Row():
                    compare_video_result = gr.Video(sources=[], format="mp4")
                    # teacher_video_result = gr.Video(sources=[], format="mp4", label="Teacher Video", elem_id="teacher_result")
                    # student_video_result = gr.Video(sources=[], format="mp4", label="Student Video", elem_id="student_result")

                # plot_output = gr.Plot(label="Dance Error")
                plot_output = gr.LinePlot(x="frame", y="score", label="Per-frame score", height=200)


                # seek = gr.Slider(minimum=0, maximum=100, step=0.5, label="Timeline Seek (%)", elem_id="seek_slider")
    
                # with gr.Row():
                #     play_button = gr.Button("Play Both")
                #     pause_button = gr.Button("Pause Both")

            with gr.Column(scale=1):
                with gr.Row():
                    output_score_markdown = gr.Markdown("**Score:** _/100", elem_id="score_text")
                    download_button = gr.DownloadButton("Download Results", variant="secondary", interactive=False)

        with gr.Column(scale=3, visible=True) as loading_column:
            processing_html = gr.HTML(value='<h1 class="full-box centered-md"><div class="loading-dots">Processing</div></h1>', elem_id="full-html", visible=False)

    smpl_video_result = gr.Video(sources=[], label="SMPL", interactive=False, include_audio=False, visible=False, elem_id="smpl_result")

    # Evaluates the videos by calling the required models
    run_event = run_btn.click(
        fn=onEvaluateButtonClick,
        inputs=[teacher_video_input, student_video_input, stationary_checkbox_input, offset_number_input],
        outputs=[smpl_video_result, run_btn, loading_column, processing_html, results_column, compare_video_result, output_score_markdown, plot_output, download_button],
    )

    stop_btn.click(
        fn=onStopButtonClick,
        inputs=None,
        outputs=[run_btn, processing_html],
        cancels=[run_event])

def main():
    interface.launch(css=css, allowed_paths=[str(model_util.RESULTS)])

if __name__ == "__main__":
    main()