import gradio as gr
import plotly.graph_objects as go
import numpy as np
import shutil
from pathlib import Path
from datetime import datetime
import time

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

SAVE_ROOT = Path("saved_videos")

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

def onEvaluateButtonClick(teacher_video_path, student_video_path):
    if teacher_video_path is None or student_video_path is None:
        yield (gr.skip(),) * 9
        return

    yield (gr.update(interactive=False), gr.update(interactive=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())

    # Save the videos in a directory
    saved_dir_path, teacher_saved_path, student_saved_path = saveVideos(teacher_video_path, student_video_path)

    # assumed result types
    time.sleep(3)

    score = 88.93
    score_list = [10, 10, 10, 50, 10, 10, 10, 10]

    evaluated_teacher_video_path = teacher_saved_path
    evaluated_student_video_path = student_saved_path

    yield (gr.update(interactive=False), gr.update(interactive=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), evaluated_teacher_video_path, evaluated_student_video_path, f"**Score:** {score}/100", makePlot(score_list), gr.update(label="Waiting for 3D Reconstruction... (may take a while)"))

    # Wait for the 3d model reconstruction
    time.sleep(10)

    # Render SMPL
    

    # zip the evaluated directory
    evaluated_zip_path = shutil.make_archive(str(SAVE_ROOT / f"{saved_dir_path.name}_results"), "zip", root_dir=saved_dir_path)

    yield (gr.update(interactive=True), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.update(label="Download Results", value=evaluated_zip_path, interactive=True))

with gr.Blocks() as interface:
    gr.Markdown("# Dance Coreography Assessment")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            teacher_video_input = gr.Video(
                sources=["upload", "webcam"],
                format="mp4",
                label="Teacher Video",
                include_audio=False,
                webcam_options=gr.WebcamOptions(mirror=True),
            )
            
            student_video_input = gr.Video(
                sources=["upload", "webcam"],
                format="mp4",
                label="Student Video",
                include_audio=False,
                webcam_options=gr.WebcamOptions(mirror=True),
            )

            evaluate_button = gr.Button("Evaluate", variant="primary")
            
        with gr.Column(scale=3, visible=False) as results_column:
            with gr.Column():
                with gr.Row():
                    teacher_video_result = gr.Video(
                        sources=[], format="mp4", label="Teacher Video",
                        interactive=False, include_audio=False,
                        elem_id="teacher_result",
                    )
                    student_video_result = gr.Video(
                        sources=[], format="mp4", label="Student Video",
                        interactive=False, include_audio=False,
                        elem_id="student_result",
                    )

                plot_output = gr.Plot(label="Dance Error")

                seek = gr.Slider(minimum=0, maximum=100, step=0.5, label="Timeline Seek (%)", elem_id="seek_slider")
    
                with gr.Row():
                    play_button = gr.Button("Play Both")
                    pause_button = gr.Button("Pause Both")

            with gr.Column(scale=1):
                with gr.Row():
                    output_score_markdown = gr.Markdown("**Score:** _/100", elem_id="score_text")
                    download_button = gr.DownloadButton("Download Results", variant="secondary", interactive=False)

        with gr.Column(scale=3, visible=True) as loading_column:
            processing_html = gr.HTML(value='<h1 class="full-box centered-md"><div class="loading-dots">Processing</div></h1>', elem_id="full-html", visible=False)

    smpl_video_result = gr.Video(sources=[], label="SMPL", interactive=False, include_audio=False, visible=False, elem_id="smpl_result")

    # Evaluates the videos by calling the required models
    evaluate_button.click(
        fn=onEvaluateButtonClick,
        inputs=[teacher_video_input, student_video_input],
        outputs=[smpl_video_result, evaluate_button, loading_column, processing_html, results_column, teacher_video_result, student_video_result, output_score_markdown, plot_output, download_button],
    )

    # Controls for the video results
    GET_VIDEOS = "[...document.querySelectorAll('#teacher_result video, #student_result video')]"

    # starts the videos at the seek bar selected time
    play_button.click(
        fn=None, inputs=seek, outputs=None,
        js=f"""async (pct) => {{
            const vids = {GET_VIDEOS};
            await Promise.all(vids.map(v => new Promise(resolve => {{
                if (!isFinite(v.duration)) return resolve();
                
                const target = (pct / 100) * v.duration;
                
                v.addEventListener('seeked', resolve, {{ once: true }});
                v.currentTime = target;

                setTimeout(resolve, 500);
            }})));
            vids.forEach(v => v.play());
        }}""",
    )

    pause_button.click(
        fn=None, inputs=None, outputs=None,
        js=f"() => {{ {GET_VIDEOS}.forEach(v => v.pause()); }}",
    )

    seek.input(
        fn=None, inputs=seek, outputs=None,
        js=f"""(pct) => {{
            {GET_VIDEOS}.forEach(v => {{
                if (isFinite(v.duration)) v.currentTime = (pct / 100) * v.duration;
            }});
        }}""",
    )

def main():
    interface.launch(css=css)

if __name__ == "__main__":
    main()