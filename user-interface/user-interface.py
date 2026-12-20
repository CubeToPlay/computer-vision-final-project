import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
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
"""

def make_plot(freq):
  x = np.linspace(0, 2 * np.pi, 200)
  y = np.sin(freq * x)

  fig, ax = plt.subplots(figsize=(10, 1))
  ax.plot(x, y)
  fig.tight_layout()
  return fig

def onEvaluateButtonClick(teacher_video_path, student_video_path):
    if (teacher_video_path is None) or (student_video_path is None):
        yield gr.skip()
        return 

    yield gr.update(interactive=False), gr.update(visible=True), gr.update(visible=True), gr.update(visible=False)

    time.sleep(3)

    yield gr.update(interactive=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)

with gr.Blocks() as interface:
    gr.Markdown("# Dance Coreography Assessment")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            teacher_video_input = gr.Video(
                sources=["upload", "webcam"],
                format="mp4",
                label="Teacher Video",
                include_audio=False
            )
            
            student_video_input = gr.Video(
                sources=["upload", "webcam"],
                format="mp4",
                label="Student Video",
                include_audio=False
            )

            evaluate_button = gr.Button("Evaluate", variant="primary")
            
        with gr.Column(scale=3, visible=False) as results_column:
            with gr.Column():
                with gr.Row():
                    teacher_video_result = gr.Video(
                        sources=[],
                        format="mp4",
                        label="Teacher Video",
                        interactive=False,
                        include_audio=False
                    )
                    
                    student_video_result = gr.Video(
                        sources=[],
                        format="mp4",
                        label="Student Video",
                        interactive=False,
                        include_audio=False
                    )

                plot_output = gr.Plot(label="Waveform", value=make_plot(10))

                seek = gr.Slider(minimum=0, maximum=100, step=0.5, label="Timeline Seek (%)")
    
                with gr.Row():
                    play_button = gr.Button("Play Both")
                    pause_button = gr.Button("Pause Both")

            with gr.Column(scale=1):
                with gr.Row():
                    output_score_markdown = gr.Markdown("**Score:** 88/100")
                    download_button = gr.Button("Download Results", variant="secondary")

        with gr.Column(scale=3, visible=True) as loading_column:
            processing_html = gr.HTML(value='<h1 class="full-box centered-md"><div class="loading-dots">Processing</div></h1>', elem_id="full-html", visible=False)


    evaluate_button.click(
        fn=onEvaluateButtonClick,
        inputs=[teacher_video_input, student_video_input],
        outputs=[evaluate_button, loading_column, processing_html, results_column]
    )

def main():
    interface.launch(css=css)

if __name__ == "__main__":
    main()