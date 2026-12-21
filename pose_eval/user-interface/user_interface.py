"""Browse dance experiments, compare two videos or select a pair from a group."""

import os
import gradio as gr
import uvicorn
from fastapi import HTTPException
from fastapi.responses import FileResponse

import viewer

import model_util as jobs

MODELS = [("GVHMR", "gvhmr"), ("FlowHMR", "flowhmr")]
GPU = dict(concurrency_id="motion", concurrency_limit=1)


# Keep the score, video and plot together when switching between models.
def result_panel():
    folder = gr.State()
    with gr.Row():
        baseline = gr.Button("Baseline")
        choreography = gr.Button("Choreography")
    score = gr.Markdown()
    scene = gr.HTML()
    graph = gr.LinePlot(x="teacher_frame", y="total", x_title="Teacher frame", y_title="Score",
                        y_lim=[0, 100], label="Frame scores", height=210)
    with gr.Row():
        export = gr.Button("Prepare ZIP")
        download = gr.File(label="Download results", interactive=False)
    export.click(jobs.download, folder, download)
    outputs = [folder, scene, score, graph, download]
    baseline.click(show_baseline, folder, outputs, **GPU)
    choreography.click(show_choreography, folder, outputs, **GPU)
    return outputs


def show_baseline(folder):
    if not folder:
        raise gr.Error("Choose a comparison first.")
    return show_result(folder.parent if folder.name == "choreography" else folder)


# Regrade only the saved motion. Never rerun recovery or train avatars when switching scores.
def show_choreography(folder, request: gr.Request):
    if not folder:
        raise gr.Error("Choose a comparison first.")
    root = folder.parent if folder.name == "choreography" else folder
    try:
        jobs.add_choreography(request.session_hash, root)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    return show_result(root / "choreography")


def show_result(folder):
    try:
        score, scores = jobs.read_result(folder)
        return [folder, viewer.window(folder, scores), score, scores, None]
    except (OSError, KeyError, ValueError) as error:
        raise gr.Error(f"Could not load the comparison. {error}") from error


# Only offer models with a saved comparison for this experiment.
def available_models(root):
    files = ("teacher_smplx.npz", "student_smplx.npz", "details.npz", "summary.json", "frame_scores.csv")
    return [(label, key) for label, key in MODELS if all((root / key / f).is_file() for f in files)]


def change_preset(name):
    choices = available_models(jobs.PRESETS[name])
    if not choices:
        raise gr.Error("No complete comparison found for this experiment.")
    return [gr.update(choices=choices, value=choices[0][1]), *library_result(name, choices[0][1])]


def library_result(name, model):
    return show_result(jobs.PRESETS[name] / model)


# Preserve the interactive SMPL-X comparison if a recording cannot support avatar training.
def build_avatars(session, folder):
    try:
        jobs.execute(session, folder, viewer.PYTHON, viewer.GAU / "build_avatars.py", folder)
    except (OSError, ValueError) as error:
        if str(error) == "Run stopped.":
            raise gr.Error(str(error)) from error
        gr.Warning(f"Showing SMPL-X meshes. GauHuman could not finish. {error}", duration=15)


def evaluate(teacher, student, model, stationary, offset, redo, train, request: gr.Request):
    try:
        folder = jobs.run_job(request.session_hash, teacher, student, model, stationary, offset, redo)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    if train:
        build_avatars(request.session_hash, folder)
    outputs = [f"Saved in `results/runs/{folder.name}`"]
    for _, key in MODELS:
        visible = model in (key, "both")
        outputs.append(gr.update(visible=visible))
        outputs.extend(show_result(folder / key) if visible else [None] * 5)
    return outputs


def find(video, segment, request: gr.Request):
    try:
        folder, ids = jobs.find_dancers(request.session_hash, video, segment)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    people = folder / "group_people"
    return (folder, str(people / "people.jpg"), str(people / "everyone.mp4"),
            gr.update(choices=ids, value=[]), gr.update(choices=ids, value=[]))


def compare(folder, teacher, student, stationary, train, request: gr.Request):
    try:
        run = jobs.grade_group(request.session_hash, folder, teacher, student, stationary)
    except (OSError, ValueError) as error:
        raise gr.Error(str(error)) from error
    if train:
        build_avatars(request.session_hash, run)
    return [f"Saved in `results/runs/{run.name}`", str(run / "motion/picked.mp4"), *show_result(run / "gvhmr")]


def stop(request: gr.Request):
    jobs.cancel(request.session_hash)


# Clear the previous IDs whenever the group recording changes.
def clear_group():
    return [None, None, None, gr.update(choices=[], value=[]), gr.update(choices=[], value=[])] + [None] * 7


# Serve the saved animations separately so Gradio does not embed them in its config.
GALLERY = jobs.ROOT.parent / "gallery/stationary/index.html"


@viewer.app.get("/stationary-gallery")
def stationary_gallery():
    if not GALLERY.is_file():
        raise HTTPException(404, "Stationary gallery is missing")
    return FileResponse(GALLERY, media_type="text/html")


with gr.Blocks(title="Dance assessment") as interface:
    gr.Markdown("# Dance assessment")
    with gr.Tab("Experiment library"):
        names = [name for name, root in jobs.PRESETS.items() if available_models(root)]
        # Keep the interactive library available without the local training outputs.
        stationary = [name for name, root in jobs.PRESETS.items() if root.name.startswith("stationary_")]
        local = all(name in names and (jobs.PRESETS[name] / "avatars.json").is_file() for name in stationary)
        if GALLERY.is_file() and not (stationary and local and viewer.PYTHON.is_file()):
            gr.HTML('<iframe title="Stationary experiments" src="/stationary-gallery" '
                    'style="width:100%;height:clamp(880px,100vh,1200px);border:0" allowfullscreen></iframe>')
        if names:
            with gr.Row():
                preset = gr.Dropdown(names, value=names[0], label="Experiment")
                choices = available_models(jobs.PRESETS[names[0]])
                method = gr.Radio(choices, value=choices[0][1], label="Model")
            library = result_panel()
            interface.load(library_result, [preset, method], library)
            preset.input(change_preset, preset, [method, *library])
            method.input(library_result, [preset, method], library)
        elif not GALLERY.is_file():
            gr.Markdown("No saved experiments yet. Upload videos or select dancers from a group.")

    with gr.Tab("Upload videos"):
        with gr.Row():
            with gr.Column(scale=1):
                teacher = gr.Video(sources=["upload", "webcam"], label="Teacher video",
                                   webcam_options=gr.WebcamOptions(mirror=True))
                student = gr.Video(sources=["upload", "webcam"], label="Student video",
                                   webcam_options=gr.WebcamOptions(mirror=True))
                model = gr.Radio(MODELS + [("Both", "both")], value="both", label="Model")
                fixed = gr.Checkbox(True, label="Stationary camera (required for FlowHMR)")
                offset = gr.Number(0, precision=0, label="Student offset in frames at 30 fps")
                train = gr.Checkbox(True, label="Build GauHuman avatars (several minutes on first run)")
                redo = gr.Checkbox(False, label="Redo teacher motion")
                with gr.Row():
                    run = gr.Button("Evaluate", variant="primary")
                    cancel = gr.Button("Stop")
            with gr.Column(scale=2):
                results = [gr.Markdown("Choose a recording for each dancer, then select Evaluate.")]
                for label, _ in MODELS:
                    with gr.Column(visible=False) as panel:
                        gr.Markdown(f"### {label}")
                        results.extend([panel, *result_panel()])
        event = run.click(evaluate, [teacher, student, model, fixed, offset, redo, train], results, **GPU)
        cancel.click(stop, cancels=[event], queue=False)

    with gr.Tab("Group video"):
        tracks = gr.State()
        with gr.Row():
            with gr.Column():
                clip = gr.Video(sources=["upload", "webcam"], label="Group video")
                sam = gr.Checkbox(True, label="Use SAM 2 segmentation to help track crossings")
                detect = gr.Button("Find dancers", variant="primary")
            with gr.Column():
                sheet = gr.Image(label="Dancer IDs", interactive=False)
                everyone = gr.Video(label="Tracked dancers", interactive=False)
        gr.Markdown("Select one ID per dancer. If a dancer changes IDs, select all their IDs together.")
        with gr.Row():
            left = gr.Dropdown([], multiselect=True, label="Teacher IDs")
            right = gr.Dropdown([], multiselect=True, label="Student IDs")
        group_train = gr.Checkbox(True, label="Build GauHuman avatars (requires 50 full-body frames)")
        static = gr.Checkbox(True, label="Stationary camera")
        with gr.Row():
            pick = gr.Button("Compare selected dancers with GVHMR", variant="primary")
            abort = gr.Button("Stop")
        location = gr.Markdown()
        with gr.Accordion("Review selected tracks", open=False):
            picked = gr.Video(label="Selected tracks", interactive=False)
        group = result_panel()
        selection = [tracks, sheet, everyone, left, right]
        clip.change(clear_group, outputs=[*selection, location, picked, *group])
        scan = detect.click(find, [clip, sam], selection, **GPU)
        grade = pick.click(compare, [tracks, left, right, static, group_train], [location, picked, *group], **GPU)
        abort.click(stop, cancels=[scan, grade], queue=False)


if __name__ == "__main__":
    paths = [jobs.RUNS, jobs.RESULTS / "library"]
    app = gr.mount_gradio_app(viewer.app, interface, path="/", allowed_paths=[str(p.resolve()) for p in paths])
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("GRADIO_SERVER_PORT", 7863)), access_log=False)
