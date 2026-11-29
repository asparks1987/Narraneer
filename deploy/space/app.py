
import torch
import gradio as gr
import numpy as np
from kokoro import KModel, KPipeline
from audio8_worker import MAX_UPLOAD, add_audio8_endpoints

REPO = "hexgrad/Kokoro-82M"
RATE = 24000
model = KModel(repo_id=REPO).to("cuda" if torch.cuda.is_available() else "cpu").eval()
pipelines = {lang: KPipeline(lang_code=lang, model=False, repo_id=REPO) for lang in ("a", "b")}
voices = (
    "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole "
    "af_nova af_river af_sarah af_sky am_adam am_echo am_eric "
    "am_fenrir am_liam am_michael am_onyx am_puck am_santa bf_alice "
    "bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis "
).split()


@torch.inference_mode()
def render(text, voice, speed):
    if voice not in voices or not text.strip() or len(text) > 5000 or not 0 < speed <= 8:
        raise gr.Error("Choose an English voice, a speed up to 8, and 1–5000 characters per clip.")
    parts, words, frames = [], [], 0
    for result in pipelines[voice[0]](text, voice=voice, speed=speed, model=model):
        if result.audio is None:
            continue
        audio = result.audio.detach().cpu().numpy().reshape(-1)
        for token in result.tokens or []:
            word = (token.text or "").strip()
            if token.start_ts is not None and token.end_ts is not None and any(c.isalnum() for c in word):
                words.append([word, token.start_ts + frames / RATE, token.end_ts + frames / RATE])
        frames += len(audio)
        parts.append(audio)
    if not parts:
        raise gr.Error("Kokoro produced no speech for this clip.")
    pcm = np.rint(np.clip(np.concatenate(parts), -1, 1) * 32767).astype(np.int16)
    return (RATE, pcm), words


with gr.Blocks(title="Narraneer render", delete_cache=(60, 1800), analytics_enabled=False) as demo:
    with gr.Tab("Kokoro"):
        clip_text = gr.Textbox(label="Clip text")
        voice = gr.Dropdown(voices, value="af_heart", label="Voice")
        speed = gr.Number(value=1, label="Speed")
        output = gr.Audio(format="wav")
        words = gr.JSON(label="Word timings")
        gr.Button("Render").click(render, [clip_text, voice, speed], [output, words], api_name="render",
                                  concurrency_id="audio8", concurrency_limit=1)
    add_audio8_endpoints()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(max_file_size=MAX_UPLOAD, share=False, show_error=False)
