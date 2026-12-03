import gradio as gr

from audio8_worker import MAX_UPLOAD, add_audio8_endpoints

STUDIO_CSS = """
.gradio-container { max-width: 1180px !important; margin: auto !important; }
#studio-hero { border: 1px solid #456070; border-radius: 22px; padding: 36px 42px;
  background: linear-gradient(125deg, #10212c 0%, #192d35 58%, #3a302b 100%);
  color: #f6f2e9; margin: 10px 0 24px; box-shadow: 0 20px 55px #0002; }
#studio-hero .eyebrow { color: #eab779; font-size: .78rem; font-weight: 750;
  letter-spacing: .19em; text-transform: uppercase; }
#studio-hero h1 { color: #fff8eb; font-size: clamp(2.3rem, 5vw, 4.5rem);
  letter-spacing: -.055em; line-height: 1.05; margin: 14px 0; }
#studio-hero p { max-width: 680px; color: #d2d9d7; font-size: 1.08rem; line-height: 1.55; }
#studio-hero .studio-tags { display: flex; gap: 9px; flex-wrap: wrap; margin-top: 24px; }
#studio-hero .studio-tags span { padding: 7px 11px; border: 1px solid #78919a88;
  border-radius: 999px; color: #e8e9dd; font-size: .8rem; }
#studio-note { border-left: 3px solid #df9a57; padding: 12px 18px; margin: 22px 0 10px;
  background: #c48b4a14; border-radius: 0 10px 10px 0; }
#chapter-manuscript textarea { font-size: 1.05rem; line-height: 1.65; }
#render-chapter { min-height: 50px; font-weight: 750; }
"""


with gr.Blocks(title="Narraneer · Audiobook Studio", css=STUDIO_CSS,
               delete_cache=(60, 1800), analytics_enabled=False) as demo:
    gr.HTML("""<section id="studio-hero">
      <div class="eyebrow">Narraneer / Audiobook studio</div>
      <h1>Your words.<br>Your voice.</h1>
      <p>Turn a chapter into narration using a short recording of your voice.
      Adjust the voice model, render on your Space GPU, and download a full-quality WAV.</p>
      <div class="studio-tags"><span>Audio8 voice cloning</span><span>44.1 kHz WAV</span>
      <span>GPU batch rendering</span></div>
    </section>""")
    add_audio8_endpoints()
    gr.HTML("""<aside id="studio-note"><strong>Keep control of your recording.</strong>
      Voice references and chapter text are sent to this Space for rendering. Use a private Space
      for personal material. Generated files are temporary; download your WAV before restarting
      the Space.</aside>""")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(max_file_size=MAX_UPLOAD, share=False, show_error=False)
