import gradio as gr

from audio8_worker import MAX_UPLOAD, add_audio8_endpoints


with gr.Blocks(title="Narraneer Audiobook Studio", delete_cache=(60, 1800), analytics_enabled=False) as demo:
    gr.Markdown("# Narraneer Audiobook Studio")
    add_audio8_endpoints()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(max_file_size=MAX_UPLOAD, share=False, show_error=False)
