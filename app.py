import os
import gradio as gr
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uvicorn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSS = """
.cam-box { display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 8px; }
#wc { width: 260px; height: 260px; border-radius: 12px; background: #111827; object-fit: cover; transform: scaleX(-1); }
#status { font-size: 0.9rem; color: #4b5563; text-align: center; }
.pred-box { width: 100%; max-width: 260px; padding: 12px; border-radius: 10px; background: #fff7ed; border: 1px solid #fed7aa; text-align: center; }
#prediction { font-size: 1.45rem; font-weight: 700; color: #c2410c; }
#confidence { font-size: 0.85rem; color: #ea580c; margin-top: 4px; }
"""

LOADER_JS = """
() => {
  if (window.__uslLoaded) return;
  window.__uslLoaded = true;
  const load = (src) => new Promise((res, rej) => {
    const s = document.createElement('script');
    s.src = src;
    s.crossOrigin = 'anonymous';
    s.onload = res;
    s.onerror = rej;
    document.head.appendChild(s);
  });
  (async () => {
    await load('https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js');
    await load('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
    await load('/files/app.js');
  })();
}
"""

with gr.Blocks(title="Перекладач УЖМ") as demo:
    gr.Markdown("## Перекладач української жестової мови (УЖМ)")
    gr.Markdown("Покажіть жест перед камерою, орієнтуючись на пам'ятку праворуч.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML("""
            <div class="cam-box">
              <div id="status">Запуск камери та MediaPipe Hands...</div>
              <video id="wc" autoplay playsinline muted width="260" height="260"></video>
              <div class="pred-box">
                <div id="prediction">Покажіть руку в кадр</div>
                <div id="confidence"></div>
              </div>
            </div>
            """)
        with gr.Column(scale=1):
            gr.Image(
                value="alphabet.png",
                label="Пам'ятка жестів (А, Б, В, Е, І, К, Л, М, О, Р, С, Т)",
                interactive=False
            )

    demo.load(None, None, None, js=LOADER_JS)

app = FastAPI()
app.mount("/files", StaticFiles(directory=BASE_DIR), name="files")
app = gr.mount_gradio_app(app, demo, path="/", css=CSS)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))