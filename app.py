import os
import gradio as gr

CSS = """
.cam-box { display: flex; flex-direction: column; align-items: center; gap: 10px; padding: 8px; }
#wc { width: 260px; height: 260px; border-radius: 12px; background: #111827; object-fit: cover; transform: scaleX(-1); }
#status { font-size: 0.9rem; color: #4b5563; text-align: center; }
.pred-box { width: 100%; max-width: 260px; padding: 12px; border-radius: 10px; background: #fff7ed; border: 1px solid #fed7aa; text-align: center; }
#prediction { font-size: 1.45rem; font-weight: 700; color: #c2410c; }
#confidence { font-size: 0.85rem; color: #ea580c; margin-top: 4px; }
#trainPanel { padding: 12px; }
.letter-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(90px, 1fr)); gap: 8px; margin: 12px 0; }
.letter-grid button, .train-actions button { padding: 8px 12px; border-radius: 8px; border: 1px solid #d1d5db; background: #fff; font-weight: 600; cursor: pointer; }
.train-actions { display: flex; gap: 10px; }
.train-actions button { background: #ea580c; color: #fff; border: none; }
.train-actions button:disabled { background: #9ca3af; cursor: not-allowed; }
#trainLog { margin-top: 10px; font-size: 0.9rem; color: #047857; }
"""

HEAD = """
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js" crossorigin="anonymous"></script>
<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
<script defer src="/gradio_api/file=app.js"></script>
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

    gr.HTML("""
    <div id="trainPanel" hidden>
      <p>Натискайте кнопку літери, показуючи жест у камеру (по 25–30 зразків на літеру).</p>
      <div id="letterButtons" class="letter-grid"></div>
      <div class="train-actions">
        <button type="button" onclick="doTraining()">1. Навчити модель</button>
        <button type="button" id="saveBtn" onclick="saveModel()" disabled>2. Завантажити модель</button>
      </div>
      <div id="trainLog"></div>
    </div>
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        css=CSS,
        head=HEAD,
        allowed_paths=["."]
    )