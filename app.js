const LETTERS = ['А', 'Б', 'В', 'Е', 'І', 'К', 'Л', 'М', 'О', 'Р', 'С', 'Т'];

let predEl, confEl, classifier;

function extractFeatures(landmarks) {
  const wrist = landmarks[0];
  let maxDist = 0;
  const shifted = landmarks.map((lm) => {
    const dx = lm.x - wrist.x;
    const dy = lm.y - wrist.y;
    const dz = lm.z - wrist.z;
    maxDist = Math.max(maxDist, Math.hypot(dx, dy, dz));
    return [dx, dy, dz];
  });
  const scale = maxDist || 1;
  return shifted.flatMap(([dx, dy, dz]) => [dx / scale, dy / scale, dz / scale]);
}

function onResults(results) {
  if (results.multiHandLandmarks?.length) {
    const features = extractFeatures(results.multiHandLandmarks[0]);
    const { classId, prob } = tf.tidy(() => {
      const probs = classifier.predict(tf.tensor2d([features])).as1D();
      const idx = probs.argMax().dataSync()[0];
      return { classId: idx, prob: probs.dataSync()[idx] };
    });
    predEl.textContent = `Літера: ${LETTERS[classId]}`;
    confEl.textContent = `Впевненість: ${(prob * 100).toFixed(1)}%`;
  } else {
    predEl.textContent = 'Покажіть руку в кадр';
    confEl.textContent = '';
  }
}

async function init() {
  const videoEl = document.getElementById('wc');
  const statusEl = document.getElementById('status');
  predEl = document.getElementById('prediction');
  confEl = document.getElementById('confidence');

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 260, height: 260, facingMode: 'user' },
      audio: false
    });
    videoEl.srcObject = stream;
    await new Promise((r) => (videoEl.onloadeddata = r));

    const hands = new Hands({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });
    hands.setOptions({
      maxNumHands: 1,
      modelComplexity: 1,
      minDetectionConfidence: 0.7,
      minTrackingConfidence: 0.6
    });
    hands.onResults(onResults);

    classifier = await tf.loadLayersModel('/files/model/my_model.json');
    statusEl.textContent = 'Готово до роботи.';

    const frameLoop = async () => {
      await hands.send({ image: videoEl });
      requestAnimationFrame(frameLoop);
    };
    frameLoop();
  } catch (err) {
    statusEl.textContent = `Помилка: ${err.message}`;
  }
}

init();