const LETTERS = ['А', 'Б', 'В', 'Е', 'І', 'К', 'Л', 'М', 'О', 'Р', 'С', 'Т'];
const sampleCounts = new Array(LETTERS.length).fill(0);
const X_DATA = [];
const Y_DATA = [];
const isTrainMode = new URLSearchParams(window.location.search).get('train') === '1';

let videoEl = null;
let statusEl = null;
let predEl = null;
let confEl = null;
let latestFeatures = null;
let classifier = null;

function waitForElement(id) {
  return new Promise((resolve) => {
    const check = () => {
      const el = document.getElementById(id);
      if (el) resolve(el);
      else setTimeout(check, 150);
    };
    check();
  });
}

function extractFeatures(landmarks) {
  const wrist = landmarks[0];
  let maxDist = 0;
  const shifted = landmarks.map((lm) => {
    const dx = lm.x - wrist.x;
    const dy = lm.y - wrist.y;
    const dz = lm.z - wrist.z;
    const dist = Math.hypot(dx, dy, dz);
    if (dist > maxDist) maxDist = dist;
    return [dx, dy, dz];
  });
  const scale = maxDist || 1;
  return shifted.flatMap(([dx, dy, dz]) => [dx / scale, dy / scale, dz / scale]);
}

function onResults(results) {
  if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
    latestFeatures = extractFeatures(results.multiHandLandmarks[0]);
    if (classifier && predEl && confEl) {
      const { classId, prob } = tf.tidy(() => {
        const probs = classifier.predict(tf.tensor2d([latestFeatures])).as1D();
        const idx = probs.argMax().dataSync()[0];
        return { classId: idx, prob: probs.dataSync()[idx] };
      });
      predEl.textContent = `Літера: ${LETTERS[classId]}`;
      confEl.textContent = `Впевненість: ${(prob * 100).toFixed(1)}%`;
    }
  } else {
    latestFeatures = null;
    if (classifier && predEl && confEl) {
      predEl.textContent = 'Покажіть руку в кадр';
      confEl.textContent = '';
    }
  }
}

function buildTrainUI() {
  document.getElementById('trainPanel').hidden = false;
  const grid = document.getElementById('letterButtons');
  LETTERS.forEach((letter, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = `${letter} (0)`;
    btn.onclick = () => {
      if (!latestFeatures) {
        alert('Руку не знайдено в кадрі.');
        return;
      }
      sampleCounts[idx]++;
      btn.textContent = `${letter} (${sampleCounts[idx]})`;
      X_DATA.push(latestFeatures);
      Y_DATA.push(idx);
    };
    grid.appendChild(btn);
  });
}

async function doTraining() {
  const missing = LETTERS.filter((_, i) => sampleCounts[i] === 0);
  if (missing.length > 0) {
    alert(`Відсутні зразки для: ${missing.join(', ')}`);
    return;
  }

  const logEl = document.getElementById('trainLog');
  logEl.textContent = 'Навчання моделі...';

  const xs = tf.tensor2d(X_DATA);
  const labelsTensor = tf.tensor1d(Y_DATA, 'int32');
  const ys = tf.oneHot(labelsTensor, LETTERS.length);
  labelsTensor.dispose();

  classifier = tf.sequential({
    layers: [
      tf.layers.dense({ inputShape: [63], units: 64, activation: 'relu' }),
      tf.layers.dense({ units: 32, activation: 'relu' }),
      tf.layers.dense({ units: LETTERS.length, activation: 'softmax' })
    ]
  });

  classifier.compile({
    optimizer: tf.train.adam(0.002),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy']
  });

  await classifier.fit(xs, ys, {
    epochs: 40,
    batchSize: 16,
    shuffle: true,
    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        logEl.textContent = `Епоха ${epoch + 1}/40 — точність: ${(logs.acc * 100).toFixed(1)}%`;
        await tf.nextFrame();
      }
    }
  });

  xs.dispose();
  ys.dispose();
  logEl.textContent += ' | Готово! Завантажте файли моделі.';
  document.getElementById('saveBtn').disabled = false;
}

async function saveModel() {
  if (classifier) await classifier.save('downloads://my_model');
}

async function init() {
  videoEl = await waitForElement('wc');
  statusEl = document.getElementById('status');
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

    const frameLoop = async () => {
      await hands.send({ image: videoEl });
      requestAnimationFrame(frameLoop);
    };
    frameLoop();

    if (isTrainMode) {
      buildTrainUI();
      statusEl.textContent = 'Режим навчання активний.';
      return;
    }

    classifier = await tf.loadLayersModel('/gradio_api/file=my_model.json');
    statusEl.textContent = 'Готово до роботи.';
  } catch (err) {
    statusEl.textContent = `Помилка: ${err.message}`;
  }
}

init();