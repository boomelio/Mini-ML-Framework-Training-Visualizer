# Mini-ML-Framework-Training-Visualizer

A React dashboard that watches a small neural network learn MNIST, live, over socket.io. The bridge trains the model; the dashboard draws it while it happens: loss per epoch, one hidden unit's weights as a 28x28 image, all 128 hidden activations, the softmax output, the network layout, and a canvas you can draw a digit on and have classified.

![The dashboard mid-training, with a drawn 7 classified](docs/dashboard.png)

## Run it

Two terminals, from the repo root.

**Terminal 1, the bridge**

```bash
npm install        # once: adds socket.io for the bridge
npm run bridge
```

It prints `Training bridge listening on http://localhost:3001`. The first run downloads MNIST (about 11 MB) into `server/.data` and keeps it there.

**Terminal 2, the dashboard**

```bash
npm run dev
```

Open the URL Vite prints (usually http://localhost:5173). Training starts as soon as the dashboard connects.

Then: **Start** / **Pause** / **Reset** in Controls, the learning-rate slider (1e-5 to 1e-1, log scale), and the canvas: draw a digit, press **Predict**.

**From a phone:** run both commands on the laptop, start Vite with `npm run dev -- --host`, and open `http://<laptop-ip>:5173` on the phone over the same Wi-Fi. The canvas draws with a finger.

## What it trains

784 -> 128 (ReLU) -> 10 (softmax), 101,770 parameters, cross-entropy loss, Adam, batch 64. Plain JavaScript on Float32Arrays; no ML library, no native modules.

One epoch over all 60,000 training images took about 10 seconds on the laptop this was built on and reached 94.9% on the 10,000 test images. Ten epochs is about 98%.

| variable | default | what it does |
| --- | --- | --- |
| `PORT` | `3001` | bridge port; the Vite proxy in `vite.config.js` expects 3001 |
| `EPOCHS` | `10` | epochs per Start |
| `LEARNING_RATE` | `0.001` | initial learning rate |
| `TRAIN_LIMIT` | `0` | images per epoch, `0` = all 60,000. `TRAIN_LIMIT=3000` makes epochs take about a second |
| `AUTOSTART` | `1` | start training when the first dashboard connects; `AUTOSTART=0` waits for the Start button |
| `BATCH_SIZE` | `64` | mini-batch size |
| `MNIST_DIR` | `server/.data` | where the dataset is cached |

For a quick look:

```bash
TRAIN_LIMIT=3000 EPOCHS=5 npm run bridge
```

## The event contract

The dashboard and the bridge talk in twelve socket.io events, described on one page: [the training bridge socket contract](https://files.instinct.com/uthqnwn5p0dr-the-training-bridge-socket-contract).

- Server to client: `topology`, `status`, `training:update`, `weights`, `activations`, `predictions`, `predict:result`
- Client to server: `predict:request`, `training:start`, `training:pause`, `training:reset`, `config:update`

Per epoch the bridge sends `training:update`, then two `weights` messages (one hidden unit's 784 input weights reshaped to 28x28, then the whole 128x10 output matrix), then `activations` (128 values) and `predictions` (10 probabilities) for one fixed test image. A client that connects gets `topology`, `status` and the latest visual state, so a refresh or a dropped socket does not blank the panels.

Where the contract left a choice open, this build picks:

- **Port.** The contract's fallback was `http://localhost:5000`. `vite.config.js` already proxies `/socket.io` to `localhost:3001`, so the bridge listens on 3001 and the client connects to its own origin (through the proxy) unless `VITE_SOCKET_URL` is set. For a production build: `VITE_SOCKET_URL=http://localhost:3001 npm run build`.
- **Optimiser.** Adam at 1e-3, so the 1e-5 to 1e-1 slider has a sensible default in the middle.
- **Hidden unit in the heatmap.** The bridge picks the unit with the largest activation for the preview image and sends its index; the panel labels whatever it receives.

## What changed

Everything below is new or edited. Nothing else in the repo was touched.

| file | change |
| --- | --- |
| `src/hooks/useSocket.js` | was a stub that never called `io()`. Now opens one shared socket, keeps it across StrictMode remounts, and reports connected / reconnecting state. |
| `src/hooks/useTraining.js` | listens for all seven server events, exposes the training state plus `predict`, `startTraining`, `pauseTraining`, `resetTraining`, `setLearningRate`. Also exports `TrainingProvider`, so the panels share one set of listeners instead of one each. Loss history now replaces a repeated epoch instead of appending it, so a reconnect cannot duplicate a point. |
| `src/App.jsx` | wraps the dashboard in `TrainingProvider`. |
| `src/hooks/useCanvas.js` | was a stub returning `[]`. Now draws with pointer events and serialises 784 floats: crops to the ink, scales to 20x20, centres by mass, and inverts so ink is 1 and paper is 0. |
| `src/components/WeightHeatmap.jsx` | 8x8 hardcoded text grid -> 28x28 canvas heatmap of one hidden unit, plus a toggle for the 128x10 output layer, coloured by the payload's own min and max. |
| `src/components/ActivationViewer.jsx` | 8 hardcoded percentages -> 128 bars from `activations`, scaled to the peak. |
| `src/components/PredictionBars.jsx` | ten integers that summed to 94 -> real softmax probabilities with one decimal, predicted digit marked, and the panel switches to the drawing's answer after a Predict. |
| `src/components/NetworkTopology.jsx` | four fake layers -> three real layers from `topology`: a labelled block for 784 inputs, dot rows for 128 and 10, plus the parameter count. |
| `src/components/ControlPanel.jsx` | dead buttons -> `training:start` / `training:pause` / `training:reset`, an epochs field, and a log-scale learning-rate slider that also sends `config:update` while training. |
| `src/components/DigitCanvas.jsx` | static "8" -> a real 28x28 canvas with Clear and Predict, a disabled state until the bridge is ready, and the prediction under the drawing. |
| `src/App.css` | styles for the heatmap, activation strip, prediction bars, topology and canvas. |
| `server/model.js` | new: the 784-128-10 network, forward pass, backprop, Adam, evaluation. |
| `server/mnist.js` | new: downloads and parses the MNIST IDX files with `fetch`, `zlib` and `fs`, and caches them. |
| `server/trainer.js` | new: epochs, pause and resume mid-epoch, reset, the per-epoch payloads, and the snapshot a reconnecting client receives. |
| `server/bridge.js` | was a placeholder for "C++ TCP output". Now the socket layer: connection snapshot, the five client events, predict round trip. |
| `server/index.js` | keeps the port 3001 server, drops the ad-hoc `status` emit (the bridge sends it now) and prints how to connect. |
| `package.json` | adds `socket.io` 4.8.1 and the `bridge` script. |
| `.gitignore` | keeps `server/.data/` out of git. |
| `docs/dashboard.png` | the screenshot above. |

`node_modules` is committed in this repo, and it does not contain `socket.io` (only `socket.io-client`), which is why `npm install` is the first step.

## Checks that were run

- `npm run build` passes (Vite production build, 61 modules).
- The bridge boots, downloads and parses MNIST, and trains: one epoch over 60,000 images reached 94.9% test accuracy in about 10 seconds.
- Every server payload was asserted against the contract in a live socket session: layer sizes 784/128/10, 101,770 parameters, 784 weight values for the hidden preview, 1,280 for the output matrix, 128 non-negative activations, 10 probabilities summing to 1 within 1e-6, argmax matching `predicted`, 1-based epochs, `status` values inside the allowed set, and `predict:result` echoing `requestId`.
- The dashboard was opened in a headless browser: it connects through the Vite proxy, every panel fills with live data, and a digit drawn on the canvas came back as "Predicted 7 with 99.9% confidence" from a 6-epoch model.
- Pause, reset and `config:update` were exercised over the socket; reset returns the bridge to `ready` with a fresh network.
