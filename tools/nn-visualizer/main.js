import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/OrbitControls.js';
import { createTensor3, flattenTensor } from './tensor-utils.js';
import { encodeGameInputs } from './game-encoding.js?v=20261031-game-encoding-v1';
import { createSnapshotClient } from './snapshot-client.js?v=20261208-progressive-residual-output-v1';
import { loadTrainedModelWeights } from './model-weight-client.js?v=20261031-policy-conv1-v2';
import { createBoardInteraction } from './board-interaction.js?v=20261208-hole-plane-projection-v1';
import { createDemoData, calculateConvolutionOutput as calculateConvolution, validateResidualBlockPayload } from './model-data.js?v=20261031-policy-conv1-v2';
import { createLabelHelpers } from './labels.js?v=20261208-fix-sprite-render-hook-v1';
import { createBoardRenderer } from './renderer/board-renderer.js?v=20261108-immediate-link-rendering-v1';
import { createLinkEncodingDiagnostics } from './link-encoding-diagnostics.js';
import { createTensorRenderer } from './renderer/tensor-renderer.js?v=20261115-output-only-prediction-v1';

const BOARD_SIZE = 24;
const FILTER_COUNT = 48;
const DEMO_TRAJECTORY = 'L12 L8 O9 L17 H16 I14 J13 N9 Q10 K6 H12 O11 F7';

const COLORS = {
  input: 0x78c7f4,
  fixed: 0xc9cdd3,
  weight: 0x9b6848,
  bias: 0xf0c64b,
  output: 0x54d68b,
};

const viewport = document.querySelector('#viewport');
const loading = document.querySelector('#loading');
const status = document.querySelector('#status');

const scene = new THREE.Scene();
// Restore the night scene. Ambient illumination keeps standard-material
// objects equally bright throughout the deep network, regardless of camera
// distance or their orientation.
scene.background = new THREE.Color(0x0b1018);

const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 10000);
// Frame the boards, inputs, filter banks, and feature tensor together. Keep
// this preset shared with Reset camera so both views show the complete scene.
const INITIAL_CAMERA_POSITION = new THREE.Vector3(-50.94, 21.84, 35.21);
const INITIAL_CAMERA_TARGET = new THREE.Vector3(5.46, 0.36, 3.92);
camera.position.copy(INITIAL_CAMERA_POSITION);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
// A larger damping factor dissipates OrbitControls inertia more quickly after
// the pointer is released, while keeping rotation smooth during the drag.
// Dissipate the post-drag inertia quickly so the detailed residual banks
// can return without a long period of invisible-but-moving camera updates.
controls.dampingFactor = 0.3;
controls.target.copy(INITIAL_CAMERA_TARGET);

// AmbientLight has no positional or directional falloff: it illuminates
// every standard-material object uniformly across the full network depth.
scene.add(new THREE.AmbientLight(0xffffff, 1.65));

const activeStep = 'inputs';
let sceneGroup = new THREE.Group();
const annotationGroup = new THREE.Group();
annotationGroup.name = 'persistent-static-annotations';
const staticSceneGroup = new THREE.Group();
staticSceneGroup.name = 'persistent-static-board';
const inputStaticTensorGroup = new THREE.Group();
inputStaticTensorGroup.name = 'persistent-input-tensor-static';
const inputDynamicTensorGroup = new THREE.Group();
inputDynamicTensorGroup.name = 'persistent-input-tensor-dynamic';
const filterStaticGroup = new THREE.Group();
filterStaticGroup.name = 'persistent-filter-geometry';
// Must be initialized before createDemoData({ BOARD_SIZE, FILTER_COUNT, encodeGameInputs }), which calls createSampleGame().
let backendSnapshot = null;
const demoModel = createDemoData({ BOARD_SIZE, FILTER_COUNT, encodeGameInputs });
let data = demoModel;
let modelWeightStatus = 'Using generated demo weights.';
const residualBlockWeightCache = new Map();
let selectedResidualBlockIndex = 0;
let residualSelectionPending = false;
let cachedOutput = null;
const convolutionOutputCache = new WeakMap();
const residualOutputCache = new WeakMap();
let gameMoves = [];
let gamePly = 0;
let gameLoaded = false;
let interactiveMovePending = false;
let currentPlayerName = "Black";
let residualBlock0Output = null;
let residualBlock0OutputError = null;
let residualBlockLastOutput = null;

scene.add(staticSceneGroup);
scene.add(inputStaticTensorGroup);
scene.add(inputDynamicTensorGroup);
scene.add(filterStaticGroup);
scene.add(sceneGroup);
scene.add(annotationGroup);

// Temporary baseline instrumentation for the performance work. This is
// observational only: it does not alter scene construction or game state.
const nnPerf = {
  enabled: false,
  samples: [],
  record(label, metrics) {
    if (!this.enabled) return null;
    const sample = { at: new Date().toISOString(), label, ...metrics };
    this.samples.push(sample);
    console.debug('[NN perf]', sample);
    return sample;
  },
  report() {
    console.table(this.samples.map(({ at, ...sample }) => sample));
    return this.samples.slice();
  },
  reset() {
    this.samples = [];
    console.info('[NN perf] Samples cleared.');
  },
};
window.nnPerf = nnPerf;

// Record browser main-thread tasks that can delay fetch promise callbacks even
// when Chrome's Network panel shows that the response has already arrived.
if (typeof PerformanceObserver !== 'undefined' &&
    PerformanceObserver.supportedEntryTypes?.includes('longtask')) {
  try {
    const longTaskObserver = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        nnPerf.record('mainThreadLongTask', {
          startMs: Number(entry.startTime.toFixed(2)),
          durationMs: Number(entry.duration.toFixed(2)),
          attribution: (entry.attribution || []).map(item => ({
            name: item.name,
            entryType: item.entryType,
            containerType: item.containerType,
          })),
        });
      }
    });
    longTaskObserver.observe({ type: 'longtask', buffered: true });
  } catch (error) {
    console.warn('[NN perf] Long-task observation unavailable:', error);
  }
}

const { requestSnapshot, requestPosition, requestResidualProgress } = createSnapshotClient({
  recordPerf: (label, metrics) => nnPerf.record(label, metrics),
});

async function playInteractiveMove(coordinate) {
  if (!gameLoaded || interactiveMovePending) return;
  const operationId = gameOperationRequest;

  // Clicking after navigating backward branches from that position and drops
  // the old future, just as editing the trajectory would.
  const nextMoves = gameMoves.slice(0, gamePly).concat(coordinate);
  interactiveMovePending = true;
  try {
    // This single snapshot both validates the move and supplies the board and
    // input tensors. Render it immediately; neural activations are requested
    // separately in the background by loadGamePosition().
    const snapshot = await requestSnapshot(nextMoves);
    if (operationId !== gameOperationRequest) return;
    gameMoves = nextMoves;
    trajectoryEditor.value = gameMoves.join(' ');
    appliedTrajectory = trajectoryEditor.value.trim();
    updateApplyButtonState();
    await loadGamePosition(gameMoves.length, { snapshot });
    if (operationId !== gameOperationRequest) return;
    status.textContent = 'Played ' + coordinate + '. ' + currentPlayerName.toLowerCase() +
      ' to move; board and input tensors updated.';
  } catch (error) {
    if (operationId !== gameOperationRequest) return;
    status.textContent = 'Cannot play ' + coordinate + ': ' + error.message;
  } finally {
    interactiveMovePending = false;
    if (operationId === gameOperationRequest) updateGameNavigation();
  }
}


function countSceneObjects(root) {
  const counts = { objects: 0, meshes: 0, instancedMeshes: 0, sprites: 0, geometries: 0, materials: 0 };
  const geometries = new Set();
  const materials = new Set();
  root.traverse((object) => {
    counts.objects += 1;
    if (object.isMesh) {
      counts.meshes += 1;
      if (object.isInstancedMesh) counts.instancedMeshes += 1;
      if (object.geometry) geometries.add(object.geometry);
      for (const material of (Array.isArray(object.material) ? object.material : [object.material])) {
        if (material) materials.add(material);
      }
    }
    if (object.isSprite) {
      counts.sprites += 1;
      for (const material of (Array.isArray(object.material) ? object.material : [object.material])) {
        if (material) materials.add(material);
      }
    }
  });
  counts.geometries = geometries.size;
  counts.materials = materials.size;
  return counts;
}

const cubeGeometry = new THREE.BoxGeometry(1, 1, 1);
const { addLabel, addRichLabel, addFormulaLabel, addMoveColumnLabel, beginFrame: beginLabelFrame, setBigLabelsVisible } = createLabelHelpers(THREE, () => sceneGroup);
const { addLabel: addStaticLabel, addRichLabel: addStaticRichLabel, setBigLabelsVisible: setStaticBigLabelsVisible } =
  createLabelHelpers(THREE, () => staticSceneGroup);
const {
  addLabel: addAnnotationLabel,
  addFormulaLabel: addAnnotationFormulaLabel,
  setBigLabelsVisible: setAnnotationBigLabelsVisible,
} = createLabelHelpers(THREE, () => annotationGroup);

/**
 * Convert a [row][column][channel] tensor into channel-major order.
 * The cube renderer iterates channels first, then rows and columns.
 */

function calculateConvolutionOutput() {
  const source = data.snapshot || data;
  if (data.snapshot && convolutionOutputCache.has(source)) return convolutionOutputCache.get(source);
  if (cachedOutput && cachedOutput.source === source) return cachedOutput.tensor;
  const tensor = calculateConvolution({ data, BOARD_SIZE, FILTER_COUNT, createTensor3 });
  if (data.snapshot) convolutionOutputCache.set(source, tensor);
  cachedOutput = { source, tensor };
  return tensor;
}

function clearSceneGroup() {
  scene.remove(sceneGroup);

  // Most board geometry is recreated for each position. Dispose each unique
  // geometry once so renderer.info.memory.geometries does not grow on every
  // navigation. The shared tensor cube geometry must remain alive.
  const geometriesToDispose = new Set();
  sceneGroup.traverse((object) => {
    if (object.isSprite) {
      // Label sprites/materials are pooled and reused by labels.js. Disposing
      // them here would invalidate the shared textures and defeat the pool.
      if (!object.userData.pooledLabel) {
        if (object.material.map) object.material.map.dispose();
        object.material.dispose();
      }
    } else if (object.isMesh) {
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      for (const material of materials) {
        if (material?.map) material.map.dispose();
        material?.dispose();
      }

      if (object.geometry && object.geometry !== cubeGeometry) {
        geometriesToDispose.add(object.geometry);
      }
    }
  });

  geometriesToDispose.forEach((geometry) => geometry.dispose());

  sceneGroup = new THREE.Group();
  scene.add(sceneGroup);
}

function createSampleGame() {
  if (backendSnapshot) {
    return {
      moves: backendSnapshot.moves,
      pegs: backendSnapshot.board.pegs,
      links: backendSnapshot.board.links,
      nextPlayer: backendSnapshot.next_player,
    };
  }
  const moves = [];
  const pegs=[]; const links=[]; let turn=1;
  for (const move of moves) {
    const col=move.charCodeAt(0)-65, row=Number(move.slice(1))-1;
    const next={row,col,player:turn};
    for (const peg of pegs) {
      if (peg.player!==turn) continue;
      const dr=Math.abs(peg.row-row), dc=Math.abs(peg.col-col);
      if ((dr===1&&dc===2)||(dr===2&&dc===1)) links.push({from:peg,to:next,player:turn});
    }
    pegs.push(next); turn=1-turn;
  }
  return {moves,pegs,links,nextPlayer:turn};
}


const { drawSampleBoard, drawEffectiveBoard } = createBoardRenderer({
  THREE,
  getSceneGroup: () => sceneGroup,
  getStaticSceneGroup: () => staticSceneGroup,
  addStaticLabel,
  addStaticRichLabel,
  addMoveColumnLabel,
  BOARD_SIZE,
  addLabel,
  addRichLabel,
  createSampleGame,
  getData: () => data,
});

const { logLinkEncodingDiagnostic, logFullInputTensorValidation } =
  createLinkEncodingDiagnostics({ BOARD_SIZE, createTensor3 });


/**
 * Print a source-of-truth diagnostic for the link input blades.
 * The effective board is drawn from game.links; the blades are drawn from
 * data.links after canonicalization and the input-cell shift. Comparing both
 * lists makes channel-label, transpose, and one-cell-offset errors visible.
 */



const {
  drawInputs, drawFilters, drawOutput, setResidualFiltersVisible,
  setShowIntermediateResidualBlocks, getBlock20CameraOffset, getCompactBlock20CameraOffset,
  setSelectedResidualBlock, pickResidualBlock,
} = createTensorRenderer({
    THREE, BOARD_SIZE, FILTER_COUNT, COLORS, cubeGeometry, flattenTensor,
    createTensor3, getSceneGroup: () => sceneGroup, getData: () => data,
    getInputStaticGroup: () => inputStaticTensorGroup,
    getInputDynamicGroup: () => inputDynamicTensorGroup,
    getFilterStaticGroup: () => filterStaticGroup,
    getAnnotationGroup: () => annotationGroup,
    createSampleGame, getBackendSnapshot: () => backendSnapshot,
    drawSampleBoard, drawEffectiveBoard,
    logLinkEncodingDiagnostic, logFullInputTensorValidation,
    calculateConvolutionOutput, addLabel, addFormulaLabel,
    getColorTanhA: () => 0,
    addAnnotationLabel, addAnnotationFormulaLabel,
  });

// Render only when the scene or camera changes. OrbitControls emits "change"
// during damping as well, so scheduling another frame from that event keeps
// inertia smooth without a permanent requestAnimationFrame loop.
let renderFramePending = false;
function requestRender() {
  if (renderFramePending) return;
  renderFramePending = true;
  requestAnimationFrame(() => {
    renderFramePending = false;
    controls.update();
    renderer.render(scene, camera);
  });
}

function renderStep() {
  const renderStarted = performance.now();
  staticSceneGroup.visible = true;
  inputStaticTensorGroup.visible = true;
  inputDynamicTensorGroup.visible = true;
  filterStaticGroup.visible = true;
  // Reset the label pool before detaching the previous scene; labels are
  // reattached from the pool as the new scene is constructed.
  beginLabelFrame();
  const clearStarted = renderStarted;
  clearSceneGroup();
  const clearMs = performance.now() - clearStarted;

  const drawStarted = performance.now();
  const info = drawInputs();
  const drawMs = performance.now() - drawStarted;

  document.querySelector('#view-title').textContent = info.title;
  document.querySelector('#view-description').textContent = info.description;
  document.querySelector('#tensor-shape').textContent = info.shape;
  document.querySelector('#value-range').textContent = info.range;
  document.querySelector('#cube-count').textContent = info.count;


  loading.style.display = 'none';

  requestRender();

  if (nnPerf.enabled) {
  const objects = countSceneObjects(sceneGroup);
  nnPerf.record('renderStep', {
    step: activeStep,
    ply: gameLoaded ? gamePly : null,
    moves: gameMoves.length,
    clearMs: Number(clearMs.toFixed(2)),
    drawMs: Number(drawMs.toFixed(2)),
    totalMs: Number((performance.now() - renderStarted).toFixed(2)),
    ...objects,
    persistentInputStatic: countSceneObjects(inputStaticTensorGroup),
    persistentInputDynamic: countSceneObjects(inputDynamicTensorGroup),
    persistentFilterGeometry: countSceneObjects(filterStaticGroup),
  });

  // Read renderer.info after the requested on-demand frame.
  requestAnimationFrame(() => {
    nnPerf.record('renderFrameStats', {
      step: activeStep,
      ply: gameLoaded ? gamePly : null,
      moves: gameMoves.length,
      drawCalls: renderer.info.render.calls,
      triangles: renderer.info.render.triangles,
      rendererGeometries: renderer.info.memory.geometries,
      rendererTextures: renderer.info.memory.textures,
    });
  });
  }
}

async function loadTrainedLinkWeights() {
  modelWeightStatus = await loadTrainedModelWeights({
    demoModel,
    filterCount: FILTER_COUNT,
    residualBlockWeightCache,
    onInitialResidualBlock: (weights) => {
      selectedResidualBlockIndex = 0;
      setSelectedResidualBlock(0, weights);
    },
    onInitialLastResidualBlock: (weights) => {
      setSelectedResidualBlock(data.residualBlockCount - 1, weights);
    },
  });
}
async function selectResidualBlock(blockIndex) {
  if (residualSelectionPending || blockIndex === selectedResidualBlockIndex) return;
  if (blockIndex < 0 || blockIndex >= Number(data.residualBlockCount || 1)) return;
  residualSelectionPending = true;
  status.textContent = 'Loading residual block ' + blockIndex + '…';
  try {
    let weights = residualBlockWeightCache.get(blockIndex);
    if (!weights) {
      const response = await fetch('/api/residual-block?index=' + encodeURIComponent(blockIndex), {
        cache: 'no-store',
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || response.statusText);
      weights = validateResidualBlockPayload(payload, blockIndex, FILTER_COUNT);
      residualBlockWeightCache.set(blockIndex, weights);
      // Bound memory usage while retaining the initial block and recent choices.
      while (residualBlockWeightCache.size > 4) {
        const oldest = residualBlockWeightCache.keys().next().value;
        if (oldest === 0 || oldest === blockIndex) {
          const next = [...residualBlockWeightCache.keys()].find((key) => key !== 0 && key !== blockIndex);
          if (next === undefined) break;
          residualBlockWeightCache.delete(next);
        } else {
          residualBlockWeightCache.delete(oldest);
        }
      }
    }
    selectedResidualBlockIndex = blockIndex;
    setSelectedResidualBlock(blockIndex, weights);
    renderStep();
    status.textContent = 'Showing residual block ' + blockIndex + ' (both convolutions).';
  } catch (error) {
    status.textContent = 'Could not load residual block ' + blockIndex + ': ' + error.message;
  } finally {
    residualSelectionPending = false;
  }
}

function updateCameraCoordinates() {
  const readout = document.querySelector('#camera-coordinates');
  if (!readout) return;
  const fmt = (v) => v.toFixed(2);
  readout.textContent =
    'Camera  x ' + fmt(camera.position.x) + '  y ' + fmt(camera.position.y) + '  z ' + fmt(camera.position.z) +
    '\nTarget  x ' + fmt(controls.target.x) + '  y ' + fmt(controls.target.y) + '  z ' + fmt(controls.target.z);
}

// Hide the dense residual weight cubes during camera interaction, then
// restore them after OrbitControls has finished its damping motion. The
// simpler first-layer banks and all tensor/board geometry remain visible.
let residualRestoreTimer = null;
function deferResidualFilterRestore() {
  if (residualRestoreTimer !== null) clearTimeout(residualRestoreTimer);
  residualRestoreTimer = setTimeout(() => {
    setResidualFiltersVisible(true);
    residualRestoreTimer = null;
    requestRender();
  }, 180);
}
controls.addEventListener('start', () => {
  if (residualRestoreTimer !== null) {
    clearTimeout(residualRestoreTimer);
    residualRestoreTimer = null;
  }
  setResidualFiltersVisible(false);
  requestRender();
});
controls.addEventListener('change', () => {
  updateCameraCoordinates();
  requestRender();
});
// OrbitControls accumulates pointer/wheel input and applies it in update().
// Invalidate a frame on input so update() can consume that change; its "change"
// event then schedules further frames while damping is still moving the camera.
renderer.domElement.addEventListener('pointerdown', requestRender);
renderer.domElement.addEventListener('pointermove', requestRender);
renderer.domElement.addEventListener('wheel', requestRender, { passive: true });
// OrbitControls emits "change" throughout damping, not just while the user is
// dragging. Do not restart the visibility timer on every such frame: that can
// postpone the residual banks for seconds after motion is no longer noticeable.
controls.addEventListener('end', deferResidualFilterRestore);

let lastCameraPreset = null;
function setCameraPreset(position, target) {
  lastCameraPreset = null;
  camera.position.set(position[0], position[1], position[2]);
  controls.target.set(target[0], target[1], target[2]);
  controls.update();
  updateCameraCoordinates();
  requestRender();
}

function resetCamera() {
  lastCameraPreset = null;
  camera.position.copy(INITIAL_CAMERA_POSITION);
  controls.target.copy(INITIAL_CAMERA_TARGET);
  controls.update();
  updateCameraCoordinates();
  requestRender();
}


// --- Camera fly-through recording -----------------------------------------
let flythroughActive = false;
let flythroughRecorder = null;
let flythroughChunks = [];

const flythroughWaypoints = () => {
  const block20Offset = getBlock20CameraOffset();
  const compactBlock20Offset = getCompactBlock20CameraOffset();
  return [
    { name: 'Deep NN front', position: INITIAL_CAMERA_POSITION.toArray(), target: INITIAL_CAMERA_TARGET.toArray() },
    { name: 'Deep NN side', position: [-74.89, 29.90, 94.31], target: [451.70, -57.60, -235.78] },
    { name: 'Twixt board', position: [-42.02, 1.34, -0.73], target: [1.00, -1.00, -0.00] },
    { name: 'Canonical board', position: [-27.83, 1.27, -0.51], target: [1.04, -0.30, -0.02] },
    { name: 'Input front', position: [-25.10, 23.78, -3.62], target: [6.28, 1.20, -3.19] },
    { name: 'Input top', position: [-1.65, 28.72, -1.83], target: [4.81, -2.66, -1.77] },
    { name: 'Residual block 1', position: [45.85, 23.42, -39.95], target: [45.99, -0.37, 7.98] },
    { name: 'Residual block 20', position: [95.63 + block20Offset, 17.58, -35.62], target: [95.46 + block20Offset, -16.98, 31.31] },
    { name: 'Policy Conv', position: [1016.67 - compactBlock20Offset, 16.17, -27.11], target: [1016.51 - compactBlock20Offset, -14.66, 32.61] },
    { name: 'Output', position: [152.88, 0.82, -8.79], target: [189.27, -2.02, 8.15] },
  ];
};

function waitForFlythroughFrame() {
  return new Promise(resolve => requestAnimationFrame(resolve));
}

async function animateCameraTo(position, target, durationMs) {
  const startPosition = camera.position.clone();
  const startTarget = controls.target.clone();
  const endPosition = new THREE.Vector3(...position);
  const endTarget = new THREE.Vector3(...target);
  const startedAt = performance.now();

  while (flythroughActive) {
    const progress = Math.min(1, (performance.now() - startedAt) / durationMs);
    const eased = progress * progress * (3 - 2 * progress);
    camera.position.lerpVectors(startPosition, endPosition, eased);
    controls.target.lerpVectors(startTarget, endTarget, eased);
    controls.update();
    updateCameraCoordinates();
    requestRender();
    if (progress >= 1) break;
    await waitForFlythroughFrame();
  }
}

async function startFlythroughRecording() {
  if (flythroughActive) return;
  if (!renderer.domElement.captureStream || typeof MediaRecorder === 'undefined') {
    status.textContent = 'This browser does not support canvas video recording.';
    return;
  }

  // Force the full 20-block layout before computing downstream camera offsets.
  const intermediateToggle = document.querySelector('#toggle-residual-blocks-2-19');
  intermediateToggle.checked = true;
  setShowIntermediateResidualBlocks(true);
  renderStep();

  const stream = renderer.domElement.captureStream(30);
  const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
    .find(type => MediaRecorder.isTypeSupported(type));
  if (!mimeType) {
    stream.getTracks().forEach(track => track.stop());
    status.textContent = 'This browser cannot encode WebM video.';
    return;
  }

  flythroughChunks = [];
  flythroughRecorder = new MediaRecorder(stream, { mimeType });
  flythroughRecorder.addEventListener('dataavailable', event => {
    if (event.data && event.data.size) flythroughChunks.push(event.data);
  });
  flythroughRecorder.addEventListener('stop', () => {
    stream.getTracks().forEach(track => track.stop());
    if (flythroughChunks.length) {
      const blob = new Blob(flythroughChunks, { type: mimeType });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'twixtbot-network-flythrough.webm';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      status.textContent = 'Fly-through recording saved as twixtbot-network-flythrough.webm.';
    }
    flythroughRecorder = null;
    flythroughChunks = [];
    document.querySelector('#record-flythrough').disabled = false;
    document.querySelector('#stop-flythrough').disabled = true;
  });

  flythroughActive = true;
  controls.enabled = false;
  controls.enableDamping = false;
  document.querySelector('#record-flythrough').disabled = true;
  document.querySelector('#stop-flythrough').disabled = false;
  status.textContent = 'Recording network fly-through…';
  flythroughRecorder.start(250);

  try {
    for (const waypoint of flythroughWaypoints()) {
      if (!flythroughActive) break;
      status.textContent = 'Recording · ' + waypoint.name;
      await animateCameraTo(waypoint.position, waypoint.target, 1400);
      if (!flythroughActive) break;
      // Hold each preset long enough to read its structures and labels.
      const pauseUntil = performance.now() + 1100;
      while (flythroughActive && performance.now() < pauseUntil) {
        requestRender();
        await waitForFlythroughFrame();
      }
    }
  } finally {
    flythroughActive = false;
    controls.enabled = true;
    controls.enableDamping = true;
    if (flythroughRecorder && flythroughRecorder.state !== 'inactive') {
      flythroughRecorder.stop();
    }
  }
}

function stopFlythroughRecording() {
  if (!flythroughActive) return;
  flythroughActive = false;
  status.textContent = 'Stopping fly-through recording…';
  if (flythroughRecorder && flythroughRecorder.state !== 'inactive') {
    flythroughRecorder.stop();
  }
}

document.querySelector('#record-flythrough').addEventListener('click', startFlythroughRecording);
document.querySelector('#stop-flythrough').addEventListener('click', stopFlythroughRecording);
// --------------------------------------------------------------------------

function resizeRenderer() {
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;

  if (!width || !height) return;

  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  requestRender();
}

createBoardInteraction({
  THREE,
  boardSize: BOARD_SIZE,
  camera,
  controls,
  canvas: renderer.domElement,
  isEnabled: () => activeStep === 'inputs' && gameLoaded && !interactiveMovePending,
  onBoardMove: playInteractiveMove,
  onSceneClick: (event) => {
    const residualBlockIndex = pickResidualBlock(event, camera, renderer.domElement);
    if (residualBlockIndex === null) return false;
    selectResidualBlock(residualBlockIndex);
    return true;
  },
});


document.querySelector('#demo-button').addEventListener('click', async () => {
  trajectoryEditor.value = DEMO_TRAJECTORY;
  await loadTrajectoryFromEditor(true);
  if (gameLoaded) {
    appliedTrajectory = trajectoryEditor.value.trim();
    updateApplyButtonState();
    // Loading a game changes the position, not the user's camera view.
    status.textContent = 'Demo game loaded at the end of the trajectory.';
  }
});
const trajectoryEditor = document.querySelector('#trajectory');
const applyChangesButton = document.querySelector('#apply-changes');
let appliedTrajectory = trajectoryEditor.value.trim();
function updateApplyButtonState() {
  const changed = trajectoryEditor.value.trim() !== appliedTrajectory;
  applyChangesButton.disabled = !changed;
  applyChangesButton.setAttribute('aria-disabled', String(!changed));
}
trajectoryEditor.addEventListener('input', updateApplyButtonState);
updateApplyButtonState();
applyChangesButton.addEventListener('click', async () => {
  if (applyChangesButton.disabled) return;
  await loadTrajectoryFromEditor(true);
  if (gameLoaded) {
    appliedTrajectory = trajectoryEditor.value.trim();
    updateApplyButtonState();
  }
});

async function loadGamePosition(ply, { snapshot: suppliedSnapshot = null } = {}) {
  // A position request may still be in flight when Reset Game or another
  // navigation action starts. Only the newest request may update the scene;
  // otherwise an older response can restore pegs after the board was cleared.
  const requestId = ++positionLoadRequest;
  const loadStarted = performance.now();
  const requestStarted = performance.now();
  // Rebuild the authoritative backend position from the move prefix. This
  // makes Back an undo and Forward a redo, including captures/links and the
  // model's perspective-dependent input encoding.
  const deferredResidualOutput = Boolean(suppliedSnapshot && demoModel.weights.residualBlock0);
  const position = suppliedSnapshot
    ? { snapshot: suppliedSnapshot, residualBlock0Output: null, residualBlockLastOutput: null }
    : (demoModel.weights.residualBlock0
      ? await requestPosition(gameMoves.slice(0, ply))
      : { snapshot: await requestSnapshot(gameMoves.slice(0, ply)), residualBlock0Output: null });
  const requestWaitMs = performance.now() - requestStarted;
  if (requestId !== positionLoadRequest) {
    nnPerf.record('discardStalePosition', {
      ply,
      requestId,
      latestRequestId: positionLoadRequest,
    });
    return false;
  }
  const result = position.snapshot;
  const stateSetupStarted = performance.now();
  backendSnapshot = result;
  currentPlayerName = result.next_player === 1 ? 'Red' : 'Black';

  data = {
    snapshot: result,
    pegs: result.tensors.pegs,
    links: result.tensors.links,
    locations: result.tensors.locations,
    weights: demoModel.weights,
    bias: demoModel.bias,
    isDemo: false,
    linkConvMetadata: demoModel.linkConvMetadata,
    pegConvMetadata: demoModel.pegConvMetadata,
    locationConvMetadata: demoModel.locationConvMetadata,
    primaryBn: demoModel.primaryBn,
    policyBn: demoModel.policyBn,
    residualBlock0Output: null,
    residualBlockLastOutput: null,
    residualBlockCount: demoModel.residualBlockCount,
  };

  gamePly = ply;
  gameLoaded = true;
  const stateSetupMs = performance.now() - stateSetupStarted;
  const residualValidationStarted = performance.now();
  residualBlock0Output = null;
  residualBlockLastOutput = null;
  residualBlock0OutputError = null;
  if (demoModel.weights.residualBlock0 && position.residualBlock0Output) {
    const residualStarted = performance.now();
    try {
      const outputPayload = position.residualBlock0Output;
      const values = outputPayload.values;
      if (outputPayload.shape?.join('x') !== '24x24x48' ||
          !Array.isArray(values) || values.length !== 24 ||
          values.some(row => !Array.isArray(row) || row.length !== 24 ||
            row.some(cell => !Array.isArray(cell) || cell.length !== 48 ||
              cell.some(value => !Number.isFinite(Number(value)))))) {
        throw new Error('The backend returned an invalid 24×24×48 output tensor.');
      }
      residualBlock0Output = values;
      data.residualBlock0Output = values;
      const finalPayload = position.residualBlockLastOutput;
      if (finalPayload?.shape?.join('x') === '24x24x48' &&
          Array.isArray(finalPayload.values) && finalPayload.values.length === 24 &&
          finalPayload.values.every(row => Array.isArray(row) && row.length === 24 &&
            row.every(cell => Array.isArray(cell) && cell.length === 48 &&
              cell.every(value => Number.isFinite(Number(value)))))) {
        residualBlockLastOutput = finalPayload.values;
        data.residualBlockLastOutput = finalPayload.values;
      }
    } catch (error) {
      residualBlock0OutputError = error.message;
      console.error('[NN visualizer] Could not calculate residual block 0 output:', error);
    } finally {
      nnPerf.record('positionResidualValidation', {
        ply,
        cacheHit: false,
        fetchMs: 0,
        bodyMs: 0,
        jsonParseMs: 0,
        validationMs: Number((performance.now() - residualStarted).toFixed(2)),
        responseBytes: position.responseBytes || 0,
        wireResponseBytes: position.wireResponseBytes || 0,
        totalMs: Number((performance.now() - residualStarted).toFixed(2)),
        failed: Boolean(residualBlock0OutputError),
        includedInPositionRequest: true,
      });
    }
  }
  const residualValidationMs = performance.now() - residualValidationStarted;
  // Update the move list and controls before rebuilding the heavier 3D scene.
  // This keeps the game UI in sync as soon as the validated snapshot is applied.
  const navigationStarted = performance.now();
  updateGameNavigation();
  status.textContent = 'Game position ' + gamePly + '/' + gameMoves.length +
    '. Next player: ' + result.next_player_name +
    (residualBlock0OutputError ? ' | Residual block 1 output unavailable: ' + residualBlock0OutputError : '') +
    '. Board and input tensors updated. ' + modelWeightStatus;
  const navigationAndStatusMs = performance.now() - navigationStarted;

  // Rebuild whichever visualization is currently selected, not just Inputs.
  // Keep the camera and selected tab stable while the board/tensors change.
  const renderStarted = performance.now();
  renderStep();
  const renderStepCallMs = performance.now() - renderStarted;
  nnPerf.record('loadGamePosition', {
    ply,
    moves: gameMoves.length,
    requestWaitMs: Number(requestWaitMs.toFixed(2)),
    stateSetupMs: Number(stateSetupMs.toFixed(2)),
    residualValidationMs: Number(residualValidationMs.toFixed(2)),
    renderStepCallMs: Number(renderStepCallMs.toFixed(2)),
    navigationAndStatusMs: Number(navigationAndStatusMs.toFixed(2)),
    totalMs: Number((performance.now() - loadStarted).toFixed(2)),
    snapshotSupplied: Boolean(suppliedSnapshot),
  });

  // The board, input tensors, and move list are now visible. Calculate the
  // first residual activation independently so the full /api/position request
  // (which recomputes the snapshot and every residual block) is unnecessary.
  if (deferredResidualOutput) {
    const activationStarted = performance.now();
    requestResidualProgress(suppliedSnapshot.tensors, (stage, outputPayload) => {
      if (requestId !== positionLoadRequest) return;
      const values = outputPayload?.values;
      if (outputPayload?.shape?.join('x') !== '24x24x48' ||
          !Array.isArray(values) || values.length !== 24 ||
          values.some(row => !Array.isArray(row) || row.length !== 24 ||
            row.some(cell => !Array.isArray(cell) || cell.length !== 48 ||
              cell.some(value => !Number.isFinite(Number(value)))))) {
        throw new Error('The backend returned an invalid 24×24×48 output tensor for stage ' + stage + '.');
      }

      if (stage === 'first') {
        residualBlock0Output = values;
        data.residualBlock0Output = values;
      } else {
        residualBlockLastOutput = values;
        data.residualBlockLastOutput = values;
      }
      renderStep();
      nnPerf.record('progressiveResidualRender', {
        ply,
        stage,
        totalMs: Number((performance.now() - activationStarted).toFixed(2)),
      });
    }).catch((error) => {
      if (requestId !== positionLoadRequest) return;
      residualBlock0OutputError = error.message;
      console.error('[NN visualizer] Could not calculate progressive residual outputs:', error);
      status.textContent = 'Board updated; residual network output unavailable: ' + error.message;
    });
  }
}

function updateGameNavigation() {
  document.querySelector('#game-start').disabled = !gameLoaded || gamePly <= 0;
  document.querySelector('#game-back').disabled = !gameLoaded || gamePly <= 0;
  document.querySelector('#game-forward').disabled = !gameLoaded || gamePly >= gameMoves.length;
  document.querySelector('#game-end').disabled = !gameLoaded || gamePly >= gameMoves.length;
  const positionLabel = document.querySelector('#game-position');
  if (!gameLoaded) {
    positionLabel.textContent = 'No game loaded';
  } else {
    const player = currentPlayerName.toLowerCase() === 'red' ? 'red' : 'black';
    positionLabel.innerHTML =
      'Move ' + gamePly + ': ' +
      (gamePly ? gameMoves[gamePly - 1].toUpperCase() : '—') + '<br>' +
      (player === 'red'
        ? '<span style="color:#ff4545">red</span> to move'
        : 'black to move');
  }
}

let navigationRequest = 0;
let positionLoadRequest = 0;
let gameOperationRequest = 0;
async function navigateGame(delta) {
  if (!gameLoaded) return;
  const ply = Math.max(0, Math.min(gameMoves.length, gamePly + delta));
  if (ply === gamePly) return;

  const requestId = ++navigationRequest;
  document.querySelector('#game-start').disabled = true;
  document.querySelector('#game-back').disabled = true;
  document.querySelector('#game-forward').disabled = true;
  document.querySelector('#game-end').disabled = true;
  try {
    await loadGamePosition(ply);
  } catch (error) {
    status.textContent = 'Could not step through game: ' + error.message;
  } finally {
    // Ignore stale responses if the user clicked quickly in succession.
    if (requestId === navigationRequest) updateGameNavigation();
  }
}
async function loadTrajectoryFromEditor(showEnd = false) {
  const operationId = gameOperationRequest;
  const moves = document.querySelector('#trajectory').value
    .split(/[\s,]+/)
    .map((move) => move.trim())
    .filter(Boolean);
  if (moves.length > 500) {
    status.textContent = 'At most 500 moves are accepted.';
    return;
  }

  try {
    // Validate the entire trajectory before changing the active game.
    await requestSnapshot(moves);
    if (operationId !== gameOperationRequest) return;
    gameMoves = moves;
    gamePly = 0;
    gameLoaded = true;
    // Always load the backend's real position at the selected ply. In
    // particular, ply 0 must use the empty-board tensors from NetInputs,
    // not the generated demo tensors (which contain illustrative values).
    await loadGamePosition(showEnd ? gameMoves.length : 0);
    if (operationId !== gameOperationRequest) return;
    status.textContent = showEnd
      ? 'Demo game loaded at the end of the trajectory. ' + modelWeightStatus
      : 'Trajectory loaded at the starting position. ' + modelWeightStatus;
  } catch (error) {
    if (operationId !== gameOperationRequest) return;
    gameLoaded = false;
    updateGameNavigation();
    status.textContent = 'Could not load trajectory: ' + error.message;
  }
}

document.querySelector('#reset-game').addEventListener('click', async () => {
  // Invalidate pending game edits and navigation responses, then load the
  // authoritative empty backend position so all three input tensors refresh.
  navigationRequest += 1;
  gameOperationRequest += 1;
  interactiveMovePending = false;
  gameLoaded = false;
  gamePly = 0;
  gameMoves = [];
  trajectoryEditor.value = '';
  appliedTrajectory = '';
  updateApplyButtonState();
  document.querySelector('#reset-game').disabled = true;
  try {
    await loadGamePosition(0);
    status.textContent = 'Game reset. Empty-board inputs loaded. ' + modelWeightStatus;
  } catch (error) {
    status.textContent = 'Could not reset game: ' + error.message;
  } finally {
    document.querySelector('#reset-game').disabled = false;
    updateGameNavigation();
  }
});

document.querySelector('#game-start').addEventListener('click', () => navigateGame(-gamePly));
document.querySelector('#game-back').addEventListener('click', () => navigateGame(-1));
document.querySelector('#game-forward').addEventListener('click', () => navigateGame(1));
document.querySelector('#game-end').addEventListener('click', () => navigateGame(gameMoves.length - gamePly));
document.querySelector('#t1-file').addEventListener('change',async(event)=>{const file=event.target.files&&event.target.files[0];if(!file)return;try{const response=await fetch('/api/t1',{method:'POST',headers:{'Content-Type':'text/plain; charset=utf-8'},body:await file.text()});const result=await response.json();if(!response.ok)throw new Error(result.error||response.statusText);gameMoves=result.moves;document.querySelector('#trajectory').value=gameMoves.join(' ');appliedTrajectory=trajectoryEditor.value.trim();updateApplyButtonState();await loadGamePosition(gameMoves.length);status.textContent='Loaded '+file.name+'. '+status.textContent;}catch(error){status.textContent='Could not load T1 game: '+error.message;}finally{event.target.value='';}});
document.querySelector('#toggle-explanation').addEventListener('click', () => {
  const layout = document.querySelector('.app-layout');
  const collapsed = layout.classList.toggle('explanation-collapsed');
  document.querySelector('#toggle-explanation').textContent = collapsed ? '›' : '‹';
  document.querySelector('#toggle-explanation').setAttribute('aria-label', collapsed ? 'Expand explanation panel' : 'Collapse explanation panel');
  document.querySelector('#toggle-explanation').title = collapsed ? 'Expand explanation panel' : 'Collapse explanation panel';
  // Resize the renderer after the grid has changed so the canvas matches its panel.
  requestAnimationFrame(resizeRenderer);
});
document.querySelector('#reset-camera').addEventListener('click', resetCamera);
document.querySelector('#camera-deep-nn-side').addEventListener('click', () => setCameraPreset(
  [-74.89, 29.90, 94.31],
  [451.70, -57.60, -235.78],
));
document.querySelector('#camera-input-board').addEventListener('click', () => setCameraPreset(
  [-42.02, 1.34, -0.73], [1.00, -1.00, -0.00],
));
document.querySelector('#camera-effective-board').addEventListener('click', () => setCameraPreset(
  [-27.83, 1.27, -0.51], [1.04, -0.30, -0.02],
));
document.querySelector('#camera-input-front').addEventListener('click', () => setCameraPreset(
  [-25.10, 23.78, -3.62], [6.28, 1.20, -3.19],
));
document.querySelector('#camera-input-top').addEventListener('click', () => setCameraPreset(
  [-1.65, 28.72, -1.83], [4.81, -2.66, -1.77],
));
document.querySelector('#camera-residual-block').addEventListener('click', () => setCameraPreset(
  [45.85, 23.42, -39.95], [45.99, -0.37, 7.98],
));
function setResidualBlock20CameraPreset() {
  const offset = getBlock20CameraOffset();
  setCameraPreset(
    [95.63 + offset, 17.58, -35.62],
    [95.46 + offset, -16.98, 31.31],
  );
  lastCameraPreset = 'residual-block-20';
}
document.querySelector('#camera-residual-block-20').addEventListener('click', setResidualBlock20CameraPreset);
function setPolicyConv1CameraPreset() {
  // Keep the policy camera aligned with block 20 when intermediate blocks
  // are collapsed; both the output anchor and camera use the compact layout.
  const offset = getCompactBlock20CameraOffset();
  setCameraPreset(
    [1016.67 - offset, 16.17, -27.11],
    [1016.51 - offset, -14.66, 32.61],
  );
  lastCameraPreset = 'policy-conv1';
}
document.querySelector('#camera-policy-conv1').addEventListener('click', setPolicyConv1CameraPreset);
document.querySelector('#camera-output').addEventListener('click', () => setCameraPreset(
  [152.88, 0.82, -8.79],
  [189.27, -2.02, 8.15],
));
document.querySelector('#toggle-residual-blocks-2-19').addEventListener('change', (event) => {
  setShowIntermediateResidualBlocks(event.target.checked);
  renderStep();
  // Keep either downstream camera preset aligned with the compact/expanded
  // residual stack after its layout changes.
  if (lastCameraPreset === 'residual-block-20') setResidualBlock20CameraPreset();
  else if (lastCameraPreset === 'policy-conv1') setPolicyConv1CameraPreset();
});
const bigLabelsToggle = document.querySelector('#toggle-big-labels');
bigLabelsToggle.addEventListener('change', () => {
  setBigLabelsVisible(bigLabelsToggle.checked);
  setStaticBigLabelsVisible(bigLabelsToggle.checked);
  setAnnotationBigLabelsVisible(bigLabelsToggle.checked);
  requestRender();
});
window.addEventListener('resize', resizeRenderer);

async function initializeVisualizer() {
  // Load the trained peg, link, and location convolution weights before rendering.
  await loadTrainedLinkWeights();
  resizeRenderer();
  updateCameraCoordinates();
  renderStep();
  updateGameNavigation();
  requestRender();
  // Start with the demo game fully played out at the end of its trajectory.
  await loadTrajectoryFromEditor(true);
  if (gameLoaded) {
    appliedTrajectory = trajectoryEditor.value.trim();
    updateApplyButtonState();
  }
}
initializeVisualizer();
