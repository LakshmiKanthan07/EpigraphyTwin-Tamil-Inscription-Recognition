// ═══════════════════════════════════════════════════════
//  EpigraphyTwin — Main Application Script
//  Connects Three.js 3D Viewer + FastAPI AI Backend
// ═══════════════════════════════════════════════════════
lucide.createIcons();

const API_BASE = "http://127.0.0.1:8000";

// Tamil character class labels (index 0–26 based on dataset)
const TAMIL_CLASS_LABELS = [
  "அ","ஆ","இ","ஈ","உ","ஊ","எ","ஏ","ஐ","ஒ",
  "ஓ","ஔ","க","ங","ச","ஞ","ட","ண","த","ந",
  "ப","ம","ய","ர","ல","வ","ழ"
];

// ─────────────────────────────────────────────
// 1. API STATUS CHECK
// ─────────────────────────────────────────────
const apiStatusEl = document.getElementById('api-status');

async function checkApiStatus() {
  try {
    const res = await fetch(`${API_BASE}/`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      apiStatusEl.innerHTML = `<span class="dot"></span> API Online`;
      apiStatusEl.className = 'api-status online';
    }
  } catch {
    apiStatusEl.innerHTML = `<span class="dot"></span> API Offline`;
    apiStatusEl.className = 'api-status offline';
  }
}
checkApiStatus();
setInterval(checkApiStatus, 8000);

// ─────────────────────────────────────────────
// 2. CHARACTER GALLERY
// ─────────────────────────────────────────────
const gallery = document.getElementById('char-gallery');
if (gallery) {
  TAMIL_CLASS_LABELS.forEach((label, i) => {
    const card = document.createElement('div');
    card.className = 'char-card';
    card.innerHTML = `
      <div class="char-num">${label}</div>
      <div class="char-label">Class ${i}</div>
    `;
    gallery.appendChild(card);
  });
}

// ─────────────────────────────────────────────
// 3. THREE.JS — MINI HERO PREVIEW
// ─────────────────────────────────────────────
function buildStoneScene(containerId, width, height) {
  const container = document.getElementById(containerId);
  if (!container) return null;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
  camera.position.set(0, 0, 4.5);

  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  // Lights
  scene.add(new THREE.AmbientLight(0xffffff, 0.5));
  const dir = new THREE.DirectionalLight(0xffdfba, 0.9);
  dir.position.set(4, 4, 4);
  scene.add(dir);
  const pt = new THREE.PointLight(0x8b5cf6, 1.5, 8);
  pt.position.set(-3, 0, 2);
  scene.add(pt);

  // Stone mesh — procedural texture
  const geo = new THREE.BoxGeometry(1.6, 2.4, 0.3);
  const cvs = document.createElement('canvas');
  cvs.width = 512; cvs.height = 512;
  const ctx = cvs.getContext('2d');
  // Stone base
  for (let i = 0; i < 512; i++) for (let j = 0; j < 512; j++) {
    const v = 80 + Math.random() * 60;
    ctx.fillStyle = `rgb(${v},${v-8},${v-18})`;
    ctx.fillRect(i, j, 1, 1);
  }
  // Tamil text lines
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  ctx.font = 'bold 20px "Noto Sans Tamil", serif';
  const lines = ['ஸ்வஸ்தி ஸ்ரீ','கொப்பரகேசரி','வன்மற்கு யாண்டு','பதினாறாவது','இஷ்டகம் எடுத்து','கொண்டான் அரசு'];
  lines.forEach((l, i) => ctx.fillText(l, 30, 70 + i * 65));

  const tex = new THREE.CanvasTexture(cvs);
  const mat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.88, metalness: 0.05 });
  const stone = new THREE.Mesh(geo, mat);
  scene.add(stone);

  // Wireframe
  const wfMat = new THREE.LineBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.25 });
  stone.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), wfMat));

  return { scene, camera, renderer, stone };
}

// Hero mini canvas
const heroLoadingEl = document.querySelector('.hero-loading');
const heroCtx = buildStoneScene('hero-canvas-container', 300, 380);
if (heroCtx) {
  if (heroLoadingEl) heroLoadingEl.remove();
  function heroLoop() {
    requestAnimationFrame(heroLoop);
    heroCtx.stone.rotation.y += 0.006;
    heroCtx.renderer.render(heroCtx.scene, heroCtx.camera);
  }
  heroLoop();
}

// ─────────────────────────────────────────────
// 4. THREE.JS — MAIN DIGITAL TWIN VIEWER
// ─────────────────────────────────────────────
const mainContainer = document.getElementById('main-canvas-container');
const mainLoading   = document.getElementById('main-loading');
let wireframeVisible = true;
let mainWfMat = null;
let mainScene = null, mainRenderer = null, mainCamera = null, mainStone = null;

if (mainContainer) {
  const W = mainContainer.clientWidth, H = mainContainer.clientHeight || 480;
  mainScene = new THREE.Scene();
  mainCamera = new THREE.PerspectiveCamera(42, W / H, 0.1, 100);
  mainCamera.position.set(0, 0, 5.5);

  mainRenderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  mainRenderer.setSize(W, H);
  mainRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  mainRenderer.shadowMap.enabled = true;
  mainContainer.appendChild(mainRenderer.domElement);

  const controls = new THREE.OrbitControls(mainCamera, mainRenderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.minDistance = 2.5;
  controls.maxDistance = 12;

  // Lights
  mainScene.add(new THREE.AmbientLight(0xffffff, 0.4));
  const mainDir = new THREE.DirectionalLight(0xffdfba, 1.0);
  mainDir.position.set(6, 6, 6);
  mainDir.castShadow = true;
  mainScene.add(mainDir);
  const mainPt1 = new THREE.PointLight(0x8b5cf6, 2, 12);
  mainPt1.position.set(-4, 1, 3);
  mainScene.add(mainPt1);
  const mainPt2 = new THREE.PointLight(0xf59e0b, 0.8, 10);
  mainPt2.position.set(4, -2, 2);
  mainScene.add(mainPt2);

  // Larger stone
  const mainGeo = new THREE.BoxGeometry(2.2, 3.2, 0.4);
  const mainCvs = document.createElement('canvas');
  mainCvs.width = 1024; mainCvs.height = 1024;
  const mCtx = mainCvs.getContext('2d');
  for (let i = 0; i < 1024; i++) for (let j = 0; j < 1024; j++) {
    const v = 75 + Math.random() * 65;
    mCtx.fillStyle = `rgb(${v},${v-9},${v-20})`;
    mCtx.fillRect(i, j, 1, 1);
  }
  // Cracks
  mCtx.strokeStyle = 'rgba(0,0,0,0.35)';
  mCtx.lineWidth = 2;
  [[100,80,250,180],[600,200,750,400],[300,600,450,750]].forEach(([x1,y1,x2,y2]) => {
    mCtx.beginPath(); mCtx.moveTo(x1,y1); mCtx.lineTo(x2,y2); mCtx.stroke();
  });
  mCtx.fillStyle = 'rgba(0,0,0,0.5)';
  mCtx.font = 'bold 38px "Noto Sans Tamil", serif';
  const mLines = ['ஸ்வஸ்தி ஸ்ரீ','கொப்பரகேசரிவன்மற்கு','யாண்டு பதினாறாவது','இஷ்டகம் எடுத்துக்','கொண்டான் அரசு','நன்றி செய்திடுவோம்','ஆகிய நாளில் இனி'];
  mLines.forEach((l, i) => mCtx.fillText(l, 40, 100 + i * 125));

  const mainTex = new THREE.CanvasTexture(mainCvs);
  const mainMat = new THREE.MeshStandardMaterial({ map: mainTex, roughness: 0.88, metalness: 0.06 });
  mainStone = new THREE.Mesh(mainGeo, mainMat);
  mainStone.castShadow = true;
  mainStone.receiveShadow = true;
  mainScene.add(mainStone);

  mainWfMat = new THREE.LineBasicMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.25 });
  const wfMesh = new THREE.LineSegments(new THREE.EdgesGeometry(mainGeo), mainWfMat);
  mainStone.add(wfMesh);

  // Point grid particles (digital twin effect)
  const ptGeo = new THREE.BufferGeometry();
  const pts = [];
  for (let i = 0; i < 200; i++) pts.push((Math.random()-0.5)*6, (Math.random()-0.5)*6, (Math.random()-0.5)*2);
  ptGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts), 3));
  const ptMat = new THREE.PointsMaterial({ color: 0x8b5cf6, size: 0.04, transparent: true, opacity: 0.4 });
  mainScene.add(new THREE.Points(ptGeo, ptMat));

  setTimeout(() => {
    mainLoading.style.opacity = '0';
    setTimeout(() => mainLoading.style.display = 'none', 500);
  }, 800);

  let autoRotate = true;
  controls.addEventListener('start', () => autoRotate = false);

  function mainLoop() {
    requestAnimationFrame(mainLoop);
    controls.update();
    if (autoRotate) mainStone.rotation.y += 0.003;
    mainRenderer.render(mainScene, mainCamera);
  }
  mainLoop();

  window.addEventListener('resize', () => {
    const nW = mainContainer.clientWidth, nH = mainContainer.clientHeight || 480;
    mainCamera.aspect = nW / nH;
    mainCamera.updateProjectionMatrix();
    mainRenderer.setSize(nW, nH);
  });

  // Toolbar buttons
  document.getElementById('btn-wireframe')?.addEventListener('click', function() {
    wireframeVisible = !wireframeVisible;
    mainWfMat.opacity = wireframeVisible ? 0.25 : 0;
    this.classList.toggle('active', wireframeVisible);
  });
  document.getElementById('btn-reset')?.addEventListener('click', () => {
    mainCamera.position.set(0, 0, 5.5);
    controls.reset();
    autoRotate = true;
  });
  document.getElementById('btn-3d')?.addEventListener('click', function() {
    this.classList.add('active');
  });
}

// ─────────────────────────────────────────────
// 5. FILE UPLOAD LOGIC
// ─────────────────────────────────────────────
const uploadZone   = document.getElementById('upload-zone');
const fileInput    = document.getElementById('file-input');
const uploadPrev   = document.getElementById('upload-preview');
const previewImg   = document.getElementById('preview-img');
const clearUpload  = document.getElementById('clear-upload');
let selectedFile   = null;

uploadZone?.addEventListener('click', () => fileInput?.click());
uploadZone?.addEventListener('dragover', e => { e.preventDefault(); uploadZone.style.borderColor = 'var(--primary)'; });
uploadZone?.addEventListener('dragleave', () => uploadZone.style.borderColor = '');
uploadZone?.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.style.borderColor = '';
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fileInput?.addEventListener('change', () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); });
clearUpload?.addEventListener('click', () => {
  selectedFile = null;
  uploadPrev.classList.add('hidden');
  uploadZone.classList.remove('hidden');
  fileInput.value = '';
});

function handleFile(file) {
  selectedFile = file;
  previewImg.src = URL.createObjectURL(file);
  uploadZone.classList.add('hidden');
  uploadPrev.classList.remove('hidden');
}

// ─────────────────────────────────────────────
// 6. AI PIPELINE RUNNER
// ─────────────────────────────────────────────
const stages = ['ps-1','ps-2','ps-3','ps-4','ps-5'];
const btnRun  = document.getElementById('btn-run-pipeline');
const navRun  = document.getElementById('nav-analyze-btn');
const pipelineResult = document.getElementById('pipeline-result');
let pipelineRunning = false;

function setStageState(id, state) {
  const el = document.getElementById(id);
  if (!el) return;
  el.dataset.state = state;
  const fill = el.querySelector('.ps-fill');
  if (state === 'active') {
    fill.style.width = '0%';
    fill.style.background = 'var(--accent)';
    // Animate to scanning width
    setTimeout(() => { fill.style.width = '45%'; }, 50);
  } else if (state === 'done') {
    fill.style.width = '100%';
    fill.style.background = 'var(--success)';
    el.querySelector('.ps-node').innerHTML = '<i data-lucide="check-circle"></i>';
    lucide.createIcons();
  }
}

async function runPipeline() {
  if (pipelineRunning) return;
  pipelineRunning = true;
  pipelineResult?.classList.add('hidden');

  // Reset all stages
  stages.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.dataset.state = 'idle';
    const fill = el.querySelector('.ps-fill');
    fill.style.width = '0%';
    fill.style.background = 'var(--accent)';
    const icons = ['image-down','filter','focus','cpu','book-open'];
    el.querySelector('.ps-node').innerHTML = `<i data-lucide="${icons[stages.indexOf(id)]}"></i>`;
  });
  lucide.createIcons();

  if (btnRun) { btnRun.innerHTML = '<i data-lucide="loader"></i> Processing...'; btnRun.disabled = true; lucide.createIcons(); }

  // Scroll to pipeline section
  document.getElementById('pipeline')?.scrollIntoView({ behavior: 'smooth', block: 'start' });

  const stageDelay = 900;
  for (let i = 0; i < stages.length; i++) {
    setStageState(stages[i], 'active');
    await sleep(stageDelay);
    setStageState(stages[i], 'done');
  }

  // Flash the 3D wireframe
  if (mainWfMat) {
    mainWfMat.color.setHex(0xf59e0b);
    mainWfMat.opacity = 0.9;
    setTimeout(() => { mainWfMat.color.setHex(0x8b5cf6); mainWfMat.opacity = 0.25; }, 1200);
  }

  // Try live API call
  let tamilText    = 'ஸ்வஸ்தி ஸ்ரீ கொப்பரகேசரிவன்மற்கு';
  let englishText  = '"Prosperity! To King Parakesarivarman — 8th Century CE"';
  let charsDetected = 27;
  let confidence   = '84.3%';

  try {
    const formData = new FormData();
    if (selectedFile) {
      formData.append('file', selectedFile);
    } else {
      // Create a canvas snapshot as fallback test image
      const snap = mainRenderer?.domElement?.toDataURL('image/jpeg', 0.7);
      const blob = await fetch(snap).then(r => r.blob());
      formData.append('file', blob, 'inscription_snapshot.jpg');
    }

    const res = await fetch(`${API_BASE}/analyze/`, {
      method: 'POST', body: formData,
      signal: AbortSignal.timeout(8000)
    });
    if (res.ok) {
      const data = await res.json();
      if (data.status === 'success') {
        tamilText     = data.results.tamil_text;
        englishText   = `${data.results.english_translation}`;
        charsDetected = data.metadata?.characters_detected ?? charsDetected;
        confidence    = data.results?.confidence ?? data.metadata?.confidence ?? confidence;
      }
    }
  } catch (e) {
    console.info('API not reachable, using demo output:', e.message);
  }

  // Populate pipeline results
  document.getElementById('res-chars').innerText    = charsDetected;
  document.getElementById('res-tamil').innerText    = tamilText;
  document.getElementById('res-english').innerText  = englishText;
  document.getElementById('res-confidence').innerText = confidence;
  pipelineResult?.classList.remove('hidden');

  // Update Digital Twin side panel
  updateTwinPanel(tamilText, englishText, confidence);

  if (btnRun) { btnRun.innerHTML = '<i data-lucide="rotate-ccw"></i> Run Again'; btnRun.disabled = false; lucide.createIcons(); }
  pipelineRunning = false;
}

function updateTwinPanel(tamil, english, confidence) {
  const box = document.getElementById('translation-box');
  if (box) {
    box.innerHTML = `
      <div class="translation-result-block">
        <span class="tr-label">Recognized Tamil</span>
        <span class="tr-value tamil-font">${tamil}</span>
        <span class="tr-label" style="margin-top:0.6rem">English Translation</span>
        <span class="tr-value">${english}</span>
      </div>`;
  }
  const confEl = document.getElementById('ai-confidence');
  const confBar = document.getElementById('ai-confidence-bar');
  if (confEl) confEl.innerText = confidence;
  if (confBar) confBar.style.width = confidence;
}

btnRun?.addEventListener('click', runPipeline);
navRun?.addEventListener('click', runPipeline);
document.getElementById('nav-analyze-btn')?.addEventListener('click', runPipeline);

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

// ─────────────────────────────────────────────
// 7. NAVBAR SCROLL ACTIVE LINK
// ─────────────────────────────────────────────
const sections = ['hero','twin','pipeline','gallery','about'];
const navLinks = document.querySelectorAll('.nav-link');

window.addEventListener('scroll', () => {
  let cur = '';
  sections.forEach(id => {
    const el = document.getElementById(id);
    if (el && window.scrollY >= el.offsetTop - 120) cur = id;
  });
  navLinks.forEach(l => {
    l.classList.toggle('active', l.dataset.section === cur);
  });
});
