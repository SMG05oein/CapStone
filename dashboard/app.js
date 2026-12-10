const API = "";

const els = {
  prev: document.getElementById("prev-btn"),
  next: document.getElementById("next-btn"),
  status: document.getElementById("play-status"),
  pos: document.getElementById("frame-pos"),
  timeline: document.getElementById("timeline"),
  hazard: document.getElementById("band-hazard"),
  nav: document.getElementById("band-nav"),
  hazardCode: document.getElementById("hazard-code"),
  hazardBody: document.getElementById("hazard-body"),
  navCode: document.getElementById("nav-code"),
  navBody: document.getElementById("nav-body"),
  steps: [...document.querySelectorAll(".step")],
  frameImg: document.getElementById("frame-img"),
  frameChip: document.getElementById("frame-chip"),
  frameGuide: document.getElementById("frame-guide"),
  frameCaption: document.getElementById("frame-caption"),
  stage: document.querySelector(".viewfinder__stage"),
};

/** @type {{frames: any[]} | null} */
let pack = null;
let index = -1; // -1 = not started

function unlockStep(name) {
  const step = els.steps.find((s) => s.dataset.step === name);
  if (step) step.dataset.locked = "false";
}

function unlockPipeline() {
  unlockStep("edge");
  unlockStep("pi");
  unlockStep("split");
}

function setHazard(code, body, active) {
  els.hazard.dataset.active = active ? "true" : "false";
  els.hazardCode.textContent = code;
  els.hazardBody.textContent = body;
}

function setNav(code, body, active) {
  els.nav.dataset.active = active ? "true" : "false";
  els.navCode.textContent = code;
  els.navBody.textContent = body;
}

function pushFeed(kind, text) {
  const li = document.createElement("li");
  li.className = "feed__item";
  li.dataset.channel = kind;
  li.innerHTML = `<span class="feed__t">${kind}</span><span>${text}</span>`;
  els.timeline.prepend(li);
}

function showFrame(imageUrl, guide, caption) {
  if (!imageUrl) return;
  els.stage.dataset.hasFrame = "true";
  els.frameImg.dataset.ready = "false";
  els.frameImg.onload = () => {
    els.frameImg.dataset.ready = "true";
  };
  els.frameImg.src = imageUrl;
  els.frameImg.alt = caption || "dataset 데모 프레임";
  els.frameCaption.textContent = caption || imageUrl;
  if (guide) {
    els.frameChip.hidden = false;
    els.frameChip.dataset.guide = guide;
    els.frameGuide.textContent = guide;
  }
}

function updateChrome() {
  const total = pack?.frames?.length || 7;
  const human = index < 0 ? 0 : index + 1;
  els.pos.textContent = `${human} / ${total}`;
  els.prev.disabled = index <= 0;
  els.next.disabled = !pack || !pack.frames?.length || index >= pack.frames.length - 1;
  if (index < 0) {
    els.next.disabled = !pack || !pack.frames?.length;
    els.next.textContent = "시작 →";
  } else if (index >= (pack?.frames?.length || 0) - 1) {
    els.next.textContent = "다음 →";
  } else {
    els.next.textContent = "다음 →";
  }
}

async function postAlert(hazard) {
  if (!hazard?.status) return;
  try {
    await fetch(`${API}/api/v1/alerts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        device_id: "demo_edge_01",
        status: hazard.status,
        obstacle_type: hazard.obstacle_type ?? null,
        confidence: hazard.confidence ?? null,
        distance_level: hazard.distance_level ?? "WARNING",
        detail: "dataset step demo",
      }),
    });
  } catch {
    /* UI still steps */
  }
}

async function applyFrame(i) {
  if (!pack?.frames?.[i]) return;
  index = i;
  const frame = pack.frames[i];
  unlockPipeline();
  showFrame(frame.image, frame.guide, frame.caption);

  setNav(frame.guide || "GUIDE", frame.nav_text || "", true);
  const hz = frame.hazard || {};
  const active = hz.status === "ALERT";
  setHazard(hz.status || "IDLE", hz.text || "", active);
  await postAlert(hz);

  pushFeed(
    frame.kind || "frame",
    `<span class="badge-synth">DATASET</span> #${frame.id} · ${frame.guide} · ${frame.caption}`,
  );
  els.status.textContent = `프레임 ${frame.id}/${pack.frames.length} · ${frame.kind}`;
  updateChrome();
}

function go(delta) {
  if (!pack?.frames?.length) return;
  if (index < 0 && delta > 0) {
    applyFrame(0);
    return;
  }
  const next = index + delta;
  if (next < 0 || next >= pack.frames.length) return;
  applyFrame(next);
}

async function pingHealth() {
  try {
    const res = await fetch(`${API}/api/v1/health`);
    if (!res.ok) throw new Error("health");
    const data = await res.json();
    const c = data.counts || {};
    els.status.textContent = `Pi mock · 점자 ${c.tactile ?? "?"} · 그외 ${c.other ?? "?"} · 수동 스텝`;
    return true;
  } catch {
    els.status.textContent = "파일로 열림 · mock host 필요 (python dashboard/mock_pi_host.py)";
    return false;
  }
}

async function loadPack() {
  const res = await fetch(`${API}/api/v1/demo/script`);
  if (!res.ok) throw new Error("script");
  return await res.json();
}

async function init() {
  await pingHealth();
  try {
    pack = await loadPack();
    const c = pack.counts || {};
    els.status.textContent = `준비 · 점자 ${c.tactile ?? 0} + 그외 ${c.other ?? 0} · 다음으로 넘기세요`;
    els.frameCaption.textContent = pack.source || "dataset pack";
  } catch {
    pack = null;
    els.status.textContent = "팩 로드 실패 · mock host를 켜세요";
  }
  updateChrome();
}

els.prev.addEventListener("click", () => go(-1));
els.next.addEventListener("click", () => go(1));

window.addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight" || e.key === " ") {
    e.preventDefault();
    go(1);
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    go(-1);
  }
});

init();
