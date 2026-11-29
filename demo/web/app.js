// ToneMatch 페달 데모 — serve.py가 주는 manifest.json과 /bundle/ 음원을 읽어 그림
"use strict";

// ---------- 페달 모양 정의 (노브 순서는 실물 페달 배치 기준) ----------
const PEDALS = {
  "808_scream":     { name: "Ibanez TS808", kind: "오버드라이브", style: "ts",    body: "#3f8d4f", knobs: [["overdrive", "DRIVE"], ["tone", "TONE", true], ["level", "LEVEL"]] },
  "b_drive":        { name: "BOSS BD-2",    kind: "오버드라이브", style: "boss",  body: "#2c6fca", model: "BD-2", sub: "Blues Driver", knobs: [["level", "LEVEL"], ["tone", "TONE"], ["gain", "GAIN"]] },
  "o_drive":        { name: "BOSS OD-1",    kind: "오버드라이브", style: "boss",  body: "#f0c419", dark: true, model: "OD-1", sub: "OverDrive", knobs: [["level", "LEVEL"], ["overdrive", "OVER DRIVE"]] },
  "one_distortion": { name: "BOSS DS-1",    kind: "디스토션",     style: "boss",  body: "#ef7a1c", model: "DS-1", sub: "Distortion", knobs: [["tone", "TONE"], ["level", "LEVEL"], ["distortion", "DIST"]] },
  "bat_distortion": { name: "ProCo RAT",    kind: "디스토션",     style: "rat",   body: "#1d1d20", knobs: [["distortion", "DISTORTION"], ["filter", "FILTER"], ["volume", "VOLUME"]] },
  "f_fuzz":         { name: "Fuzz Face",    kind: "퍼즈",         style: "round", body: "#c4262e", knobs: [["volume", "VOLUME"], ["fuzz", "FUZZ"]] },
  "m_fuzz":         { name: "EHX Big Muff", kind: "퍼즈",         style: "muff",  body: "#d3d6db", dark: true, knobs: [["volume", "VOLUME"], ["tone", "TONE"], ["sustain", "SUSTAIN"]] },
};

// 0% = 7시, 50% = 12시, 100% = 5시 (30분 단위) — app_service.py의 pct_to_clock과 같은 규칙
function pctToClock(pct) {
  pct = Math.max(0, Math.min(100, +pct));
  const half = Math.round((7 + 10 * pct / 100) * 2);
  let h = Math.floor(half / 2);
  if (h > 12) h -= 12;
  return half % 2 ? `${h}시 반` : `${h}시`;
}
const pctToAngle = (pct) => -150 + 300 * Math.max(0, Math.min(100, +pct)) / 100;

function crunchDesc(db) {
  if (db < 3) return "앰프는 클린";
  if (db < 8) return "앰프 게인 살짝 (크런치)";
  return "앰프 게인 꽤 올림 (크런치)";
}

// ---------- SVG 그리기 ----------
let uidSeq = 0;
function knob(x, y, r, pct, label, ink, clockInk) {
  const ticks = [];
  for (let i = 0; i <= 10; i++) {
    const a = (-150 + 30 * i) * Math.PI / 180;
    const r1 = r + 4, r2 = r + (i % 5 === 0 ? 9 : 7);
    ticks.push(`<line x1="${x + r1 * Math.sin(a)}" y1="${y - r1 * Math.cos(a)}" x2="${x + r2 * Math.sin(a)}" y2="${y - r2 * Math.cos(a)}" stroke="${ink}" stroke-opacity=".55" stroke-width="1.4"/>`);
  }
  return `
    ${ticks.join("")}
    <circle cx="${x}" cy="${y + 2}" r="${r}" fill="#000" opacity=".45"/>
    <g class="knob-rot" data-angle="${pctToAngle(pct)}" style="transform: rotate(-150deg)">
      <circle cx="${x}" cy="${y}" r="${r}" fill="url(#kg)" stroke="#050505" stroke-width="1.5"/>
      <circle cx="${x}" cy="${y}" r="${r * 0.62}" fill="none" stroke="#ffffff14"/>
      <line x1="${x}" y1="${y - r + 3}" x2="${x}" y2="${y - r * 0.35}" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
    </g>
    <text x="${x}" y="${y + r + 20}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${ink}" letter-spacing=".5">${label}</text>
    <text x="${x}" y="${y + r + 35}" text-anchor="middle" font-size="12" font-weight="800" fill="${clockInk}">${pctToClock(pct)}</text>`;
}

function knobRow(spec, values, y, ink, clockInk, xs) {
  const n = spec.knobs.length;
  const pos = xs || (n === 2 ? [72, 148] : [52, 110, 168]);
  return spec.knobs.map(([key, label, small], i) =>
    knob(pos[i], y, small ? 15 : 20, values[key] ?? 50, label, ink, clockInk)).join("");
}

function defs(id) {
  return `<defs>
    <radialGradient id="kg" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#4a4a4f"/><stop offset=".6" stop-color="#1a1a1d"/><stop offset="1" stop-color="#0a0a0b"/></radialGradient>
    <linearGradient id="sh${id}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".22"/><stop offset=".45" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".25"/></linearGradient>
    <radialGradient id="fs${id}" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#f4f4f4"/><stop offset=".5" stop-color="#9a9da3"/><stop offset="1" stop-color="#4b4e54"/></radialGradient>
  </defs>`;
}
const screws = (pts) => pts.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4" fill="#0003"/><circle cx="${x}" cy="${y}" r="3" fill="#c9ccd2"/><line x1="${x - 2}" y1="${y}" x2="${x + 2}" y2="${y}" stroke="#555" stroke-width=".8"/>`).join("");
const footswitch = (id, x, y) => `<circle cx="${x}" cy="${y + 2}" r="17" fill="#0007"/><circle cx="${x}" cy="${y}" r="16" fill="url(#fs${id})" stroke="#2a2c30"/><circle cx="${x}" cy="${y}" r="9" fill="none" stroke="#ffffff55"/>`;
const led = (x, y) => `<circle cx="${x}" cy="${y}" r="5.5" fill="#000" opacity=".5"/><circle class="led" cx="${x}" cy="${y}" r="4.5" fill="#4a1010"/>`;

function pedalSVG(drive, values) {
  const s = PEDALS[drive];
  const id = ++uidSeq;
  const W = 220, H = 330;
  let body = "";
  if (s.style === "ts") {
    body = `
      <rect x="12" y="8" width="196" height="314" rx="18" fill="${s.body}"/>
      <rect x="12" y="8" width="196" height="314" rx="18" fill="url(#sh${id})"/>
      ${knobRow(s, values, 62, "#f3ecd2", "#fff6c9", [55, 110, 165])}
      ${led(110, 128)}
      <text x="110" y="160" text-anchor="middle" font-size="15" font-style="italic" font-weight="700" fill="#f3ecd2">Ibanez</text>
      <text x="110" y="192" text-anchor="middle" font-size="30" font-weight="900" fill="#f3ecd2" letter-spacing="1">TS808</text>
      <text x="110" y="210" text-anchor="middle" font-size="10" font-weight="700" fill="#f3ecd2" letter-spacing="2">TUBE SCREAMER</text>
      <rect x="34" y="226" width="152" height="84" rx="10" fill="#2f6e3c"/>
      <rect x="34" y="226" width="152" height="84" rx="10" fill="url(#sh${id})"/>
      ${[0, 1, 2, 3, 4, 5].map((i) => `<line x1="50" y1="${242 + i * 11}" x2="170" y2="${242 + i * 11}" stroke="#00000033" stroke-width="2"/>`).join("")}`;
  } else if (s.style === "boss") {
    const ink = s.dark ? "#1b1b1b" : "#ffffff";
    body = `
      <rect x="12" y="8" width="196" height="314" rx="14" fill="${s.body}"/>
      <rect x="12" y="8" width="196" height="314" rx="14" fill="url(#sh${id})"/>
      ${knobRow(s, values, 56, ink, s.dark ? "#000" : "#fff7cc")}
      ${led(36, 128)}<text x="48" y="132" font-size="8" font-weight="700" fill="${ink}" opacity=".8">CHECK</text>
      <line x1="20" y1="142" x2="200" y2="142" stroke="#0005" stroke-width="2"/>
      <rect x="40" y="152" width="140" height="40" rx="4" fill="#0000" stroke="${ink}" stroke-opacity=".6"/>
      <text x="110" y="170" text-anchor="middle" font-size="12" font-weight="700" fill="${ink}">${s.sub}</text>
      <text x="110" y="186" text-anchor="middle" font-size="15" font-weight="900" fill="${ink}">${s.model}</text>
      <rect x="22" y="220" width="176" height="92" rx="8" fill="#151515"/>
      ${[0, 1, 2, 3, 4].map((i) => `<line x1="36" y1="${236 + i * 10}" x2="184" y2="${236 + i * 10}" stroke="#2c2c2c" stroke-width="3"/>`).join("")}
      <text x="110" y="300" text-anchor="middle" font-size="22" font-weight="900" fill="#fff" letter-spacing="1">BOSS</text>`;
  } else if (s.style === "rat") {
    body = `
      <rect x="12" y="8" width="196" height="314" rx="10" fill="${s.body}"/>
      <rect x="12" y="8" width="196" height="314" rx="10" fill="url(#sh${id})"/>
      ${screws([[26, 22], [194, 22], [26, 308], [194, 308]])}
      ${knobRow(s, values, 62, "#e8e8e8", "#fff6c9")}
      <text x="110" y="150" text-anchor="middle" font-size="12" font-weight="700" fill="#e8e8e8" letter-spacing="1">ProCo</text>
      <text x="110" y="210" text-anchor="middle" font-size="64" font-weight="900" font-style="italic" fill="#f4f4f4" letter-spacing="-2">RAT</text>
      ${led(110, 236)}
      ${footswitch(id, 110, 278)}`;
  } else if (s.style === "round") {
    body = `
      <circle cx="110" cy="168" r="104" fill="${s.body}"/>
      <circle cx="110" cy="168" r="104" fill="url(#sh${id})"/>
      <circle cx="110" cy="168" r="96" fill="none" stroke="#0003" stroke-width="2"/>
      ${knobRow(s, values, 112, "#fff", "#fff6c9", [74, 146])}
      <text x="110" y="200" text-anchor="middle" font-size="27" font-weight="900" font-style="italic" fill="#fff">Fuzz Face</text>
      <text x="110" y="216" text-anchor="middle" font-size="9" font-weight="700" fill="#fff" opacity=".85" letter-spacing="1.5">DALLAS ARBITER</text>
      ${led(110, 60)}
      ${footswitch(id, 110, 244)}`;
  } else if (s.style === "muff") {
    body = `
      <rect x="6" y="8" width="208" height="314" rx="8" fill="${s.body}"/>
      <rect x="6" y="8" width="208" height="314" rx="8" fill="url(#sh${id})"/>
      ${screws([[20, 22], [200, 22], [20, 308], [200, 308]])}
      ${knobRow(s, values, 62, "#1b1b1b", "#000")}
      <text x="110" y="148" text-anchor="middle" font-size="10" font-weight="700" fill="#1b1b1b" letter-spacing="1.5">ELECTRO-HARMONIX</text>
      <text x="110" y="192" text-anchor="middle" font-size="40" font-weight="900" fill="#c4262e" font-style="italic">Big Muff</text>
      <text x="110" y="214" text-anchor="middle" font-size="14" font-weight="800" fill="#1b1b1b">π</text>
      ${led(110, 236)}
      ${footswitch(id, 110, 278)}`;
  }
  return `<svg class="pedal-svg" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="Pretendard, Arial, sans-serif">${defs(id)}${body}</svg>`;
}

function ampSVG(db) {
  const pct = Math.max(0, Math.min(100, (db / 15) * 100));
  return `<svg viewBox="0 0 34 34"><defs><radialGradient id="kg" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#4a4a4f"/><stop offset="1" stop-color="#0a0a0b"/></radialGradient></defs>
    <g class="knob-rot" data-angle="${pctToAngle(pct)}" style="transform: rotate(-150deg)">
      <circle cx="17" cy="17" r="13" fill="url(#kg)" stroke="#000"/>
      <line x1="17" y1="6" x2="17" y2="12" stroke="#f5c542" stroke-width="2.5" stroke-linecap="round"/>
    </g></svg>`;
}

// ---------- 상태 ----------
const $ = (id) => document.getElementById(id);
const audio = $("audio");
const state = { manifest: null, items: new Map(), cur: null, dry: 0, rank: 1, src: "res", room: "" };
const D = () => state.cur.dries[state.dry];  // 지금 고른 기타 원음 (결과 · 후보가 원음마다 다름)

const SOURCES = [
  { key: "target", k: "목표", n: () => "목표 톤", file: () => "target.wav", room: false, note: () => "따라 하고 싶은 기준 소리" },
  { key: "dry",    k: "원재료", n: () => "기타 원음", file: () => "dry.wav", room: false, note: () => `이펙터 없는 ${D().label} — 대조 · 결과는 모두 이 연주에 설정을 건 소리` },
  { key: "base",   k: "대조", n: () => "1위 페달 기본 노브", file: () => "baseline_default.wav", room: false, note: () => "노브를 찾기 전: 1위 페달을 기본값으로 둔 소리" },
  { key: "res",    k: "결과", n: () => `${state.rank}위 설정`, file: () => `top${state.rank}${state.room}.wav`, room: true, note: () => "찾은 노브 + 앰프 크런치, 음량은 목표에 맞춤" },
  { key: "eq",     k: "결과 + 녹음 EQ", n: () => `${state.rank}위 + EQ`, file: () => `top${state.rank}_eq${state.room}.wav`, room: true, note: () => "+EQ: 원곡 녹음의 밝기를 맞춘 참고 소리 (실제로는 앰프 EQ로 비슷하게 맞출 수 있음)" },
];

// ---------- 목록 ----------
function titleOf(item) { return (state.manifest.titles || {})[item.id] || item.title; }

function renderList() {
  const list = $("sampleList");
  const sections = [];
  const featured = (state.manifest.featured || []).map((id) => state.items.get(id)).filter(Boolean);
  if (featured.length) sections.push(["추천 시연", featured]);
  for (const g of state.manifest.groups) sections.push([`${g.label} (${g.items.length})`, g.items]);
  list.innerHTML = sections.map(([label, items]) => `
    <div class="group-label">${label}</div>
    ${items.map((it) => {
      const top = it.candidates[0];
      const p = PEDALS[top?.drive] || {};
      const sub = it.kind === "isolated" ? (it.truth_drive ? "실물 녹음 · 정답 있음" : "실물 녹음 · 7종 밖 페달") : `실제 곡 · 1위 ${p.name || "-"}`;
      return `<button class="item" data-id="${it.id}"><span class="dot" style="background:${p.body || "#555"}"></span>
        <span><div class="t">${titleOf(it)}</div><div class="s">${sub}</div></span></button>`;
    }).join("")}`).join("") +
    `<p class="side-note">단축키: Space 재생 · 1–5 소리 · ← → 순위 · R 리버브 · F 녹화 모드</p>`;
  list.querySelectorAll(".item").forEach((b) => b.addEventListener("click", () => select(b.dataset.id)));
}

// ---------- 선택 ----------
function select(id) {
  const it = state.items.get(id);
  if (!it) return;
  state.cur = it;
  state.dry = 0;  // 따로 만든 원음이 있으면 그것부터 (목록 맨 앞), 없으면 공통 Strat
  state.rank = 1;
  if (location.hash.slice(1) !== id) history.replaceState(null, "", `#${id}`);
  document.querySelectorAll(".item").forEach((b) => b.classList.toggle("on", b.dataset.id === id));
  $("targetKind").textContent = it.kind === "isolated" ? "목표 톤 · 실물 페달 녹음" : "목표 톤 · 실제 곡에서 분리한 기타";
  $("targetTitle").textContent = titleOf(it);
  renderDries();
  renderAnswer();
  renderBoard();
  setSource("target", { reset: true });
}

function renderDries() {
  $("dries").innerHTML = state.cur.dries.map((d, i) =>
    `<button data-i="${i}" class="${i === state.dry ? "on" : ""}" title="${d.mode === "apply" ? "찾은 설정을 이 원음에 그대로 적용" : "이 원음으로 찾은 결과"}">${d.label}</button>`).join("");
  $("dries").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => selectDry(+b.dataset.i)));
}

function selectDry(i) {
  if (i === state.dry) return;
  state.dry = i;
  state.rank = 1;
  renderDries();
  renderAnswer();
  renderBoard();
  if (state.src !== "target") setSource(state.src);
  else renderSources();
}

function renderBoard() {
  $("board").innerHTML = D().candidates.map((c) => {
    const p = PEDALS[c.drive];
    const db = +c.amp_crunch_db || 0;
    return `<button class="slot" data-rank="${c.rank}">
      <div class="rank"><b>${c.rank}위</b> 톤 거리 ${(+c.afx_distance).toFixed(3)}</div>
      ${pedalSVG(c.drive, c.knobs)}
      <div class="pname">${p.name}</div>
      <div class="pkind">${p.kind}</div>
      <div class="amp">${ampSVG(db)}<div><div class="a1">앰프 크런치 ${db.toFixed(1)} dB</div><div class="a2">${crunchDesc(db)}</div></div></div>
    </button>`;
  }).join("");
  $("board").querySelectorAll(".slot").forEach((el) => el.addEventListener("click", () => {
    setRank(+el.dataset.rank);
    if (!["res", "eq"].includes(state.src)) setSource("res");
    audio.play();
  }));
  // 노브가 7시에서 제자리로 돌아가는 애니메이션
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.querySelectorAll(".knob-rot").forEach((g) => { g.style.transform = `rotate(${g.dataset.angle}deg)`; });
  }));
  markRank();
}

function setRank(r) {
  state.rank = r;
  markRank();
  if (["res", "eq"].includes(state.src)) setSource(state.src);
  else renderSources();
}

function markRank() {
  document.querySelectorAll(".slot").forEach((el) => el.classList.toggle("on", +el.dataset.rank === state.rank));
  const c = D().candidates[state.rank - 1];
  $("chain").innerHTML = `<span>${D().label}</span><i>→</i><span class="hl">${PEDALS[c.drive].name}</span><i>→</i><span class="hl">앰프 크런치 ${(+c.amp_crunch_db || 0).toFixed(1)} dB</span><i>→</i><span>캐비닛 (Marshall 4x12)</span>${state.room ? `<i>→</i><span class="hl">리버브 ${state.room === "_room1" ? "약" : "강"}</span>` : ""}`;
}

// ---------- 정답 ----------
function renderAnswer() {
  const it = state.cur;
  const card = $("answerCard");
  card.hidden = it.kind !== "isolated";
  $("answerBody").hidden = true;
  $("answerBtn").textContent = "정답 보기";
  if (card.hidden) return;
  const knobs = (it.knobs_clock || "").split(/\s+/).filter(Boolean).map((kv) => {
    const [k, v] = kv.split("=");
    const val = /^\d+(\.\d+)?$/.test(v || "") ? `${v}시` : (v || "");
    return `${k} ${val}`;
  }).join(" · ");
  const ranks = D().candidates.map((c) => c.drive);
  let badge;
  if (!it.truth_drive) badge = `<span class="badge none">7종에 없는 페달 → 가장 비슷한 설정을 제안</span>`;
  else if (ranks[0] === it.truth_drive) badge = `<span class="badge good">정답 페달이 1위</span>`;
  else if (ranks.includes(it.truth_drive)) badge = `<span class="badge mid">정답 페달이 ${ranks.indexOf(it.truth_drive) + 1}위 (3개 안)</span>`;
  else badge = `<span class="badge none">정답 페달이 3개 안에 없음</span>`;
  $("answerBody").innerHTML = `<div><span class="muted">실물 페달</span> <b>${it.reference_pedal || "-"}</b></div>
    <div><span class="muted">노브 위치</span> ${knobs || "-"}</div>${badge}`;
}
$("answerBtn").addEventListener("click", () => {
  const body = $("answerBody");
  body.hidden = !body.hidden;
  $("answerBtn").textContent = body.hidden ? "정답 보기" : "정답 숨기기";
});

// ---------- 재생 ----------
// 목표는 샘플 폴더, 나머지(원음 · 대조 · 결과)는 고른 원음 폴더에서
const baseFor = (file) => (file === "target.wav" ? state.cur.base : D().base);
function has(file) { return (file === "target.wav" ? state.cur.files : D().files).includes(file); }

function renderSources() {
  $("sources").innerHTML = SOURCES.map((s, i) => `
    <button class="src ${s.key === state.src ? "on" : ""}" data-key="${s.key}" ${has(s.file()) ? "" : "disabled"} title="단축키 ${i + 1}">
      <div class="k">${s.k}</div><div class="n">${s.n()}</div></button>`).join("");
  $("sources").querySelectorAll(".src").forEach((b) => b.addEventListener("click", () => { setSource(b.dataset.key); audio.play(); }));
  const src = SOURCES.find((s) => s.key === state.src);
  $("reverb").classList.toggle("disabled", !src.room);
  $("sourceNote").textContent = src.note();
}

function setSource(key, opts = {}) {
  state.src = key;
  const s = SOURCES.find((x) => x.key === key);
  let file = s.file();
  if (!has(file) && s.room) { state.room = ""; file = s.file(); markRank(); syncRoomButtons(); }
  renderSources();
  const url = baseFor(file) + encodeURIComponent(file);
  if (audio.dataset.url === url) return;
  const playing = !audio.paused && !opts.reset;
  const t = opts.reset ? 0 : audio.currentTime;
  audio.dataset.url = url;
  audio.src = url;
  audio.addEventListener("loadedmetadata", () => {
    if (t > 0 && t < audio.duration - 0.05) audio.currentTime = t;
    if (playing) audio.play();
  }, { once: true });
}

function syncRoomButtons() {
  document.querySelectorAll("#reverb button").forEach((b) => b.classList.toggle("on", b.dataset.room === state.room));
}
document.querySelectorAll("#reverb button").forEach((b) => b.addEventListener("click", () => {
  state.room = b.dataset.room;
  syncRoomButtons();
  markRank();
  setSource(state.src);
}));

$("playBtn").addEventListener("click", () => (audio.paused ? audio.play() : audio.pause()));
audio.addEventListener("play", () => $("playBtn").classList.add("playing"));
audio.addEventListener("pause", () => $("playBtn").classList.remove("playing"));
audio.addEventListener("ended", () => { if ($("loop").checked) { audio.currentTime = 0; audio.play(); } });
$("progress").addEventListener("click", (e) => {
  const r = e.currentTarget.getBoundingClientRect();
  if (audio.duration) audio.currentTime = ((e.clientX - r.left) / r.width) * audio.duration;
});
(function tick() {
  const d = audio.duration || 0;
  $("bar").style.width = d ? `${(audio.currentTime / d) * 100}%` : "0";
  const t = Math.floor(audio.currentTime || 0);
  $("time").textContent = `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
  requestAnimationFrame(tick);
})();

// ---------- 단축키 · 녹화 모드 ----------
function toggleFocus() { document.body.classList.toggle("focus"); $("focusBtn").textContent = document.body.classList.contains("focus") ? "목록 보기" : "녹화 모드"; }
$("focusBtn").addEventListener("click", toggleFocus);
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === "Space") { e.preventDefault(); audio.paused ? audio.play() : audio.pause(); }
  else if (/^[1-5]$/.test(e.key)) { const s = SOURCES[+e.key - 1]; if (has(s.file())) { setSource(s.key); audio.play(); } }
  else if (e.key === "ArrowRight") setRank(Math.min(D().candidates.length, state.rank + 1));
  else if (e.key === "ArrowLeft") setRank(Math.max(1, state.rank - 1));
  else if (e.key === "r" || e.key === "R") {
    const order = ["", "_room1", "_room2"];
    state.room = order[(order.indexOf(state.room) + 1) % 3];
    syncRoomButtons(); markRank(); setSource(state.src);
  } else if (e.key === "f" || e.key === "F") toggleFocus();
});

// ---------- 원음 올리기 ----------
$("dryFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const it = state.cur;
  const search = $("reSearch").checked;
  const status = $("upStatus");
  status.className = "up-status";
  status.textContent = search ? "이 원음으로 다시 찾는 중… (1–2분)" : "찾은 설정을 이 원음에 거는 중… (10–20초)";
  const label = file.name.replace(/\.wav$/i, "").slice(0, 24);
  try {
    const r = await fetch(`api/render?sample=${encodeURIComponent(`${it.kind}/${it.id}`)}&search=${search ? 1 : 0}&label=${encodeURIComponent(label)}`,
      { method: "POST", body: file });
    const res = await r.json();
    if (!res.ok) throw new Error(res.error);
    await loadManifest();
    const fresh = state.items.get(it.id);
    select(it.id);
    selectDry(fresh.dries.findIndex((d) => d.name === res.dry));
    status.textContent = "완료 — 이 원음으로 만든 결과입니다";
  } catch (err) {
    status.className = "up-status err";
    status.textContent = `실패: ${err.message}`;
  }
});

// ---------- 시작 ----------
async function loadManifest() {
  const m = await (await fetch("manifest.json", { cache: "no-store" })).json();
  state.manifest = m;
  state.items.clear();
  for (const g of m.groups) for (const it of g.items) state.items.set(it.id, it);
  renderList();
  return m;
}
if (new URLSearchParams(location.search).has("focus")) toggleFocus();  // ?focus 로 열면 바로 녹화 모드
loadManifest()
  .then((m) => {
    const first = location.hash.slice(1) || (m.featured || [])[0] || m.groups[0]?.items[0]?.id;
    select(state.items.has(first) ? first : m.groups[0].items[0].id);
  })
  .catch(() => { $("targetTitle").textContent = "manifest.json을 읽지 못했습니다 — serve.py로 실행했는지 확인하세요"; });
