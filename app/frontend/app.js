// Diagnostic Quiz Portal — logika frontend
const $ = (id) => document.getElementById(id);
const state = { questions: [], idx: 0, score: 0, log: [] };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Gambar di dataset hanya punya alt-text: ![deskripsi]()  -> tampilkan sebagai kotak keterangan
const fmt = (s) => esc(s).replace(/!\[([^\]]*)\]\(([^)]*)\)/g, (_, alt, url) =>
  url ? `<img src="${url}" alt="${alt}" class="qimg" />`
      : `<div class="imgbox">🖼️ <i>Gambar:</i> ${alt}</div>`);

function renderMath(el) {
  if (window.renderMathInElement) {
    renderMathInElement(el, {
      delimiters: [
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$$", right: "$$", display: true },
      ],
      throwOnError: false,
    });
  }
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

async function init() {
  try {
    const info = await api("/api/info");
    $("modelBadge").textContent = `Model: ${info.model}`;
    const subs = await api("/api/subjects");
    for (const s of subs) {
      const o = document.createElement("option");
      o.value = s.name; o.textContent = `${s.name} (${s.count})`;
      $("subjectSelect").appendChild(o);
    }
  } catch (e) {
    $("modelBadge").textContent = "Backend tidak terhubung";
  }
}

async function startQuiz() {
  const subject = $("subjectSelect").value;
  const n = $("nSelect").value;
  const q = new URLSearchParams({ n });
  if (subject) q.set("subject", subject);
  state.questions = await api(`/api/quiz?${q}`);
  state.idx = 0; state.score = 0; state.log = [];
  $("startScreen").classList.add("hidden");
  $("summaryScreen").classList.add("hidden");
  $("quizScreen").classList.remove("hidden");
  showQuestion();
}

function showQuestion() {
  const q = state.questions[state.idx];
  $("qSubject").textContent = q.subject;
  $("qCounter").textContent = `Soal ${state.idx + 1} / ${state.questions.length}`;
  $("qConstruct").textContent = `Konsep: ${q.construct}`;
  $("qText").innerHTML = fmt(q.text);
  $("progressBar").style.width = `${(state.idx / state.questions.length) * 100}%`;
  $("feedback").innerHTML = "";
  $("nextBtn").classList.add("hidden");

  const box = $("options");
  box.innerHTML = "";
  for (const [L, text] of Object.entries(q.options)) {
    const b = document.createElement("button");
    b.className = "option"; b.dataset.letter = L;
    b.innerHTML = `<span class="letter">${L}</span><span>${fmt(text)}</span>`;
    b.onclick = () => submitAnswer(L);
    box.appendChild(b);
  }
  renderMath($("quizScreen"));
}

async function submitAnswer(letter) {
  const q = state.questions[state.idx];
  document.querySelectorAll(".option").forEach((b) => (b.disabled = true));
  $("feedback").innerHTML = `<div class="fb muted">Menganalisis jawaban…</div>`;

  const res = await api("/api/answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question_id: q.question_id, letter, top_k: 3 }),
  });

  document.querySelectorAll(".option").forEach((b) => {
    if (b.dataset.letter === res.correct_letter) b.classList.add("correct");
    if (b.dataset.letter === letter && !res.correct) b.classList.add("wrong");
  });

  if (res.correct) {
    state.score++;
    state.log.push({ q, correct: true });
    $("feedback").innerHTML = `<div class="fb ok">✅ Benar! Konsepmu sudah tepat.</div>`;
  } else {
    state.log.push({ q, correct: false, letter, top: res.diagnosis[0] });
    $("feedback").innerHTML = renderDiagnosis(res);
  }
  renderMath($("feedback"));
  $("nextBtn").textContent = state.idx + 1 < state.questions.length ? "Soal berikutnya →" : "Lihat hasil →";
  $("nextBtn").classList.remove("hidden");
}

function renderDiagnosis(res) {
  const [top, ...others] = res.diagnosis;
  const maxS = Math.max(...res.diagnosis.map((d) => d.score), 1e-9);
  const card = (d, i) => `
    <div class="mcard">
      <div class="head"><span class="rank">#${i + 1}</span><span class="tag">${esc(d.card.kategori)}</span></div>
      <div class="title">${esc(d.name)}</div>
      <div class="bar"><div style="width:${Math.max(5, (d.score / maxS) * 100)}%"></div></div>
      ${i === 0 ? `<dl>
        <dt>Konsep yang diuji</dt><dd>${esc(d.card.konsep_yang_diuji)}</dd>
        <dt>Jawaban benar</dt><dd>${fmt(d.card.jawaban_benar)}</dd>
        <dt>Saran</dt><dd>${esc(d.card.tips)}</dd></dl>` : ""}
    </div>`;
  const gt = res.ground_truth
    ? `<div class="gt">Label asli dataset: <b>${esc(res.ground_truth.name)}</b> —
       ${res.ground_truth.rank_in_prediction ? `ada di peringkat #${res.ground_truth.rank_in_prediction}` : "tidak masuk top-3"}</div>`
    : "";
  return `
    <div class="fb bad">
      <h3>❌ Belum tepat</h3>
      <div class="diag-main">Kamu memilih opsi <b>${res.chosen}</b> — kemungkinan kamu:
        <b>"${esc(top.name)}"</b></div>
      ${card(top, 0)}
      ${others.length ? `<details><summary>Kemungkinan miskonsepsi lain</summary>
        ${others.map((d, i) => card(d, i + 1)).join("")}</details>` : ""}
      ${gt}
    </div>`;
}

function next() {
  state.idx++;
  if (state.idx < state.questions.length) return showQuestion();
  $("quizScreen").classList.add("hidden");
  $("summaryScreen").classList.remove("hidden");
  $("scoreBox").textContent = `Skor: ${state.score} / ${state.questions.length}`;
  const wrong = state.log.filter((l) => !l.correct);
  $("summaryList").innerHTML = wrong.length
    ? wrong.map((w) => `<div class="sum-item"><span class="chip">${esc(w.q.subject)}</span>
        <div>Opsi ${w.letter}: <b>${esc(w.top.name)}</b></div>
        <div class="muted">Pelajari ulang: ${esc(w.q.construct)}</div></div>`).join("")
    : `<p>Tidak ada miskonsepsi terdeteksi. Mantap! 🎉</p>`;
  renderMath($("summaryList"));
}

$("startBtn").onclick = startQuiz;
$("nextBtn").onclick = next;
$("restartBtn").onclick = () => {
  $("summaryScreen").classList.add("hidden");
  $("startScreen").classList.remove("hidden");
};
init();
