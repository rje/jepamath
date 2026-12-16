(function () {
  "use strict";

  const M = window.JEPA_METRICS;

  /* ------------------------------------------------------------------
   * 1. Interactive Architecture Diagram (JEPA vs Video Gen vs LLM)
   * ------------------------------------------------------------------ */
  const ARCH_VIEWS = {
    jepa: {
      caption:
        "JEPA compresses raw camera frames into compact abstract concepts (object count, positions, symbols) and predicts what happens next inside that concept space—ignoring wall textures and random shadows.",
      svg: `
        <svg viewBox="0 0 860 210" width="100%" style="max-width:860px;display:block;margin:0 auto;" aria-label="JEPA diagram">
          <defs>
            <marker id="arrB" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 Z" fill="#1b6ca8"/>
            </marker>
            <marker id="arrT" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 Z" fill="#118a7e"/>
            </marker>
          </defs>
          <rect x="14" y="38" width="155" height="128" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>
          <text x="91" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Video Clips</text>
          <text x="91" y="90" text-anchor="middle" font-size="12" fill="#475569">2 blocks + 1 added</text>
          <text x="91" y="109" text-anchor="middle" font-size="12" fill="#475569">behind a curtain</text>
          <text x="91" y="142" text-anchor="middle" font-size="11" font-weight="700" fill="#1b6ca8">Pure Pixels Only</text>

          <line x1="172" y1="102" x2="232" y2="102" stroke="#1b6ca8" stroke-width="2.5" marker-end="url(#arrB)"/>
          <text x="202" y="90" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">Encode</text>

          <rect x="242" y="42" width="170" height="120" rx="12" fill="#eff6ff" stroke="#1b6ca8" stroke-width="2"/>
          <text x="327" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#1b6ca8">Mental Map (Now)</text>
          <circle cx="290" cy="112" r="14" fill="#1b6ca8" opacity="0.85"/>
          <circle cx="328" cy="112" r="14" fill="#118a7e" opacity="0.85"/>
          <circle cx="366" cy="112" r="14" fill="#d97706" opacity="0.85"/>
          <text x="327" y="147" text-anchor="middle" font-size="11" fill="#334155">3 distinct objects</text>

          <line x1="415" y1="102" x2="482" y2="102" stroke="#118a7e" stroke-width="2.5" marker-end="url(#arrT)"/>
          <text x="448" y="90" text-anchor="middle" font-size="11" font-weight="700" fill="#118a7e">Predict</text>

          <rect x="492" y="42" width="175" height="120" rx="12" fill="#ecfdf5" stroke="#118a7e" stroke-width="2"/>
          <text x="579" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#118a7e">Mental Map (Next)</text>
          <text x="579" y="102" text-anchor="middle" font-size="12" fill="#0f172a">Predicted state /</text>
          <text x="579" y="121" text-anchor="middle" font-size="12" fill="#0f172a">next counting sign</text>
          <text x="579" y="147" text-anchor="middle" font-size="11" font-weight="700" fill="#118a7e">Zero pixel guesswork!</text>

          <line x1="670" y1="102" x2="718" y2="102" stroke="#118a7e" stroke-width="2.5" marker-end="url(#arrT)"/>

          <rect x="726" y="48" width="120" height="108" rx="12" fill="#0f172a"/>
          <text x="786" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">Compare</text>
          <text x="786" y="108" text-anchor="middle" font-size="11" fill="#cbd5e1">Low Error =</text>
          <text x="786" y="126" text-anchor="middle" font-size="11" font-weight="700" fill="#5eead4">Expected!</text>
        </svg>`,
    },
    pixel: {
      caption:
        "Pixel video generators (diffusion/autoregressive frame predictors) must predict every single pixel color and floor grain. Because computing pixel perfection is exhausting, they often fail to form clean discrete object counts.",
      svg: `
        <svg viewBox="0 0 860 210" width="100%" style="max-width:860px;display:block;margin:0 auto;" aria-label="Pixel Video Generator diagram">
          <rect x="20" y="38" width="175" height="128" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.5"/>
          <text x="107" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Input Video</text>
          <text x="107" y="102" text-anchor="middle" font-size="12" fill="#475569">128 &times; 128 raw pixels</text>
          <text x="107" y="124" text-anchor="middle" font-size="11" fill="#64748b">+ shadows &amp; wall color</text>

          <line x1="202" y1="102" x2="292" y2="102" stroke="#d97706" stroke-width="2.5"/>
          <text x="247" y="88" text-anchor="middle" font-size="11" font-weight="700" fill="#d97706">Must Paint Every Pixel</text>

          <rect x="300" y="38" width="240" height="128" rx="12" fill="#fffbeb" stroke="#d97706" stroke-width="2"/>
          <text x="420" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#b45309">Heavy Pixel Decoder</text>
          <text x="420" y="100" text-anchor="middle" font-size="12" fill="#475569">Spends capacity predicting exact</text>
          <text x="420" y="120" text-anchor="middle" font-size="12" fill="#475569">specular glare, wall dust &amp; grain</text>
          <text x="420" y="145" text-anchor="middle" font-size="11" font-weight="700" fill="#b45309">Harder to isolate pure quantity</text>

          <line x1="548" y1="102" x2="628" y2="102" stroke="#d97706" stroke-width="2.5"/>
          <rect x="636" y="44" width="200" height="116" rx="12" fill="#fef2f2" stroke="#c0392b" stroke-width="1.5"/>
          <text x="736" y="88" text-anchor="middle" font-size="13" font-weight="700" fill="#c0392b">Full Output Frame</text>
          <text x="736" y="112" text-anchor="middle" font-size="12" fill="#475569">49,152 RGB values predicted</text>
          <text x="736" y="134" text-anchor="middle" font-size="11" fill="#c0392b">Texture overwhelms math</text>
        </svg>`,
    },
    llm: {
      caption:
        "Large Language Models (LLMs) solve '2 + 3 = 5' fluently by predicting text statistics from trillions of human-written equations—even without any physical experience of what 2 or 3 objects actually look like.",
      svg: `
        <svg viewBox="0 0 860 210" width="100%" style="max-width:860px;display:block;margin:0 auto;" aria-label="LLM text prediction diagram">
          <rect x="20" y="42" width="210" height="120" rx="12" fill="#f5f3ff" stroke="#7c3aed" stroke-width="1.8"/>
          <text x="125" y="80" text-anchor="middle" font-size="13" font-weight="700" fill="#6d28d9">Text Tokens</text>
          <text x="125" y="106" text-anchor="middle" font-size="15" font-weight="800" fill="#0f172a">"2 + 3 ="</text>
          <text x="125" y="134" text-anchor="middle" font-size="11" fill="#475569">Written language from web</text>

          <line x1="238" y1="102" x2="322" y2="102" stroke="#7c3aed" stroke-width="2.5"/>
          <rect x="330" y="42" width="215" height="120" rx="12" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2"/>
          <text x="437" y="82" text-anchor="middle" font-size="13" font-weight="700" fill="#6d28d9">Language Transformer</text>
          <text x="437" y="108" text-anchor="middle" font-size="12" fill="#475569">Matches billions of written</text>
          <text x="437" y="128" text-anchor="middle" font-size="12" fill="#475569">math examples in text</text>

          <line x1="552" y1="102" x2="628" y2="102" stroke="#7c3aed" stroke-width="2.5"/>
          <rect x="636" y="42" width="200" height="120" rx="12" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1.8"/>
          <text x="736" y="82" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Next Word: "5"</text>
          <text x="736" y="108" text-anchor="middle" font-size="12" fill="#475569">Great at symbol syntax,</text>
          <text x="736" y="128" text-anchor="middle" font-size="11" font-weight="700" fill="#c0392b">but ungrounded in sight</text>
        </svg>`,
    },
  };

  const archBtns = document.querySelectorAll("[data-arch]");
  const archWrap = document.getElementById("arch-svg-wrap");
  const archCap = document.getElementById("arch-caption");

  function setArch(key) {
    archBtns.forEach((b) => b.classList.toggle("active", b.dataset.arch === key));
    archWrap.innerHTML = ARCH_VIEWS[key].svg;
    archCap.textContent = ARCH_VIEWS[key].caption;
  }
  archBtns.forEach((b) => b.addEventListener("click", () => setArch(b.dataset.arch)));
  setArch("jepa");

  /* ------------------------------------------------------------------
   * 2. Interactive "Surprise Meter" Demo
   * ------------------------------------------------------------------ */
  const SURPRISE = {
    1: {
      pct: 91,
      color: "var(--red)",
      badge: "HIGH SURPRISE (REJECTED)",
      badgeBg: "var(--red-bg)",
      badgeCol: "var(--red)",
      desc: "Impossible! Starting with 2 blocks and adding 1 behind the curtain cannot leave 1 block. Trained JEPA spikes prediction error—just like an infant staring in disbelief at a vanished toy.",
    },
    2: {
      pct: 78,
      color: "var(--amber)",
      badge: "HIGH SURPRISE (REJECTED)",
      badgeBg: "var(--amber-bg)",
      badgeCol: "var(--amber)",
      desc: "Wrong—a block clearly went into the box behind the curtain! JEPA knows the hidden count changed, rejecting 'still 2' cleanly.",
    },
    3: {
      pct: 12,
      color: "var(--teal)",
      badge: "LOW SURPRISE (CHOSEN!)",
      badgeBg: "var(--teal-bg)",
      badgeCol: "var(--teal)",
      desc: "Bingo: 2 + 1 = 3. Across 240 hidden occlusion test scenes, our Label-Free JEPA chooses the true count 97.0% of the time on standard routes—and 81.4% even when object sizes invert!",
    },
    4: {
      pct: 86,
      color: "var(--red)",
      badge: "HIGH SURPRISE (REJECTED)",
      badgeBg: "var(--red-bg)",
      badgeCol: "var(--red)",
      desc: "Impossible—only 1 extra block moved behind the curtain, not 2! Prediction error stays high so JEPA rules out 4 blocks.",
    },
  };

  const sBtns = document.querySelectorAll("#surprise-btns .cand-btn");
  const sTitle = document.getElementById("surprise-title");
  const sBadge = document.getElementById("surprise-badge");
  const sFill = document.getElementById("surprise-fill");
  const sDesc = document.getElementById("surprise-desc");

  function setSurprise(n) {
    sBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.count) === n));
    const st = SURPRISE[n];
    sTitle.textContent = `Showing Candidate: ${n} ${n === 1 ? "Block" : "Blocks"} Remaining`;
    sBadge.textContent = st.badge;
    sBadge.style.background = st.badgeBg;
    sBadge.style.color = st.badgeCol;
    sFill.style.width = `${st.pct}%`;
    sFill.style.background = st.color;
    sDesc.textContent = st.desc;
  }
  sBtns.forEach((b) => b.addEventListener("click", () => setSurprise(Number(b.dataset.count))));
  setSurprise(3);

  /* ------------------------------------------------------------------
   * 3. Interactive Stage-4 Autonomous Rollout Walkthrough
   * ------------------------------------------------------------------ */
  const EQUATIONS = {
    add23: {
      a: 2,
      op: "+",
      b: 3,
      trueAns: 5,
      tag: "Held-Out Addition (Never Seen in Training)",
      oneshotGuess: 4,
      oneshotNote:
        "1-Shot Mode tries to jump straight from '2 + 3 =' to an answer in a single forward pass—and gets only 4.1% accuracy on held-out Font B equations. Without intermediate counting steps, the visual predictor only guesses a nearby average.",
      steps: [
        { buf: [0, 0, 0, 0, 1, 2], note: "AI reads unseen Font B plaques ('2', '+', '3'), recognizes them, and seeds its 6-slot mental sign buffer ending at [Sign 1, Sign 2] (+1 direction)." },
        { buf: [0, 0, 0, 1, 2, 3], note: "Count Step 1 of 3: Predictor rolls forward +1 from 2 -> predicts Hand Sign 3!" },
        { buf: [0, 0, 1, 2, 3, 4], note: "Count Step 2 of 3: Predictor rolls forward from [2, 3] -> predicts Hand Sign 4!" },
        { buf: [0, 1, 2, 3, 4, 5], ans: 5, ok: true, note: "Count Step 3 of 3 (Done!): Reaches Hand Sign 5 -> maps Sign 5 back to unseen Font B numeral '5'. Exact match!" },
      ],
    },
    sub62: {
      a: 6,
      op: "-",
      b: 2,
      trueAns: 4,
      tag: "Held-Out Subtraction (Never Seen in Training)",
      oneshotGuess: 3,
      oneshotNote:
        "In 1-Shot Mode, the predictor never rolls down the number line and hits near-chance error on held-out Font B subtraction.",
      steps: [
        { buf: [0, 0, 0, 0, 7, 6], note: "AI decodes '6', '−', '2' from unseen Font B plaques (97.5% operator accuracy!), seeding downward velocity [Sign 7, Sign 6]." },
        { buf: [0, 0, 0, 7, 6, 5], note: "Countdown Step 1 of 2: Predictor steps backward from [7, 6] -> predicts Hand Sign 5!" },
        { buf: [0, 0, 7, 6, 5, 4], ans: 4, ok: true, note: "Countdown Step 2 of 2 (Done!): Steps down to Hand Sign 4 -> selects Font B '4'. Label-free branch reaches 70.0% trace / 50.6% self-rollout − accuracy!" },
      ],
    },
    add34: {
      a: 3,
      op: "+",
      b: 4,
      trueAns: 7,
      tag: "Unseen Sum 7 Extrapolation (Training Never Exceeded Sum 6!)",
      oneshotGuess: 5,
      oneshotNote:
        "Training equations never exceeded answer 6—so a 1-shot lookup stays trapped inside 1..6 (0–8% accuracy).",
      steps: [
        { buf: [0, 0, 0, 0, 2, 3], note: "AI decodes '3 + 4 =' and seeds forward trajectory [Sign 2, Sign 3]. Remember: Stage 4 NEVER trained on equation answers 7 or 8!" },
        { buf: [0, 0, 0, 2, 3, 4], note: "Count Step 1 of 4: Predicts Sign 4." },
        { buf: [0, 0, 2, 3, 4, 5], note: "Count Step 2 of 4: Predicts Sign 5." },
        { buf: [0, 2, 3, 4, 5, 6], note: "Count Step 3 of 4: Predicts Sign 6 (border of training sums)." },
        { buf: [2, 3, 4, 5, 6, 7], ans: 7, ok: true, note: "Count Step 4 of 4 (Done!): Stage-2 forward counting generalizes past 6 to Sign 7 -> links zero-shot to Font B '7'! (50.0% unseen 7–8+ in add-only pilot; 26.8% in bidirectional v2)." },
      ],
    },
    osc13: {
      a: 1,
      op: "+",
      b: 3,
      trueAns: 4,
      tag: "Honest Failure Analysis: Bidirectional Attractor Loop",
      oneshotGuess: 2,
      oneshotNote:
        "Both 1-shot guessing and short-prefix bidirectional rollout struggle here—watch why when you click Next Step in Rollout mode!",
      steps: [
        { buf: [0, 0, 0, 0, 0, 1], note: "AI reads '1 + 3 =' correctly. Starting at boundary 1, the seed only has one visible start sign [S0, S1] with weak velocity." },
        { buf: [0, 0, 0, 0, 1, 2], note: "Count Step 1 of 3: Moves 1 -> 2 cleanly..." },
        { buf: [0, 0, 0, 1, 2, 1], osc: true, note: "Count Step 2 of 3 (Attractor Trap!): Without an explicit '+1 vs −1' action token in the predictor, [1, 2] resembles the end of a descending '3 → 2 → 1' clip—so the model pulls backward to Sign 1!" },
        { buf: [0, 0, 1, 2, 1, 2], ans: 2, ok: false, osc: true, note: "Count Step 3 of 3 (Wrong Answer = 2): It oscillates [1, 2, 1, 2] instead of 4! Diagnosing this exact loop explained why add-only v1 hit 83.8% while bidirectional v2 scored 51.9%." },
      ],
    },
  };

  let curEq = "add23";
  let curMode = "rollout";
  let curStep = 0;
  let timerId = null;

  const eqBtns = document.querySelectorAll("#eq-btns .pill-btn");
  const modeBtns = document.querySelectorAll("#mode-btns .pill-btn");
  const plaqueStrip = document.getElementById("plaque-strip");
  const bufferRow = document.getElementById("buffer-row");
  const rolloutLog = document.getElementById("rollout-log");
  const stepCounter = document.getElementById("step-counter");
  const decodeStatus = document.getElementById("decode-status");
  const verdictEl = document.getElementById("rollout-verdict");
  const btnPlay = document.getElementById("btn-play");

  function stopTimer() {
    if (timerId !== null) {
      clearInterval(timerId);
      timerId = null;
      btnPlay.textContent = "Play";
    }
  }

  function renderSandbox() {
    const eq = EQUATIONS[curEq];
    eqBtns.forEach((b) => b.classList.toggle("active", b.dataset.eq === curEq));
    modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === curMode));

    const maxStep = curMode === "oneshot" ? 1 : eq.steps.length - 1;
    if (curStep > maxStep) curStep = maxStep;

    const opSrc = eq.op === "+" ? "assets/rollout/op_plus.png" : "assets/rollout/op_minus.png";
    const opLbl = eq.op === "+" ? "+" : "−";

    let ansHtml = `<div class="plaque-ans"><div class="qmark-box">?</div><div class="pt-lbl">Waiting...</div></div>`;
    if (curMode === "oneshot" && curStep >= 1) {
      ansHtml = `<div class="plaque-ans fail"><img src="assets/rollout/digit_${eq.oneshotGuess}.png" alt="Guessed ${eq.oneshotGuess}"/><div class="pt-lbl" style="color:var(--red);">Guess: ${eq.oneshotGuess} (Wrong)</div></div>`;
    } else if (curMode === "rollout") {
      const st = eq.steps[curStep];
      if (st.ans !== undefined) {
        ansHtml = `<div class="plaque-ans ${st.ok ? "" : "fail"}"><img src="assets/rollout/digit_${st.ans}.png" alt="Answer ${st.ans}"/><div class="pt-lbl" style="color:${st.ok ? "var(--teal)" : "var(--red)"};">${st.ok ? `Exact: ${st.ans}` : `Loop: ${st.ans} (Expected ${eq.trueAns})`}</div></div>`;
      }
    }

    plaqueStrip.innerHTML = `
      <div class="plaque-tile"><img src="assets/rollout/digit_${eq.a}.png" alt="Digit ${eq.a}"/><div class="pt-lbl">a = ${eq.a}</div></div>
      <div class="plaque-tile"><img src="${opSrc}" alt="Operator ${opLbl}"/><div class="pt-lbl">op = ${opLbl}</div></div>
      <div class="plaque-tile"><img src="assets/rollout/digit_${eq.b}.png" alt="Digit ${eq.b}"/><div class="pt-lbl">b = ${eq.b}</div></div>
      <div class="plaque-tile"><img src="assets/rollout/op_eq.png" alt="Equals"/><div class="pt-lbl">=</div></div>
      ${ansHtml}
    `;

    decodeStatus.textContent = eq.tag;

    if (curMode === "oneshot") {
      stepCounter.textContent = `1-Shot Mode (${curStep}/1)`;
      verdictEl.textContent = curStep === 0 ? "No mental counting steps" : "1-Shot Lookup Failed (4.1% held-out avg)";
      verdictEl.style.color = curStep === 0 ? "var(--ink-soft)" : "var(--red)";
      bufferRow.innerHTML = Array.from({ length: 6 }, (_, i) =>
        `<div class="sign-slot"><img src="assets/rollout/sign_0.png" alt="Empty fist sign"/><div class="sl-lbl">${i === 5 && curStep >= 1 ? "Direct?" : "Fist"}</div></div>`
      ).join("");
      rolloutLog.textContent = curStep === 0
        ? "Click 'Next Step' or 'Play' to see what happens when the model tries to jump straight from the equation to the answer without counting."
        : eq.oneshotNote;
    } else {
      const st = eq.steps[curStep];
      stepCounter.textContent = `Count Step ${curStep} / ${maxStep}`;
      if (st.ans === undefined) {
        verdictEl.textContent = st.osc ? "Attractor pull detected!" : "Rolling forward...";
        verdictEl.style.color = st.osc ? "var(--amber)" : "var(--blue)";
      } else {
        verdictEl.textContent = st.ok ? `Solved: ${eq.a} ${opLbl} ${eq.b} = ${st.ans}` : `Oscillation error: picked ${st.ans} instead of ${eq.trueAns}`;
        verdictEl.style.color = st.ok ? "var(--teal)" : "var(--red)";
      }
      bufferRow.innerHTML = st.buf.map((sid, idx) => {
        const cls = idx === st.buf.length - 1 ? (st.osc ? "sign-slot osc" : "sign-slot latest") : "sign-slot";
        return `<div class="${cls}"><img src="assets/rollout/sign_${sid}.png" alt="Hand sign ${sid}"/><div class="sl-lbl">${sid === 0 ? "S0 (Fist)" : "Sign " + sid}</div></div>`;
      }).join("");
      rolloutLog.textContent = st.note;
    }
  }

  eqBtns.forEach((b) =>
    b.addEventListener("click", () => {
      stopTimer();
      curEq = b.dataset.eq;
      curStep = 0;
      renderSandbox();
    })
  );

  modeBtns.forEach((b) =>
    b.addEventListener("click", () => {
      stopTimer();
      curMode = b.dataset.mode;
      curStep = curMode === "oneshot" ? 1 : 0;
      renderSandbox();
    })
  );

  document.getElementById("btn-step").addEventListener("click", () => {
    stopTimer();
    const maxStep = curMode === "oneshot" ? 1 : EQUATIONS[curEq].steps.length - 1;
    curStep = curStep >= maxStep ? 0 : curStep + 1;
    renderSandbox();
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    stopTimer();
    curStep = 0;
    renderSandbox();
  });

  btnPlay.addEventListener("click", () => {
    if (timerId !== null) {
      stopTimer();
      return;
    }
    const maxStep = curMode === "oneshot" ? 1 : EQUATIONS[curEq].steps.length - 1;
    if (curStep >= maxStep) curStep = 0;
    renderSandbox();
    btnPlay.textContent = "Pause";
    timerId = setInterval(() => {
      if (curStep >= maxStep) {
        stopTimer();
        return;
      }
      curStep += 1;
      renderSandbox();
    }, 1150);
  });

  renderSandbox();

  /* ------------------------------------------------------------------
   * 4. Interactive Results Explorer (Backed Directly by JEPA_METRICS)
   * ------------------------------------------------------------------ */
  const RESULT_VIEWS = {
    stage4_arith: {
      title: "Stage 4: Solving Unseen Test Equations (Font B, 2-Seed Average)",
      takeaway:
        "Jumping straight in 1 glimpse fails (4.1%), while step-by-step mental counting lifts Label-Free JEPA to 70.0% (trace) and 51.9% (fully autonomous rollout; 83.8% in the add-only pilot). Controls that scramble sign order (13.6%) or skip counting (6.9%) fail.",
      rows: [
        { label: "Label-Free v1 Pilot (Add-Only Rollout)", sub: "Single-direction addition diagnostic (s0)", val: M.stage4.v1_add_roll_ho, fmt: "pct", color: "#0284c7" },
        { label: "Object-Label JEPA (Count-On Trace)", sub: "Oracle object masks in Stage 1", val: M.stage4.ol_ctc_ho, fmt: "pct", color: "var(--teal)" },
        { label: "Label-Free JEPA (Count-On Trace)", sub: "Zero human labels from raw pixels", val: M.stage4.lf_ctc_ho, fmt: "pct", color: "var(--blue)" },
        { label: "Label-Free JEPA (Autonomous Rollout)", sub: "Decodes a, op, b & counts steps itself", val: M.stage4.lf_roll_ho, fmt: "pct", color: "var(--blue)" },
        { label: "Homesign Control (Scrambled Signs)", sub: "Exact same signs, random order", val: M.stage4.hs_ctc_ho, fmt: "pct", color: "var(--red)" },
        { label: "Direct-to-Equations Baseline (Count-On)", sub: "Skipped Stages 2 & 3", val: M.stage4.deq_ctc_ho, fmt: "pct", color: "var(--purple)" },
        { label: "Label-Free 1-Shot Direct Guess", sub: "Chance baseline = 12.5%", val: M.stage4.lf_1shot_ho, fmt: "pct", color: "#94a3b8" },
      ],
    },
    stage4_ground: {
      title: "Stage 4: Physical ↔ Symbolic Grounding (Zero-Shot Transfer & Rank Correlation)",
      takeaway:
        "Ordered JEPAs solve unseen physical tabletop math into Font B digits (55.5% / 57.6%, invariant to size-opposed blocks), compute exact answers during Sym2Phys rollout (44.5% label-free vs. 15.6% homesign), and achieve strong static ρ (0.784–0.828). Important audit nuance: because EQ_OCTUPLE_BASE puts − in answers 1..4 and + in 5..8, even Homesign reaches ρ = 0.688 statically via coarse sign polarity (exact 8-way static acc is 26.6%–28.1% vs. 12.5% chance), whereas Direct-to-Equations scores ρ = 0.004.",
      rows: [
        { label: "Object-Label Sym → Phys Grounding (ρ)", sub: "Static rank correlation (8-way exact: 28.1%)", val: M.stage4.ol_s2p_rho, fmt: "rho", color: "var(--teal)" },
        { label: "Label-Free Sym → Phys Grounding (ρ)", sub: "Zero human labels (rollout eq exact: 44.5%)", val: M.stage4.lf_s2p_rho, fmt: "rho", color: "var(--blue)" },
        { label: "Homesign Control Sym → Phys (ρ)", sub: "Exploits −(1–4) vs +(5–8) split; rollout eq exact = 15.6%", val: M.stage4.hs_s2p_rho, fmt: "rho", color: "var(--red)" },
        { label: "Object-Label Phys → Sym Chain", sub: "Real blocks → hand sign → Font B digit", val: M.stage4.ol_phys2sym, fmt: "pct", color: "var(--teal)" },
        { label: "Label-Free Phys → Sym Chain", sub: "Zero-shot physical arithmetic transfer", val: M.stage4.lf_phys2sym, fmt: "pct", color: "var(--blue)" },
        { label: "Direct-to-Equations Phys → Sym", sub: "Chance = 12.5% (no counting bridge)", val: M.stage4.deq_phys2sym, fmt: "pct", color: "var(--purple)" },
        { label: "Direct-to-Equations Sym → Phys (ρ)", sub: "0.004 = pure coin-flip random noise!", val: Math.max(0.015, M.stage4.deq_s2p_rho), rawVal: M.stage4.deq_s2p_rho, fmt: "rho", color: "var(--purple)" },
      ],
    },
    stage3: {
      title: "Stage 3: Reading Unseen Test Fonts Zero-Shot (Blocks ↔ Empty-Scene Digits)",
      takeaway:
        "Even though Stage 3 never showed blocks beside written numbers, JEPA chains Blocks → Hand Sign → Font B Digits at 65–86% (54–59% on unseen 7–8) and leaps to 81.1% on counted Give-N. Pairing blocks directly to digits fails unseen 7–8 completely (4.2%).",
      rows: [
        { label: "Object-Label Written Count (1–6, Font B)", sub: "Zero-shot transitivity", val: M.stage3.ol_wc_16, fmt: "pct", color: "var(--teal)" },
        { label: "Object-Label Counted Give-N (1–6)", sub: "Seed 1 passes all 1..8 (CP-knower)", val: M.stage3.ol_wgiven_cnt, fmt: "pct", color: "var(--teal)" },
        { label: "Label-Free Written Count (1–6 / 7–8)", sub: "59.2% on unseen 7–8 too!", val: M.stage3.lf_wc_16, fmt: "pct", color: "var(--blue)" },
        { label: "Label-Free Counted Written Give-N", sub: "Jumps +26 pp over 38.9% static glance", val: M.stage3.lf_wgiven_cnt, fmt: "pct", color: "var(--blue)" },
        { label: "Label-Free Static Written Give-N", sub: "Single-glimpse subitizing ceiling", val: M.stage3.lf_wgiven_static, fmt: "pct", color: "#64748b" },
        { label: "Scrambled Signs (Unseen 7–8 Count)", sub: "Chance = 12.5%", val: M.stage3.scr_wc_78, fmt: "pct", color: "var(--red)" },
        { label: "Direct-to-Glyph Baseline (Unseen 7–8)", sub: "Cannot extrapolate beyond seen digits", val: M.stage3.direct_wc_78, fmt: "pct", color: "var(--purple)" },
      ],
    },
    stage2: {
      title: "Stage 2: Counting Objects & Unseen 7–8 Extrapolation",
      takeaway:
        "Training with ordered hand signs on 1–6 lets Label-Free JEPA count 7–8 unseen tiny blocks at 81.2%. Scrambling the order collapses extrapolation to 0.8%, while dropping Stage-1 object grounding harms occluded Give-N retrieval (55.6%).",
      rows: [
        { label: "Label-Free Count 1–6 (Routine)", sub: "Visible pointing with hand signs", val: M.stage2.lf_ec_16, fmt: "pct", color: "var(--blue)" },
        { label: "Object-Label Give-N (Occluded)", sub: "Full CP-knower across both seeds", val: M.stage2.ol_given_tc, fmt: "pct", color: "var(--teal)" },
        { label: "Label-Free Unseen 7–8 Count", sub: "Zero training clips counted past 6!", val: M.stage2.lf_ec_78, fmt: "pct", color: "var(--blue)" },
        { label: "Label-Free Give-N (Occluded)", sub: "5-knower on both seeds", val: M.stage2.lf_given_tc, fmt: "pct", color: "var(--blue)" },
        { label: "Object-Label Unseen 7–8 Count", sub: "s1 reached 88.3%", val: M.stage2.ol_ec_78, fmt: "pct", color: "var(--teal)" },
        { label: "No-Stage-1 Plain JEPA Give-N", sub: "Lost Stage-0 permanence", val: M.stage2.plain_given_tc, fmt: "pct", color: "var(--purple)" },
        { label: "Scrambled Control Unseen 7–8", sub: "0.8% = complete failure without order", val: Math.max(0.015, M.stage2.scr_ec_78), rawVal: M.stage2.scr_ec_78, fmt: "pct", color: "var(--red)" },
      ],
    },
    stage1: {
      title: "Stage 0 → 1: Five-Shortcut Hidden Object Tracking (240 Scenes)",
      takeaway:
        "Watching empty trays fill one block at a time lets Label-Free JEPA close ~73% of the gap to oracle human masks (81.4% vs. 92.3% on the hardest size-opposed hidden test, compared to 51.5% for a standard label-free JEPA).",
      rows: [
        { label: "Label-Free Stage-0 JEPA (Same Route)", sub: "Standard hidden addition/removal", val: M.stage1.label_free_e1, fmt: "pct", color: "var(--blue)" },
        { label: "Oracle Object-Label JEPA (Size-Opposed)", sub: "Uses ground-truth renderer IDs (upper bound)", val: M.stage1.obj_label_e4, fmt: "pct", color: "var(--teal)" },
        { label: "Label-Free Stage-0 JEPA (Size-Opposed)", sub: "Hardest E4 test, 0 human labels!", val: M.stage1.label_free_e4, fmt: "pct", color: "var(--blue)" },
        { label: "Plain JEPA Without Stage 0 (Size-Opposed)", sub: "Struggles when sizes confuse count", val: M.stage1.plain_e4, fmt: "pct", color: "var(--purple)" },
        { label: "Untrained Random Model", sub: "Before learning", val: M.stage1.untrained_e4, fmt: "pct", color: "#94a3b8" },
      ],
    },
  };

  const resBtns = document.querySelectorAll("#results-tabs .tab-btn");
  const resSub = document.getElementById("results-subtitle");
  const resBars = document.getElementById("results-bars");
  const resTake = document.getElementById("results-takeaway");

  function setResults(key) {
    resBtns.forEach((b) => b.classList.toggle("active", b.dataset.stage === key));
    const v = RESULT_VIEWS[key];
    resSub.textContent = v.title;
    resTake.innerHTML = `<strong>Takeaway:</strong> ${v.takeaway}`;
    resBars.innerHTML = v.rows.map((r) => {
      const disp = r.rawVal !== undefined ? r.rawVal : r.val;
      const valTxt = r.fmt === "pct" ? `${(disp * 100).toFixed(1)}%` : `${disp.toFixed(3)} ρ`;
      const pctW = Math.max(1.5, Math.min(100, r.val * 100));
      return `
        <div class="bar-row">
          <div class="bar-label">${r.label}<span class="bar-sub">${r.sub}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pctW}%;background:${r.color};"></div></div>
          <div class="bar-val">${valTxt}</div>
        </div>`;
    }).join("");
  }
  resBtns.forEach((b) => b.addEventListener("click", () => setResults(b.dataset.stage)));
  setResults("stage4_arith");

  /* ------------------------------------------------------------------
   * 5. Lightbox Modal for Full Technical Charts
   * ------------------------------------------------------------------ */
  const modal = document.getElementById("fig-modal");
  const modalImg = document.getElementById("modal-img");
  const modalCap = document.getElementById("modal-cap");

  document.querySelectorAll(".fig-card").forEach((c) => {
    c.addEventListener("click", () => {
      modalImg.src = c.dataset.full;
      modalCap.textContent = c.dataset.caption;
      modal.classList.add("open");
    });
  });

  function closeModal() {
    modal.classList.remove("open");
  }
  document.getElementById("modal-close").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });
})();
