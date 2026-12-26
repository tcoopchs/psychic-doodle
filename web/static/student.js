(() => {
  const lobbyView = document.getElementById("lobbyView");
  const workspace = document.getElementById("layout");
  const feed = document.getElementById("feed");
  const input = document.getElementById("answerInput");
  const sendBtn = document.getElementById("sendBtn");
  const guideDrawer = document.getElementById("guideDrawer");
  const passageDrawer = document.getElementById("passageDrawer");
  const passageToggleBtn = document.getElementById("passageToggleBtn");
  const guideToggleBtn = document.getElementById("guideToggleBtn");
  const lobbyBtn = document.getElementById("lobbyBtn");
  const restartBtn = document.getElementById("restartBtn");
  const progressPill = document.getElementById("progressPill");
  const turnPill = document.getElementById("turnPill");
  const skillChip = document.getElementById("skillChip");
  const launchErrorBanner = document.getElementById("launchErrorBanner");
  const passageBody = document.getElementById("passageBody");
  const passagePartCount = document.getElementById("passagePartCount");
  const passageHint = document.getElementById("passageHint");
  const clearBookmarksBtn = document.getElementById("clearBookmarksBtn");
  const spotBanner = document.getElementById("spotBanner");
  const spotBannerText = document.getElementById("spotBannerText");
  const revealLineBtn = document.getElementById("revealLineBtn");

  let appConfig = { app_env: "dev", show_inspector: true, bands: [], skills: [] };
  let catalogLessons = [];
  let selectedBand = 4;
  let selectedSkill = "vocab";
  let includeLegacy = false;

  let stateToken = null;
  let currentLessonId = null;
  let currentCarry = null;
  let currentLaunchToken = null;
  let isLessonLocked = false;
  let activeQuestionNumber = null;
  let lastStudentMessageEl = null;
  let currentPhase = "READY";
  let currentWorkbench = null;
  let personalBookmarks = new Set();
  let prevRevealedPartKeys = new Set();
  let lastWorkbenchFocusKey = "";
  let spotPending = false;

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  async function copyText(text, btn) {
    let copied = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch (_) {
      copied = false;
    }
    if (!copied) {
      const tmp = document.createElement("textarea");
      tmp.value = text;
      tmp.setAttribute("readonly", "");
      tmp.style.position = "fixed";
      tmp.style.left = "-9999px";
      document.body.appendChild(tmp);
      tmp.select();
      tmp.setSelectionRange(0, text.length);
      try {
        copied = document.execCommand("copy");
      } finally {
        document.body.removeChild(tmp);
      }
    }
    if (btn) {
      const prev = btn.textContent;
      btn.textContent = copied ? "Copied!" : "Select & Copy";
      if (copied) btn.classList.add("copied");
      setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove("copied");
      }, 2000);
    }
  }

  function showLobby() {
    guideDrawer.classList.remove("open");
    passageDrawer.classList.remove("open");
    workspace.classList.add("hidden");
    lobbyView.classList.remove("hidden");
    progressPill.classList.add("hidden");
    turnPill.classList.add("hidden");
    skillChip.classList.add("hidden");
    passageToggleBtn.classList.add("hidden");
    guideToggleBtn.classList.add("hidden");
    lobbyBtn.classList.add("hidden");
    restartBtn.classList.add("hidden");
    document.getElementById("lessonTitle").textContent = "Guided Reading Coach";
    document.getElementById("lessonSub").textContent = "Choose a reading or paste your previous exit ticket to continue.";
    if (window.location.search.includes("launch=")) {
      window.history.replaceState({}, "", "/");
    }
  }

  function showWorkspace() {
    lobbyView.classList.add("hidden");
    workspace.classList.remove("hidden");
    progressPill.classList.remove("hidden");
    turnPill.classList.remove("hidden");
    skillChip.classList.remove("hidden");
    passageToggleBtn.classList.remove("hidden");
    guideToggleBtn.classList.remove("hidden");
    restartBtn.classList.remove("hidden");
    lobbyBtn.classList.toggle("hidden", isLessonLocked);
  }

  function renderBandAndSkillFilters() {
    const bandBar = document.getElementById("bandFilterBar");
    bandBar.innerHTML = "";
    const bands = [...new Set(catalogLessons.map((l) => l.target_grade))].sort((a, b) => a - b);
    if (bands.length && !bands.includes(selectedBand)) {
      selectedBand = bands.includes(4) ? 4 : bands[0];
    }
    for (const b of bands) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn" + (selectedBand === b ? " active" : "");
      btn.textContent = `Band ${b}`;
      btn.addEventListener("click", () => {
        selectedBand = b;
        renderBandAndSkillFilters();
        renderLessonGrid();
      });
      bandBar.appendChild(btn);
    }

    const skillBar = document.getElementById("skillFilterBar");
    skillBar.innerHTML = "";
    const skills = appConfig.skills || [];
    const skillIds = skills.map((s) => s.id);
    if (skillIds.length && !skillIds.includes(selectedSkill)) {
      selectedSkill = skillIds.includes("vocab") ? "vocab" : skillIds[0];
    }
    for (const sk of skills) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn" + (selectedSkill === sk.id ? " active" : "");
      btn.textContent = sk.name;
      btn.addEventListener("click", () => {
        selectedSkill = sk.id;
        renderBandAndSkillFilters();
        renderLessonGrid();
      });
      skillBar.appendChild(btn);
    }
  }

  function renderLessonGrid() {
    const grid = document.getElementById("lessonGrid");
    grid.innerHTML = "";
    const filtered = catalogLessons.filter((l) => {
      if (selectedBand !== null && l.target_grade !== selectedBand) return false;
      if (selectedSkill && l.skill !== selectedSkill) return false;
      return true;
    });
    const skillObj = (appConfig.skills || []).find((s) => s.id === selectedSkill);
    const skillLabel = skillObj ? skillObj.name : selectedSkill;
    document.getElementById("catalogStats").textContent =
      `Band ${selectedBand} · ${skillLabel} (${filtered.length} ${filtered.length === 1 ? "starting lesson" : "starting lessons"})`;

    for (const item of filtered) {
      const card = document.createElement("div");
      card.className = "lesson-card";

      const top = document.createElement("div");
      top.className = "lesson-card-top";
      const bandBadge = document.createElement("span");
      bandBadge.className = "pill";
      bandBadge.textContent = item.rung_seq ? `Band ${item.target_grade} · Lesson ${item.rung_seq}` : `${item.band_label} (Demo)`;
      const skBadge = document.createElement("span");
      skBadge.className = "skill-chip";
      skBadge.textContent = item.skill_name;
      top.appendChild(bandBadge);
      top.appendChild(skBadge);

      const title = document.createElement("div");
      title.className = "lesson-card-title";
      title.textContent = item.title;

      const meta = document.createElement("div");
      meta.className = "lesson-card-meta";
      meta.textContent = `${item.word_count} words · ${item.part_count} parts · ${item.item_count} questions`;

      const startBtn = document.createElement("button");
      startBtn.type = "button";
      startBtn.className = "primary";
      startBtn.textContent = "Start Reading";
      startBtn.addEventListener("click", () => startLesson({ lessonId: item.lesson_id }));

      const bodyWrap = document.createElement("div");
      bodyWrap.appendChild(top);
      bodyWrap.appendChild(title);
      bodyWrap.appendChild(meta);

      card.appendChild(bodyWrap);
      card.appendChild(startBtn);
      grid.appendChild(card);
    }
  }

  async function loadCatalog() {
    const url = includeLegacy ? "/api/catalog?include_legacy=1" : "/api/catalog";
    const data = await apiJson(url);
    catalogLessons = data.lessons || [];
    renderBandAndSkillFilters();
    renderLessonGrid();
  }

  function renderHoldOverrideBox(container, ticket, suggestedBand) {
    const wrap = document.createElement("div");
    wrap.className = "override-box";

    const title = document.createElement("div");
    title.style.fontWeight = "700";
    title.style.fontSize = "0.88rem";
    title.style.marginBottom = "6px";
    title.textContent = "In-Class Teacher Override (Clears Hold Without Signing In)";
    wrap.appendChild(title);

    const row = document.createElement("div");
    row.className = "ticket-form-row";

    const pinInput = document.createElement("input");
    pinInput.type = "password";
    pinInput.placeholder = "Teacher PIN";
    pinInput.style.flex = "0 1 160px";

    const bandSel = document.createElement("select");
    bandSel.style.flex = "0 1 150px";
    for (const b of appConfig.bands || [4, 5, 6, 7, 8, 9, 10, 11, 12]) {
      const opt = document.createElement("option");
      opt.value = String(b);
      opt.textContent = `Band ${b}`;
      if (b === suggestedBand) opt.selected = true;
      bandSel.appendChild(opt);
    }

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "primary";
    btn.textContent = "Clear Hold & Start";

    const err = document.createElement("div");
    err.className = "muted";
    err.style.color = "#9a3412";
    err.style.marginTop = "6px";

    btn.addEventListener("click", async () => {
      err.textContent = "";
      btn.disabled = true;
      try {
        const res = await apiJson("/api/teacher/override", {
          method: "POST",
          body: JSON.stringify({
            pin: pinInput.value,
            ticket,
            target_band: Number(bandSel.value),
          }),
        });
        await startLesson({ launchToken: res.launch_token });
      } catch (e) {
        err.textContent = e.message;
        btn.disabled = false;
      }
    });

    row.appendChild(pinInput);
    row.appendChild(bandSel);
    row.appendChild(btn);
    wrap.appendChild(row);
    wrap.appendChild(err);
    container.appendChild(wrap);
  }

  function renderCooldownOverrideBox(container, ticket) {
    if (!appConfig.teacher_enabled) return;
    const details = document.createElement("details");
    details.style.marginTop = "10px";

    const sum = document.createElement("summary");
    sum.className = "muted";
    sum.style.cursor = "pointer";
    sum.style.fontSize = "0.84rem";
    sum.textContent = "Teacher Override (Unlock Today)";
    details.appendChild(sum);

    const wrap = document.createElement("div");
    wrap.className = "override-box";
    wrap.style.marginTop = "6px";

    const row = document.createElement("div");
    row.className = "ticket-form-row";

    const pinInput = document.createElement("input");
    pinInput.type = "password";
    pinInput.placeholder = "Teacher PIN";
    pinInput.style.flex = "0 1 160px";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "primary";
    btn.textContent = "Unlock Next Lesson";

    const err = document.createElement("div");
    err.className = "muted";
    err.style.color = "#9a3412";
    err.style.marginTop = "6px";

    btn.addEventListener("click", async () => {
      err.textContent = "";
      btn.disabled = true;
      try {
        const res = await apiJson("/api/teacher/override", {
          method: "POST",
          body: JSON.stringify({
            pin: pinInput.value,
            ticket,
            mode: "cooldown",
          }),
        });
        await startLesson({ launchToken: res.launch_token });
      } catch (e) {
        err.textContent = e.message;
        btn.disabled = false;
      }
    });

    row.appendChild(pinInput);
    row.appendChild(btn);
    wrap.appendChild(row);
    wrap.appendChild(err);
    details.appendChild(wrap);
    container.appendChild(details);
  }

  function formatCalendarDate(isoDate) {
    if (!isoDate) return "tomorrow";
    const parts = String(isoDate).split("-").map(Number);
    if (parts.length !== 3 || parts.some(Number.isNaN)) return isoDate;
    const d = new Date(parts[0], parts[1] - 1, parts[2]);
    return d.toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" });
  }

  function renderRouteResult(box, data, rawTicket, { inSummary = false } = {}) {
    box.innerHTML = "";
    box.classList.remove("hidden", "hold", "error");
    const prog = data.progression;
    const cd = data.cooldown || {};
    const status = cd.status || (prog.held ? "held" : (data.next_launch_token ? "ready" : "cooldown"));
    box.className = "route-result" + ((status === "held" || status === "cooldown") ? " hold" : status === "incomplete" || status === "missing_timestamp" ? " error" : "");

    const head = document.createElement("div");
    head.style.fontWeight = "700";
    if (status === "incomplete") {
      head.textContent = "This lesson was stopped before finishing and cannot unlock your next reading.";
    } else if (status === "missing_timestamp") {
      head.textContent = "This exit ticket does not include a valid completion timestamp.";
    } else if (status === "held") {
      head.textContent = "Check in with your teacher before starting your next reading.";
    } else if (status === "cooldown") {
      if (prog.decision === "UP") {
        head.textContent = `Strong work! You're moving up to Band ${prog.next_band} — Lesson ${prog.next_seq} tomorrow.`;
      } else if (prog.decision === "DOWN") {
        head.textContent = `You're done for today — tomorrow's reading is Band ${prog.next_band} — Lesson ${prog.next_seq}.`;
      } else {
        head.textContent = `Nice work! You're done for today.`;
      }
    } else if (prog.decision === "UP") {
      head.textContent = `Strong work! Moving up to Band ${prog.next_band} — Lesson ${prog.next_seq}.`;
    } else if (prog.decision === "DOWN") {
      head.textContent = `Adjusting to Band ${prog.next_band} — Lesson ${prog.next_seq} for a better fit.`;
    } else {
      head.textContent = `Ready for Band ${prog.next_band} — Lesson ${prog.next_seq}.`;
    }
    box.appendChild(head);

    const sub = document.createElement("div");
    sub.className = "muted";
    sub.style.marginTop = "4px";
    sub.textContent = `Last lesson: ${data.completed_lesson.title} (u=${data.accounting.u}, g=${data.accounting.g}, x=${data.accounting.x})`;
    box.appendChild(sub);

    if (status === "incomplete") {
      const note = document.createElement("div");
      note.style.marginTop = "6px";
      note.style.fontSize = "0.88rem";
      note.textContent = "Complete all 5 questions in a lesson to earn a valid exit ticket for the next reading.";
      box.appendChild(note);
    } else if (status === "missing_timestamp") {
      const note = document.createElement("div");
      note.style.marginTop = "6px";
      note.style.fontSize = "0.88rem";
      note.textContent = "Ask your teacher for a launch link, or start a band and skill lesson below.";
      box.appendChild(note);
    } else if (status === "held") {
      const note = document.createElement("div");
      note.style.marginTop = "6px";
      note.style.fontSize = "0.88rem";
      note.textContent = "Show this screen (or your exit ticket) to your teacher to pick your next band together.";
      box.appendChild(note);
      renderHoldOverrideBox(box, rawTicket, prog.next_band);
    } else if (status === "cooldown") {
      const unlockLabel = formatCalendarDate(cd.unlock_date);
      const nextLine = document.createElement("div");
      nextLine.style.marginTop = "8px";
      nextLine.style.fontSize = "0.9rem";
      const strong = document.createElement("strong");
      strong.textContent = `Next up (Band ${prog.next_band} · Lesson ${prog.next_seq}): ${data.next_lesson.title}`;
      const sk = document.createElement("span");
      sk.className = "skill-chip";
      sk.style.marginLeft = "8px";
      sk.textContent = data.next_lesson.skill_name;
      nextLine.appendChild(strong);
      nextLine.appendChild(sk);
      box.appendChild(nextLine);

      const note = document.createElement("div");
      note.style.marginTop = "6px";
      note.style.fontSize = "0.88rem";
      note.textContent = inSummary
        ? `Copy and save your exit ticket above. Come back on ${unlockLabel} and paste it on the home page to unlock your next lesson.`
        : `One lesson per day — this exit ticket unlocks on ${unlockLabel}. Keep it saved and paste it back then!`;
      box.appendChild(note);
      renderCooldownOverrideBox(box, rawTicket);
    } else if (data.next_launch_token) {
      const nextInfo = document.createElement("div");
      nextInfo.style.marginTop = "8px";
      nextInfo.style.display = "flex";
      nextInfo.style.alignItems = "center";
      nextInfo.style.justifyContent = "space-between";
      nextInfo.style.gap = "10px";
      nextInfo.style.flexWrap = "wrap";

      const lbl = document.createElement("div");
      lbl.innerHTML = "";
      const strong = document.createElement("strong");
      strong.textContent = `Next: ${data.next_lesson.title}`;
      const sk = document.createElement("span");
      sk.className = "skill-chip";
      sk.style.marginLeft = "8px";
      sk.textContent = data.next_lesson.skill_name;
      lbl.appendChild(strong);
      lbl.appendChild(sk);

      const goBtn = document.createElement("button");
      goBtn.type = "button";
      goBtn.className = "primary";
      goBtn.textContent = "Start Next Lesson →";
      goBtn.addEventListener("click", () => startLesson({ launchToken: data.next_launch_token }));

      nextInfo.appendChild(lbl);
      nextInfo.appendChild(goBtn);
      box.appendChild(nextInfo);
    }
  }

  function scrollFeedToElement(el, offset = 12) {
    if (!el) return;
    const feedRect = feed.getBoundingClientRect();
    const elRect = el.getBoundingClientRect();
    const targetTop = feed.scrollTop + (elRect.top - feedRect.top) - offset;
    feed.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
  }

  function populateSkillGuide(guide) {
    if (!guide) return;
    document.getElementById("guideHeading").textContent = guide.heading || "Skill Guide";
    document.getElementById("guideSummary").textContent = guide.summary || "";
    const ul = document.getElementById("guideChecks");
    ul.innerHTML = "";
    for (const item of guide.checks || []) {
      const li = document.createElement("li");
      li.textContent = item;
      ul.appendChild(li);
    }
    const ex = guide.worked_example;
    const exDiv = document.getElementById("guideExample");
    exDiv.innerHTML = "";
    if (ex) {
      const l1 = document.createElement("div");
      const s1 = document.createElement("strong");
      s1.textContent = "Quick example: ";
      l1.appendChild(s1);
      l1.appendChild(document.createTextNode(ex.claim));
      const l2 = document.createElement("div");
      l2.style.marginTop = "4px";
      const s2 = document.createElement("strong");
      s2.textContent = "What a reader checks: ";
      l2.appendChild(s2);
      l2.appendChild(document.createTextNode(ex.flaw));
      exDiv.appendChild(l1);
      exDiv.appendChild(l2);
    }
  }

  function populatePassageDrawer(revealed) {
    const parts = Array.isArray(revealed) ? revealed : [];
    const body = document.getElementById("passageDrawerBody");
    body.innerHTML = "";
    if (parts.length === 0) {
      passageToggleBtn.disabled = true;
      passageToggleBtn.textContent = "Full Passage";
      return;
    }
    passageToggleBtn.disabled = false;
    passageToggleBtn.textContent = `Full Passage (${parts.length} ${parts.length === 1 ? "part" : "parts"})`;
    for (const part of parts) {
      const chunk = document.createElement("div");
      chunk.className = "passage-chunk";
      const lbl = document.createElement("div");
      lbl.className = "passage-chunk-label";
      lbl.textContent = part.label;
      const txt = document.createElement("div");
      txt.textContent = part.text;
      chunk.appendChild(lbl);
      chunk.appendChild(txt);
      body.appendChild(chunk);
    }
  }

  function appendMessage(m) {
    const kind = m.kind || "tutor";
    const div = document.createElement("div");
    div.className = "msg " + (["meta", "ok", "coach", "miss", "yellow_card", "aside", "redirect", "challenge_denied", "student"].includes(kind) ? kind : "tutor");
    if (kind === "yellow_card") {
      const head = document.createElement("div");
      head.className = "yellow-card-head";
      const icon = document.createElement("span");
      icon.className = "yellow-card-icon";
      head.appendChild(icon);
      head.appendChild(document.createTextNode(m.badge || "YELLOW CARD — Copy-Paste Detected"));
      div.appendChild(head);
    } else if (kind === "aside" || kind === "redirect" || kind === "challenge_denied") {
      const head = document.createElement("div");
      head.className = "aside-head";
      head.textContent = m.badge || (kind === "aside" ? "Tutor Aside" : kind === "challenge_denied" ? "Challenge Denied" : "Back to the Reading");
      div.appendChild(head);
    } else if (m.badge) {
      const head = document.createElement("div");
      head.className = "aside-head";
      head.textContent = m.badge;
      div.appendChild(head);
    }
    div.appendChild(document.createTextNode(m.text));

    if (m.reanchor) {
      const ra = document.createElement("div");
      ra.className = "reanchor-callout";
      const rlbl = document.createElement("div");
      rlbl.className = "reanchor-label";
      rlbl.textContent = "Back to the question";
      const rbody = document.createElement("div");
      rbody.textContent = m.reanchor;
      ra.appendChild(rlbl);
      ra.appendChild(rbody);
      div.appendChild(ra);
    }

    feed.appendChild(div);
    return div;
  }

  function scrollPassageToElement(el, offset = 20) {
    if (!el || !passageBody) return;
    const bodyRect = passageBody.getBoundingClientRect();
    const elRect = el.getBoundingClientRect();
    const targetTop = passageBody.scrollTop + (elRect.top - bodyRect.top) - offset;
    passageBody.scrollTo({ top: Math.max(0, targetTop), behavior: "smooth" });
  }

  function updateBookmarkControls() {
    const canBookmark = currentPhase === "ATTEMPT_1" && currentWorkbench && !currentWorkbench.spot_active && (currentWorkbench.parts || []).length > 0;
    passageHint.classList.toggle("hidden", !canBookmark);
    clearBookmarksBtn.classList.toggle("hidden", personalBookmarks.size === 0 || (currentWorkbench && currentWorkbench.spot_active));
  }

  function renderWorkbench(wb, phase) {
    currentWorkbench = wb || null;
    currentPhase = phase || "READY";
    if (!wb || !Array.isArray(wb.parts) || wb.parts.length === 0) {
      passagePartCount.textContent = "Ready";
      spotBanner.classList.add("hidden");
      revealLineBtn.classList.add("hidden");
      passageBody.innerHTML = '<div class="passage-empty">Click <strong>Start Reading</strong> to open Part 1 of the passage.</div>';
      updateBookmarkControls();
      return;
    }

    const parts = wb.parts;
    passagePartCount.textContent = `${parts.length} ${parts.length === 1 ? "part" : "parts"}`;

    // Contextual Spot-the-Line / Evidence Banner
    if (wb.banner) {
      spotBannerText.textContent = wb.banner;
      spotBanner.className = "spot-banner";
      if (!wb.spot_active) {
        if (wb.highlight_style === "found") spotBanner.classList.add("found");
        else if (wb.highlight_style === "weigh_in") spotBanner.classList.add("weigh-in");
        else if (wb.highlight_style === "clue") spotBanner.classList.add("clue");
      }
      spotBanner.classList.remove("hidden");
      revealLineBtn.classList.toggle("hidden", !wb.spot_active);
      revealLineBtn.disabled = spotPending;
    } else {
      spotBanner.classList.add("hidden");
      revealLineBtn.classList.add("hidden");
    }

    const spotlightSet = new Set(wb.spotlight_paragraph_ids || []);
    const highlightSet = new Set(wb.highlighted_sentence_ids || []);
    const missedSet = new Set(wb.missed_sentence_ids || []);
    const vocabMatchBySid = new Map();
    if (wb.vocab_target && Array.isArray(wb.vocab_target.matches)) {
      for (const m of wb.vocab_target.matches) {
        if (!vocabMatchBySid.has(m.sid)) vocabMatchBySid.set(m.sid, m);
      }
    }

    const newPartKeys = new Set();
    for (const part of parts) {
      if (!prevRevealedPartKeys.has(part.key)) {
        newPartKeys.add(part.key);
      }
    }
    prevRevealedPartKeys = new Set(parts.map((p) => p.key));

    const canBookmark = phase === "ATTEMPT_1" && !wb.spot_active;
    const isHunting = Boolean(wb.spot_active);

    passageBody.innerHTML = "";
    let firstHighlightEl = null;
    let firstSpotlightEl = null;
    let firstVocabEl = null;
    let firstNewPartEl = null;

    for (const part of parts) {
      const partDiv = document.createElement("div");
      const isNewPart = newPartKeys.has(part.key);
      partDiv.className = "wb-part" + (isNewPart ? " is-new" : "");
      partDiv.dataset.partKey = part.key;
      if (isNewPart && !firstNewPartEl) firstNewPartEl = partDiv;

      const head = document.createElement("div");
      head.className = "wb-part-head";
      const lbl = document.createElement("span");
      lbl.className = "wb-part-label";
      lbl.textContent = part.label;
      head.appendChild(lbl);
      if (isNewPart) {
        const badge = document.createElement("span");
        badge.className = "wb-new-badge";
        badge.textContent = "New";
        head.appendChild(badge);
      }
      partDiv.appendChild(head);

      for (const para of part.paragraphs || []) {
        const pEl = document.createElement("p");
        const isSpot = spotlightSet.has(para.pid);
        pEl.className = "wb-para" + (isSpot ? " spotlight" : "");
        pEl.dataset.pid = para.pid;
        if (isSpot && !firstSpotlightEl) firstSpotlightEl = pEl;

        for (const sent of para.sentences || []) {
          const span = document.createElement("span");
          span.className = "wb-sent";
          span.dataset.sid = sent.sid;

          const isHighlighted = highlightSet.has(sent.sid);
          const isMissed = missedSet.has(sent.sid);

          if (isHighlighted) {
            if (wb.highlight_style === "found") span.classList.add("clue-found");
            else if (wb.highlight_style === "weigh_in") span.classList.add("clue-weigh-in");
            else span.classList.add("clue-active");
            if (!firstHighlightEl) firstHighlightEl = span;
          } else if (isMissed) {
            span.classList.add("spot-missed");
          } else if (isHunting) {
            span.classList.add("huntable");
            span.setAttribute("role", "button");
            span.setAttribute("tabindex", "0");
          } else if (canBookmark) {
            span.classList.add("bookmarkable");
            if (personalBookmarks.has(sent.sid)) span.classList.add("bookmarked");
          }

          // Render exact verbatim text, optionally underlining ONLY the vocab target word on Try 1
          const vmatch = vocabMatchBySid.get(sent.sid);
          if (vmatch && vmatch.start >= 0 && vmatch.end <= sent.text.length && vmatch.start < vmatch.end) {
            const before = sent.text.slice(0, vmatch.start);
            const target = sent.text.slice(vmatch.start, vmatch.end);
            const after = sent.text.slice(vmatch.end);
            if (before) span.appendChild(document.createTextNode(before));
            const mark = document.createElement("span");
            mark.className = "vocab-target-word";
            mark.textContent = target;
            if (!firstVocabEl) firstVocabEl = mark;
            span.appendChild(mark);
            if (after) span.appendChild(document.createTextNode(after));
          } else {
            span.appendChild(document.createTextNode(sent.text));
          }

          if (isHunting && !isMissed) {
            span.addEventListener("click", () => submitSpot({ sentenceId: sent.sid }));
            span.addEventListener("keydown", (ev) => {
              if (ev.key === "Enter" || ev.key === " ") {
                ev.preventDefault();
                submitSpot({ sentenceId: sent.sid });
              }
            });
          } else if (canBookmark) {
            span.addEventListener("click", () => {
              if (personalBookmarks.has(sent.sid)) {
                personalBookmarks.delete(sent.sid);
                span.classList.remove("bookmarked");
              } else {
                personalBookmarks.add(sent.sid);
                span.classList.add("bookmarked");
              }
              updateBookmarkControls();
            });
          }

          pEl.appendChild(span);
          if (sent.sep) {
            pEl.appendChild(document.createTextNode(sent.sep));
          }
        }
        partDiv.appendChild(pEl);
      }
      passageBody.appendChild(partDiv);
    }

    updateBookmarkControls();

    // Smart auto-scroll inside the pinned passage pane only when the focus target changes
    const focusKey = [
      phase,
      activeQuestionNumber || 0,
      (wb.highlighted_sentence_ids || []).join(","),
      (wb.spotlight_paragraph_ids || []).join(","),
      wb.vocab_target ? wb.vocab_target.word : "",
      [...newPartKeys].join(","),
    ].join("|");

    if (focusKey !== lastWorkbenchFocusKey) {
      lastWorkbenchFocusKey = focusKey;
      const scrollTarget = firstHighlightEl || firstSpotlightEl || firstVocabEl || firstNewPartEl;
      if (scrollTarget) {
        requestAnimationFrame(() => scrollPassageToElement(scrollTarget, 24));
      }
    }
  }

  function updateComposerState(data) {
    const done = data.phase === "DONE" || data.phase === "STOPPED";
    const spotLocked = Boolean(data.workbench && data.workbench.spot_active);
    input.disabled = done || spotLocked;
    sendBtn.disabled = done || spotLocked;
    input.placeholder =
      data.phase === "READY" ? "Type 'read' or click Start Reading..." :
      spotLocked ? "Spot the proving sentence on the left (or click 'Show me the line') to unlock Try 2..." :
      data.phase === "ATTEMPT_2" ? "Try again using the highlighted evidence in the passage..." :
      data.phase === "TWO_CHOICE" ? "Click Choice A or B above (or type A / B)..." :
      done ? "Lesson complete. Copy and save your exit ticket for tomorrow." :
      "Type your answer...";
    if (!done && !spotLocked) input.focus();
  }

  function renderBriefing(meta) {
    const box = document.createElement("div");
    box.className = "briefing-card";

    const kicker = document.createElement("div");
    kicker.className = "briefing-kicker";
    kicker.textContent = `What you are practicing — ${meta.skill_name}`;

    const goal = document.createElement("p");
    goal.className = "briefing-goal";
    goal.textContent = meta.learning_goal;

    const note = document.createElement("p");
    note.className = "briefing-note";
    note.textContent = "You'll read the passage in short chunks and work through 5 questions. Each question includes a Reading Tip, plus step-by-step coaching if you get stuck (at most 3 quick steps per question).";

    const actions = document.createElement("div");
    actions.className = "briefing-actions";

    const startBtn = document.createElement("button");
    startBtn.type = "button";
    startBtn.className = "primary";
    startBtn.textContent = "Start Reading";
    startBtn.addEventListener("click", () => {
      startBtn.disabled = true;
      submitAnswer("read", "Start Reading");
    });

    const guideBtn = document.createElement("button");
    guideBtn.type = "button";
    guideBtn.className = "link-btn";
    guideBtn.textContent = "Need a quick refresher? Open Skill Guide";
    guideBtn.addEventListener("click", () => guideDrawer.classList.add("open"));

    actions.appendChild(startBtn);
    actions.appendChild(guideBtn);
    box.appendChild(kicker);
    box.appendChild(goal);
    box.appendChild(note);
    box.appendChild(actions);
    feed.appendChild(box);
  }

  function renderItemView(view) {
    if (!view) return null;
    let anchorEl = null;
    if (view.passage_label) {
      const pill = document.createElement("div");
      pill.className = "passage-unlocked-pill";
      pill.id = `question-anchor-${view.item_number}`;
      pill.textContent = `${view.passage_label} opened in the Reading Passage ←`;
      anchorEl = pill;
      feed.appendChild(pill);
    }
    const q = document.createElement("div");
    q.className = "question-box";
    q.id = `question-card-${view.item_number}`;
    if (!anchorEl) anchorEl = q;

    const ql = document.createElement("div");
    ql.className = "question-label";
    ql.textContent = `Question ${view.item_number} of ${view.total_items}`;

    const qb = document.createElement("div");
    qb.className = "question-prompt";
    qb.textContent = view.prompt;

    q.appendChild(ql);
    q.appendChild(qb);

    if (view.watch_for) {
      const wf = document.createElement("div");
      wf.className = "watch-for";
      const strong = document.createElement("strong");
      strong.textContent = "Reading Tip: ";
      wf.appendChild(strong);
      wf.appendChild(document.createTextNode(view.watch_for));
      q.appendChild(wf);
    }

    feed.appendChild(q);
    return { anchor: anchorEl, card: q };
  }

  function renderTwoChoices(tc, challengeInfo) {
    if (!tc) return null;
    const box = document.createElement("div");
    box.className = "choice-box";

    const prompt = document.createElement("div");
    prompt.className = "choice-prompt";
    prompt.textContent = tc.prompt;
    box.appendChild(prompt);

    const buttons = [];
    for (const opt of tc.options) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "choice-btn";

      const keyEl = document.createElement("span");
      keyEl.className = "choice-key";
      keyEl.textContent = opt.key;

      const txtEl = document.createElement("span");
      txtEl.textContent = opt.text;

      btn.appendChild(keyEl);
      btn.appendChild(txtEl);
      btn.addEventListener("click", () => {
        for (const b of buttons) b.disabled = true;
        submitAnswer(opt.key, `Choice ${opt.key}: ${opt.text}`);
      });
      buttons.push(btn);
      box.appendChild(btn);
    }

    if (challengeInfo && challengeInfo.allowed) {
      const maxChars = challengeInfo.max_chars || 600;
      const footer = document.createElement("div");
      footer.className = "challenge-footer";

      const hint = document.createElement("span");
      hint.className = "challenge-hint";
      hint.textContent = "Think your Try 1 / Try 2 answer already covered the core idea?";

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "challenge-toggle-btn";
      toggleBtn.textContent = `Challenge the Call (${challengeInfo.remaining} left)`;

      footer.appendChild(hint);
      footer.appendChild(toggleBtn);
      box.appendChild(footer);

      const panel = document.createElement("div");
      panel.className = "challenge-panel hidden";

      const title = document.createElement("div");
      title.className = "challenge-title";
      title.textContent = `Replay Challenge Rules (${challengeInfo.remaining} of ${challengeInfo.max_per_lesson} left in this lesson)`;
      panel.appendChild(title);

      const rules = document.createElement("ul");
      rules.className = "challenge-rules";
      for (const ruleText of [
        "Defend ONLY what you already wrote on Try 1 and Try 2 — adding new facts from Choice A or B will not overturn the call.",
        "Point directly to how your earlier wording matched the passage evidence.",
        "One review per question and the ruling is final. If upheld, the miss flips to Guided.",
      ]) {
        const li = document.createElement("li");
        li.textContent = ruleText;
        rules.appendChild(li);
      }
      panel.appendChild(rules);

      const textarea = document.createElement("textarea");
      textarea.className = "challenge-input";
      textarea.rows = 3;
      textarea.maxLength = maxChars;
      textarea.placeholder = "Explain how your Try 1 / Try 2 answer already answered the question using the passage...";
      panel.appendChild(textarea);

      const actions = document.createElement("div");
      actions.className = "challenge-actions";

      const countLbl = document.createElement("span");
      countLbl.className = "challenge-count";
      countLbl.textContent = `0 / ${maxChars}`;
      textarea.addEventListener("input", () => {
        countLbl.textContent = `${textarea.value.length} / ${maxChars}`;
      });

      const btnGroup = document.createElement("div");
      btnGroup.className = "challenge-btn-group";

      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.textContent = "Cancel";
      cancelBtn.addEventListener("click", () => {
        panel.classList.add("hidden");
        toggleBtn.classList.remove("hidden");
      });

      const submitBtn = document.createElement("button");
      submitBtn.type = "button";
      submitBtn.className = "primary challenge-submit-btn";
      submitBtn.textContent = "Submit Challenge";
      submitBtn.addEventListener("click", () => {
        const defense = textarea.value.trim();
        if (!defense) {
          textarea.focus();
          return;
        }
        submitChallenge(defense);
      });

      btnGroup.appendChild(cancelBtn);
      btnGroup.appendChild(submitBtn);
      actions.appendChild(countLbl);
      actions.appendChild(btnGroup);
      panel.appendChild(actions);
      box.appendChild(panel);

      toggleBtn.addEventListener("click", () => {
        toggleBtn.classList.add("hidden");
        panel.classList.remove("hidden");
        textarea.focus();
        scrollFeedToElement(panel, 16);
      });
    } else if (challengeInfo && challengeInfo.used_on_item) {
      const note = document.createElement("div");
      note.className = "challenge-used-note";
      note.textContent = "Replay challenge already used on this question — pick Choice A or B above to continue.";
      box.appendChild(note);
    }

    feed.appendChild(box);
    return box;
  }

  function renderSummaryAndTicket(summary, ticket, nextStep) {
    const box = document.createElement("div");
    box.className = "summary-box";

    if (summary && summary.done === summary.total) {
      const checkin = document.createElement("div");
      checkin.className = "teacher-checkin-banner";
      const strong = document.createElement("strong");
      strong.textContent = "Call your teacher over now ";
      checkin.appendChild(strong);
      checkin.appendChild(
        document.createTextNode("to review your grade, effort strip, and exit ticket for credit.")
      );
      box.appendChild(checkin);
    }

    const heading = document.createElement("strong");
    heading.textContent = "Lesson Grade, Summary & HMAC-Signed Exit Ticket";
    box.appendChild(heading);

    if (summary && summary.grade) {
      const g = summary.grade;
      const tierClass = g.percent >= 80 ? "grade-strong" : g.percent >= 70 ? "grade-mid" : "grade-low";

      const gradeCard = document.createElement("div");
      gradeCard.className = `grade-hero ${tierClass}`;

      const badge = document.createElement("div");
      badge.className = "grade-badge";
      const letterEl = document.createElement("div");
      letterEl.className = "grade-letter";
      letterEl.textContent = g.letter;
      const pctEl = document.createElement("div");
      pctEl.className = "grade-percent";
      pctEl.textContent = `${g.percent}%`;
      badge.appendChild(letterEl);
      badge.appendChild(pctEl);

      const meta = document.createElement("div");
      meta.className = "grade-meta";
      const ptsLine = document.createElement("div");
      ptsLine.className = "grade-pts";
      ptsLine.textContent = `Assignment Score: ${g.points} / ${g.max_points} pts`;
      meta.appendChild(ptsLine);

      const subLine = document.createElement("div");
      subLine.className = "grade-sub";
      subLine.textContent = "Try 1 Unaided = 20 · Coached = 16 · Skipped Try 1 → Coached = 12 · Weigh-In = 10";
      meta.appendChild(subLine);

      const flags = [];
      if (g.try1_skips > 0) {
        flags.push(`Try-1 skips/blanks: ${g.try1_skips}`);
      }
      if (summary.yellow_cards > 0) {
        flags.push(`Copy-paste warnings: ${summary.yellow_cards}`);
      }
      if (summary.challenges_used > 0) {
        flags.push(`Replay challenges: ${summary.challenges_upheld || 0}/${summary.challenges_used} upheld`);
      }
      if (flags.length > 0) {
        const flagRow = document.createElement("div");
        flagRow.className = "grade-flags";
        for (const f of flags) {
          const pill = document.createElement("span");
          pill.className = "flag-pill";
          pill.textContent = f;
          flagRow.appendChild(pill);
        }
        meta.appendChild(flagRow);
      }

      gradeCard.appendChild(badge);
      gradeCard.appendChild(meta);
      box.appendChild(gradeCard);

      if (Array.isArray(g.items) && g.items.length > 0) {
        const strip = document.createElement("div");
        strip.className = "effort-strip";
        for (const it of g.items) {
          const chip = document.createElement("div");
          chip.className = `effort-chip status-${it.status}`;
          const top = document.createElement("div");
          top.className = "effort-chip-top";
          top.textContent = `Q${it.item} · ${it.points}/${it.max_points}`;
          const lbl = document.createElement("div");
          lbl.className = "effort-chip-lbl";
          lbl.textContent = it.tag;
          chip.appendChild(top);
          chip.appendChild(lbl);
          strip.appendChild(chip);
        }
        box.appendChild(strip);
      }
    }

    if (summary && summary.debrief && summary.debrief.body) {
      const debriefBox = document.createElement("div");
      debriefBox.className = "debrief-box";
      const dHead = document.createElement("div");
      dHead.className = "debrief-head";
      dHead.textContent = summary.debrief.headline || "Coach's Takeaway";
      const dBody = document.createElement("div");
      dBody.className = "debrief-body";
      dBody.textContent = summary.debrief.body;
      debriefBox.appendChild(dHead);
      debriefBox.appendChild(dBody);

      if (summary.done === summary.total) {
        const reflWrap = document.createElement("div");
        reflWrap.className = "reflection-row";
        const reflLbl = document.createElement("label");
        reflLbl.className = "reflection-label";
        reflLbl.textContent = "One thing I'll watch next time (optional):";
        const reflInput = document.createElement("input");
        reflInput.type = "text";
        reflInput.maxLength = 140;
        reflInput.placeholder = "e.g., Check both halves of the question before sending Try 1";
        reflWrap.appendChild(reflLbl);
        reflWrap.appendChild(reflInput);
        debriefBox.appendChild(reflWrap);
      }
      box.appendChild(debriefBox);
    }

    if (summary) {
      const grid = document.createElement("div");
      grid.className = "summary-grid";
      const tiles = [
        [summary.unaided, "Unaided (Try 1)"],
        [summary.guided, "With Coaching (Try 2)"],
        [summary.missed, "Recorded Miss"],
        [summary.weigh_in_caught, "Caught on Weigh-In"],
      ];
      for (const [num, lbl] of tiles) {
        const tile = document.createElement("div");
        tile.className = "stat-tile";
        const n = document.createElement("div");
        n.className = "stat-num";
        n.textContent = String(num);
        const l = document.createElement("div");
        l.className = "stat-lbl";
        l.textContent = lbl;
        tile.appendChild(n);
        tile.appendChild(l);
        grid.appendChild(tile);
      }
      box.appendChild(grid);
    }

    if (ticket) {
      const row = document.createElement("div");
      row.className = "ticket-row";

      const code = document.createElement("div");
      code.className = "ticket-code";
      code.textContent = ticket;

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "copy-ticket-btn";
      copyBtn.textContent = "Copy";
      copyBtn.setAttribute("aria-label", "Copy exit ticket to clipboard");
      copyBtn.addEventListener("click", () => copyText(ticket, copyBtn));

      row.appendChild(code);
      row.appendChild(copyBtn);
      box.appendChild(row);
    }

    if (nextStep && ticket) {
      const nextBox = document.createElement("div");
      renderRouteResult(nextBox, nextStep, ticket, { inSummary: true });
      box.appendChild(nextBox);
    }

    feed.appendChild(box);
    return box;
  }

  function faceSvg(status, note) {
    const title = (note || "Not started").replace(/"/g, "&quot;");
    const svgs = {
      upcoming: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.6" stroke-dasharray="3 2.5"/></svg>`,
      attempt_1: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/><circle cx="10.2" cy="12" r="1.4" fill="#1d4ed8"/><circle cx="17.8" cy="12" r="1.4" fill="#1d4ed8"/><line x1="11" y1="17.5" x2="17" y2="17.5" stroke="#1d4ed8" stroke-width="1.7" stroke-linecap="round"/></svg>`,
      attempt_2: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#eef2ff" stroke="#4338ca" stroke-width="1.8"/><path d="M8.5 9.6 L11.8 9.2" stroke="#4338ca" stroke-width="1.4" stroke-linecap="round"/><path d="M16.2 8.4 Q18 7.5 19.6 8.8" fill="none" stroke="#4338ca" stroke-width="1.4" stroke-linecap="round"/><circle cx="10.2" cy="12.5" r="1.4" fill="#4338ca"/><circle cx="17.8" cy="12.5" r="1.4" fill="#4338ca"/><path d="M10.5 18.2 L17.2 16.8" stroke="#4338ca" stroke-width="1.7" stroke-linecap="round"/></svg>`,
      weigh_in: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#fffbeb" stroke="#b45309" stroke-width="1.8"/><circle cx="10.6" cy="12" r="1.4" fill="#b45309"/><circle cx="18.2" cy="12" r="1.4" fill="#b45309"/><path d="M10.5 17.6 Q14 16.4 17.5 17.6" fill="none" stroke="#b45309" stroke-width="1.7" stroke-linecap="round"/></svg>`,
      unaided: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#f0fdf4" stroke="#15803d" stroke-width="1.8"/><circle cx="10.2" cy="11.6" r="1.5" fill="#15803d"/><circle cx="17.8" cy="11.6" r="1.5" fill="#15803d"/><path d="M9.4 16.2 Q14 20.6 18.6 16.2" fill="none" stroke="#15803d" stroke-width="1.9" stroke-linecap="round"/></svg>`,
      guided: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#f0fdfa" stroke="#0f766e" stroke-width="1.8"/><circle cx="10.2" cy="11.8" r="1.4" fill="#0f766e"/><circle cx="17.8" cy="11.8" r="1.4" fill="#0f766e"/><path d="M10.2 16.6 Q14 19.2 17.8 16.6" fill="none" stroke="#0f766e" stroke-width="1.8" stroke-linecap="round"/></svg>`,
      miss_caught: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#f1f5f9" stroke="#475569" stroke-width="1.8"/><circle cx="10.2" cy="12" r="1.4" fill="#475569"/><circle cx="17.8" cy="12" r="1.4" fill="#475569"/><path d="M10.5 17.2 Q14 18.4 17.5 16.8" fill="none" stroke="#475569" stroke-width="1.7" stroke-linecap="round"/></svg>`,
      miss: `<svg viewBox="0 0 28 28" width="28" height="28" role="img" aria-label="${title}"><title>${title}</title><circle cx="14" cy="14" r="11.5" fill="#fff7ed" stroke="#9a3412" stroke-width="1.8"/><path d="M8.5 9.2 L11.8 9.8" stroke="#9a3412" stroke-width="1.35" stroke-linecap="round"/><path d="M19.5 9.2 L16.2 9.8" stroke="#9a3412" stroke-width="1.35" stroke-linecap="round"/><circle cx="10.2" cy="12.4" r="1.4" fill="#9a3412"/><circle cx="17.8" cy="12.4" r="1.4" fill="#9a3412"/><path d="M9.6 18 Q11.8 16.4 14 18 Q16.2 19.6 18.4 18" fill="none" stroke="#9a3412" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    };
    return svgs[status] || svgs.upcoming;
  }

  function scrollToQuestion(itemNumber) {
    const card = document.getElementById(`question-card-${itemNumber}`);
    if (!card) return;
    const anchor = document.getElementById(`question-anchor-${itemNumber}`) || card;
    scrollFeedToElement(anchor, 14);
    card.classList.remove("flash-focus");
    void card.offsetWidth;
    card.classList.add("flash-focus");
  }

  function renderQuestionRail(rail, progress) {
    const container = document.getElementById("questionRail");
    if (!container || !Array.isArray(rail)) return;
    const done = progress ? progress.done : 0;
    const total = progress ? progress.total_items : rail.length;
    document.getElementById("railCount").textContent = `${done} / ${total}`;
    container.innerHTML = "";
    for (const item of rail) {
      const unlocked = item.status !== "upcoming";
      const row = document.createElement(unlocked ? "button" : "div");
      if (unlocked) {
        row.type = "button";
        row.title = `Jump to ${item.label}`;
        row.addEventListener("click", () => scrollToQuestion(item.number));
      } else {
        row.setAttribute("aria-disabled", "true");
      }
      row.className = `rail-item status-${item.status}` + (unlocked ? " rail-link" : "") + (item.current ? " current" : "");

      const textCol = document.createElement("div");
      const lbl = document.createElement("div");
      lbl.className = "rail-label";
      lbl.textContent = item.label;
      textCol.appendChild(lbl);
      if (item.note) {
        const sub = document.createElement("div");
        sub.className = "rail-note";
        sub.textContent = item.note;
        textCol.appendChild(sub);
      }

      const face = document.createElement("div");
      face.innerHTML = faceSvg(item.status, item.note);

      row.appendChild(textCol);
      row.appendChild(face);
      container.appendChild(row);
    }
  }

  function updateHeader(data) {
    document.getElementById("lessonTitle").textContent = `${data.lesson_meta.title} (${data.lesson_meta.band_label})`;
    skillChip.textContent = data.lesson_meta.skill_name;
    document.getElementById("lessonSub").textContent = data.lesson_meta.skill_frame;
    progressPill.textContent =
      data.phase === "READY" ? "Ready" :
      data.phase === "DONE" ? "Finished" :
      data.phase === "STOPPED" ? "Stopped" :
      `Question ${data.progress.item_index} / ${data.progress.total_items}`;
    turnPill.textContent =
      data.phase === "ATTEMPT_1" ? "Try 1 of 2" :
      (data.phase === "ATTEMPT_2" && data.workbench && data.workbench.spot_active) ? "Try 2 — Spot the Line" :
      data.phase === "ATTEMPT_2" ? "Try 2 of 2 (Coached)" :
      data.phase === "TWO_CHOICE" ? "Turn 3 of 3 (Weigh-In)" :
      "Max 3 turns / item";
  }

  function positionFeedAfterResponse({ isInitial, prevQuestionNumber, firstMsgEl, lastFeedbackEl, choiceEl, summaryEl, newItemEls }) {
    if (isInitial) {
      feed.scrollTop = 0;
      return;
    }
    if (prevQuestionNumber !== null) {
      const qCard = document.getElementById(`question-card-${prevQuestionNumber}`);
      const focusBottomEl = choiceEl || lastFeedbackEl || summaryEl;
      if (qCard && focusBottomEl) {
        const qRect = qCard.getBoundingClientRect();
        const bRect = focusBottomEl.getBoundingClientRect();
        if ((bRect.bottom - qRect.top) <= feed.clientHeight - 20) {
          scrollFeedToElement(qCard, 12);
        } else if (lastStudentMessageEl) {
          scrollFeedToElement(lastStudentMessageEl, 12);
        } else {
          scrollFeedToElement(focusBottomEl, 12);
        }
        return;
      }
      if (qCard) {
        scrollFeedToElement(qCard, 12);
        return;
      }
    }
    if (newItemEls && newItemEls.anchor) {
      scrollFeedToElement(newItemEls.anchor, 12);
      return;
    }
    if (firstMsgEl) scrollFeedToElement(firstMsgEl, 12);
  }

  function renderResponse(data, isInitial = false) {
    const prevQuestionNumber = activeQuestionNumber;
    stateToken = data.state_token;
    if (data.skill_guide) populateSkillGuide(data.skill_guide);
    populatePassageDrawer(data.revealed_passages);
    if (isInitial && data.phase === "READY") {
      renderBriefing(data.lesson_meta);
    }
    let firstMsgEl = null;
    let lastFeedbackEl = null;
    for (const m of data.messages || []) {
      const el = appendMessage(m);
      if (!firstMsgEl) firstMsgEl = el;
      if ((m.kind || "tutor") !== "meta") lastFeedbackEl = el;
    }
    const newItemEls = data.item_view ? renderItemView(data.item_view) : null;
    if (data.item_view) activeQuestionNumber = data.item_view.item_number;
    renderWorkbench(data.workbench, data.phase);
    const choiceEl = data.two_choices_view ? renderTwoChoices(data.two_choices_view, data.challenge) : null;
    const summaryEl = (data.summary || data.ticket)
      ? renderSummaryAndTicket(data.summary, data.ticket, data.next_step)
      : null;
    renderQuestionRail(data.question_rail, data.progress);
    updateHeader(data);

    positionFeedAfterResponse({
      isInitial,
      prevQuestionNumber,
      firstMsgEl,
      lastFeedbackEl,
      choiceEl,
      summaryEl,
      newItemEls,
    });

    updateComposerState(data);
  }

  async function submitSpot({ sentenceId = null, reveal = false } = {}) {
    if (spotPending || !stateToken) return;
    spotPending = true;
    revealLineBtn.disabled = true;
    try {
      const data = await apiJson("/api/spot", {
        method: "POST",
        body: JSON.stringify({
          state_token: stateToken,
          ...(sentenceId ? { sentence_id: sentenceId } : {}),
          ...(reveal ? { reveal: true } : {}),
        }),
      });
      stateToken = data.state_token;
      renderWorkbench(data.workbench, data.phase);
      updateHeader(data);
      updateComposerState(data);
    } catch (e) {
      appendMessage({ kind: "miss", text: `Error checking sentence: ${e.message}` });
    } finally {
      spotPending = false;
      revealLineBtn.disabled = false;
    }
  }

  async function submitAnswer(rawValue, displayLabel = null) {
    for (const b of feed.querySelectorAll(".choice-btn, .briefing-actions button.primary, .challenge-toggle-btn, .challenge-submit-btn")) {
      b.disabled = true;
    }
    lastStudentMessageEl = appendMessage({
      kind: "student",
      text: displayLabel || (rawValue.trim() === "" ? "(blank)" : rawValue),
    });
    feed.scrollTop = feed.scrollHeight;
    input.value = "";
    sendBtn.disabled = true;
    try {
      const data = await apiJson("/api/step", {
        method: "POST",
        body: JSON.stringify({ state_token: stateToken, answer: rawValue }),
      });
      renderResponse(data);
    } catch (e) {
      appendMessage({ kind: "miss", text: `Error: ${e.message}` });
    } finally {
      if (!input.disabled) sendBtn.disabled = false;
    }
  }

  async function submitChallenge(defenseText) {
    for (const b of feed.querySelectorAll(".choice-btn, .challenge-toggle-btn, .challenge-submit-btn")) {
      b.disabled = true;
    }
    for (const ta of feed.querySelectorAll(".challenge-input")) {
      ta.disabled = true;
    }
    lastStudentMessageEl = appendMessage({
      kind: "student",
      text: `Challenge: ${defenseText}`,
    });
    feed.scrollTop = feed.scrollHeight;
    sendBtn.disabled = true;
    try {
      const data = await apiJson("/api/challenge", {
        method: "POST",
        body: JSON.stringify({ state_token: stateToken, defense: defenseText }),
      });
      renderResponse(data);
    } catch (e) {
      appendMessage({ kind: "miss", text: `Error: ${e.message}` });
    } finally {
      if (!input.disabled) sendBtn.disabled = false;
    }
  }

  async function startLesson({ lessonId = null, carry = null, launchToken = null } = {}) {
    launchErrorBanner.classList.add("hidden");
    feed.innerHTML = "";
    activeQuestionNumber = null;
    lastStudentMessageEl = null;
    personalBookmarks = new Set();
    prevRevealedPartKeys = new Set();
    lastWorkbenchFocusKey = "";
    currentWorkbench = null;
    spotPending = false;
    guideDrawer.classList.remove("open");
    passageDrawer.classList.remove("open");

    const payload = launchToken
      ? { launch_token: launchToken }
      : { lesson_id: lessonId, ...(carry ? { carry } : {}) };
    const data = await apiJson("/api/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    currentLessonId = data.lesson_meta.lesson_id;
    currentCarry = carry;
    currentLaunchToken = launchToken || null;
    isLessonLocked = Boolean(data.lock_lesson);
    showWorkspace();
    renderResponse(data, true);
  }

  document.getElementById("ticketRouteForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const raw = document.getElementById("ticketInput").value.trim();
    const box = document.getElementById("ticketRouteResult");
    if (!raw) return;
    try {
      const data = await apiJson("/api/route-ticket", {
        method: "POST",
        body: JSON.stringify({ ticket: raw }),
      });
      renderRouteResult(box, data, raw);
    } catch (err) {
      box.className = "route-result error";
      box.textContent = err.message;
      box.classList.remove("hidden");
    }
  });

  document.getElementById("composer").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitAnswer(input.value);
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) document.getElementById("composer").requestSubmit();
    }
  });

  restartBtn.addEventListener("click", () => {
    if (currentLaunchToken) {
      startLesson({ launchToken: currentLaunchToken });
    } else if (currentLessonId) {
      startLesson({ lessonId: currentLessonId, carry: currentCarry });
    }
  });
  lobbyBtn.addEventListener("click", showLobby);
  guideToggleBtn.addEventListener("click", () => {
    passageDrawer.classList.remove("open");
    guideDrawer.classList.toggle("open");
  });
  document.getElementById("guideCloseBtn").addEventListener("click", () => guideDrawer.classList.remove("open"));
  passageToggleBtn.addEventListener("click", () => {
    guideDrawer.classList.remove("open");
    passageDrawer.classList.toggle("open");
  });
  document.getElementById("passageCloseBtn").addEventListener("click", () => passageDrawer.classList.remove("open"));

  revealLineBtn.addEventListener("click", () => submitSpot({ reveal: true }));
  clearBookmarksBtn.addEventListener("click", () => {
    personalBookmarks.clear();
    if (currentWorkbench) renderWorkbench(currentWorkbench, currentPhase);
  });

  document.getElementById("includeLegacyCheckbox").addEventListener("change", (e) => {
    includeLegacy = e.target.checked;
    loadCatalog();
  });

  async function boot() {
    appConfig = await apiJson("/api/config");
    document.getElementById("backendPill").textContent = `Coach: ${appConfig.backend} (${appConfig.model})`;
    if (appConfig.app_env !== "production" && appConfig.legacy_total > 0) {
      document.getElementById("legacyToggleWrap").classList.remove("hidden");
    }
    await loadCatalog();

    const params = new URLSearchParams(window.location.search);
    const launch = params.get("launch");
    if (launch) {
      try {
        await startLesson({ launchToken: launch });
      } catch (err) {
        showLobby();
        launchErrorBanner.textContent = `Launch link error: ${err.message}`;
        launchErrorBanner.classList.remove("hidden");
      }
    } else {
      showLobby();
    }
  }

  boot().catch((err) => {
    launchErrorBanner.textContent = `Failed to initialize app: ${err.message}`;
    launchErrorBanner.classList.remove("hidden");
  });
})();
