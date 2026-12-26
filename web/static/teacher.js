(() => {
  const loginCard = document.getElementById("loginCard");
  const consoleView = document.getElementById("consoleView");
  const logoutBtn = document.getElementById("logoutBtn");
  const loginError = document.getElementById("loginError");

  let catalogData = null;
  let lastDecodedResults = [];
  let lastTriage = null;
  let activeTriageFilter = "all";
  let activeSkillFilter = "";

  const SKILL_SHORT_LABELS = {
    vocab: "Vocab",
    main_idea: "Main Idea",
    inference: "Inference",
    text_structure: "Structure",
    argument_evidence: "Arg/Evid",
    craft_and_perspective: "Craft",
  };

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
      try { copied = document.execCommand("copy"); } finally { document.body.removeChild(tmp); }
    }
    if (btn) {
      const prev = btn.textContent;
      btn.textContent = copied ? "Copied!" : "Copy";
      setTimeout(() => { btn.textContent = prev; }, 1800);
    }
  }

  function showTab(tabName) {
    for (const btn of document.querySelectorAll(".tab-btn")) {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    }
    for (const name of ["decode", "mint", "catalog"]) {
      document.getElementById(`tab-${name}`).classList.toggle("hidden", name !== tabName);
    }
  }

  for (const btn of document.querySelectorAll(".tab-btn")) {
    btn.addEventListener("click", () => showTab(btn.dataset.tab));
  }

  function renderDecodedTicket(item) {
    const card = document.createElement("div");
    card.className = "card";
    if (!item.valid) {
      card.style.borderColor = "#fed7aa";
      card.style.background = "#fff7ed";
      card.textContent = `Invalid ticket (${item.raw || ""}): ${item.error}`;
      return card;
    }

    const prog = item.progression;
    const acc = item.accounting;
    const head = document.createElement("div");
    head.style.display = "flex";
    head.style.justifyContent = "space-between";
    head.style.alignItems = "center";
    head.style.flexWrap = "wrap";
    head.style.gap = "8px";

    const title = document.createElement("strong");
    title.textContent = `${item.completed_lesson.title} (Band ${prog.prev_band} · ${item.completed_lesson.skill_name || item.completed_lesson.skill})`;

    const decPill = document.createElement("span");
    decPill.className = "pill " + (prog.held ? "warn" : "ok");
    decPill.textContent = `${prog.decision} → Band ${prog.next_band}.${prog.next_seq}`;

    head.appendChild(title);
    head.appendChild(decPill);
    card.appendChild(head);

    const stats = document.createElement("div");
    stats.style.marginTop = "8px";
    stats.style.display = "flex";
    stats.style.gap = "14px";
    stats.style.flexWrap = "wrap";
    stats.style.alignItems = "center";
    stats.style.fontSize = "0.86rem";

    const strip = document.createElement("span");
    strip.className = "item-strip";
    for (const ch of (acc.items || "").split("")) {
      if (ch === "-") continue;
      const dot = document.createElement("span");
      dot.className = `item-dot ${ch}`;
      dot.textContent = ch;
      strip.appendChild(dot);
    }

    const txt = document.createElement("span");
    txt.textContent = `done=${acc.done} | u=${acc.u} g=${acc.g} x=${acc.x} | wc=${acc.wc} | yc=${acc.yc} | anchor=${acc.anchor} | bucket=${prog.bucket || "incomplete"}`;

    stats.appendChild(strip);
    stats.appendChild(txt);
    card.appendChild(stats);

    const rationale = document.createElement("div");
    rationale.className = "muted";
    rationale.style.marginTop = "6px";
    rationale.textContent = prog.rationale;
    card.appendChild(rationale);

    const cd = item.cooldown || {};
    if (cd.completed_at_iso || cd.status) {
      const tsLine = document.createElement("div");
      tsLine.className = "muted";
      tsLine.style.marginTop = "4px";
      tsLine.style.fontSize = "0.84rem";
      const when = cd.completed_at_iso ? new Date(cd.completed_at_iso).toLocaleString() : "No timestamp";
      const statusText =
        cd.status === "ready" ? "Unlocked (next calendar day reached)" :
        cd.status === "cooldown" ? `Locked until tomorrow (${cd.unlock_date})` :
        cd.status === "held" ? "Teacher Hold active" :
        cd.status === "incomplete" ? "Incomplete / stopped lesson" :
        "Missing timestamp";
      tsLine.textContent = `Completed: ${when} · Status: ${statusText}`;
      card.appendChild(tsLine);
    }

    if (prog.skill_health && prog.skill_health.vector && prog.skill_health.vector !== "------") {
      const shWrap = document.createElement("div");
      shWrap.className = "skill-health-strip";
      const shLbl = document.createElement("span");
      shLbl.className = "muted";
      shLbl.style.fontSize = "0.78rem";
      shLbl.textContent = "Band Skill Health:";
      shWrap.appendChild(shLbl);
      const order = prog.skill_health.order || Object.keys(SKILL_SHORT_LABELS);
      const bySk = prog.skill_health.by_skill || {};
      for (const sk of order) {
        const st = bySk[sk] || "-";
        const badge = document.createElement("span");
        badge.className = `skill-health-pill state-${st === "-" ? "unseen" : st}`;
        const icon = st === "1" ? "✓" : st === "0" ? "!" : st === "m" ? "~" : "·";
        badge.textContent = `${SKILL_SHORT_LABELS[sk] || sk} ${icon}`;
        badge.title = `${sk}: ${st === "1" ? "Cleared" : st === "m" ? "Instructional" : st === "0" ? "Frustration" : "Unseen"}`;
        shWrap.appendChild(badge);
      }
      card.appendChild(shWrap);
    }

    if (prog.flag_details && prog.flag_details.length > 0) {
      const fWrap = document.createElement("div");
      fWrap.style.marginTop = "8px";
      for (const fd of prog.flag_details) {
        const pill = document.createElement("span");
        pill.className = "flag-pill";
        pill.title = fd.description;
        pill.textContent = `${fd.code}: ${fd.description}`;
        fWrap.appendChild(pill);
      }
      card.appendChild(fWrap);
    }

    if (item.clear_hold_preview) {
      const fullUrl = window.location.origin + item.clear_hold_preview.launch_path;
      const row = document.createElement("div");
      row.className = "ticket-row";
      row.style.marginTop = "10px";
      const code = document.createElement("div");
      code.className = "ticket-code";
      code.textContent = fullUrl;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "primary";
      copyBtn.textContent = "Copy Clear-Hold Resume Link";
      copyBtn.addEventListener("click", () => copyText(fullUrl, copyBtn));
      row.appendChild(code);
      row.appendChild(copyBtn);
      card.appendChild(row);
    } else if (item.early_unlock_preview) {
      const fullUrl = window.location.origin + item.early_unlock_preview.launch_path;
      const row = document.createElement("div");
      row.className = "ticket-row";
      row.style.marginTop = "10px";
      const code = document.createElement("div");
      code.className = "ticket-code";
      code.textContent = fullUrl;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "primary";
      copyBtn.textContent = "Copy Same-Day Override Link";
      copyBtn.addEventListener("click", () => copyText(fullUrl, copyBtn));
      row.appendChild(code);
      row.appendChild(copyBtn);
      card.appendChild(row);
    }

    return card;
  }

  function populateMintSelectors() {
    if (!catalogData) return;
    const bandSel = document.getElementById("mintBand");
    const lessonSel = document.getElementById("mintLesson");
    bandSel.innerHTML = "";
    for (const row of catalogData.bands) {
      const opt = document.createElement("option");
      opt.value = String(row.band);
      opt.textContent = `Band ${row.band} (${row.rung_length} rung lessons)`;
      bandSel.appendChild(opt);
    }

    function updateLessonOptions() {
      const b = Number(bandSel.value);
      lessonSel.innerHTML = "";
      const autoOpt = document.createElement("option");
      autoOpt.value = "";
      autoOpt.textContent = `Auto (Band ${b}, Lesson 1)`;
      lessonSel.appendChild(autoOpt);

      const bandRow = catalogData.bands.find((r) => r.band === b);
      if (!bandRow) return;
      const flat = [];
      for (const sk of catalogData.skills) {
        for (const l of bandRow.skills[sk.id] || []) {
          flat.push({ ...l, skill_name: sk.name });
        }
      }
      flat.sort((a, b2) => (a.is_legacy - b2.is_legacy) || ((a.rung_seq || 999) - (b2.rung_seq || 999)));
      for (const l of flat) {
        const opt = document.createElement("option");
        opt.value = l.lesson_id;
        const tag = l.rung_seq ? `L${l.rung_seq}` : "Demo";
        opt.textContent = `[${tag}] ${l.skill_name} — ${l.title}`;
        lessonSel.appendChild(opt);
      }
    }

    bandSel.onchange = updateLessonOptions;
    updateLessonOptions();
  }

  function syncBaseUrlInputState() {
    const sel = document.getElementById("backendSelect");
    const urlInput = document.getElementById("backendBaseUrlInput");
    const isLocalLlm = sel.value === "local-llm";
    urlInput.disabled = !isLocalLlm;
    if (!isLocalLlm) {
      urlInput.value = "";
    }
  }

  document.getElementById("backendSelect").addEventListener("change", syncBaseUrlInputState);

  function renderBackends(data) {
    document.getElementById("teacherBackendPill").textContent = `Coach: ${data.active.backend} (${data.active.model})`;
    document.getElementById("backendNote").textContent = data.note || "";
    document.getElementById("backendSelect").value = data.active.backend;
    syncBaseUrlInputState();

    const switchForm = document.getElementById("backendSwitchForm");
    if (data.switching_enabled === false) {
      switchForm.classList.add("hidden");
    } else {
      switchForm.classList.remove("hidden");
    }

    const grid = document.getElementById("backendGrid");
    grid.innerHTML = "";
    for (const b of data.backends || []) {
      const card = document.createElement("div");
      card.className = "backend-card" + (b.id === data.active.backend ? " active" : "");

      const top = document.createElement("div");
      top.style.display = "flex";
      top.style.justifyContent = "space-between";
      top.style.alignItems = "center";
      top.style.gap = "6px";

      const title = document.createElement("strong");
      title.textContent = b.label;
      const status = document.createElement("span");
      status.className = "pill " + (b.configured ? "ok" : "warn");
      status.textContent = b.configured ? "Configured" : "Add Key";
      top.appendChild(title);
      top.appendChild(status);

      const details = document.createElement("div");
      details.className = "muted";
      details.style.marginTop = "6px";
      details.style.fontSize = "0.8rem";
      details.textContent = `Model: ${b.model || "—"} | Env: ${b.env_hint}`;

      card.appendChild(top);
      card.appendChild(details);
      grid.appendChild(card);
    }
  }

  function renderCatalogMatrix(data) {
    document.getElementById("catalogSummary").textContent =
      `Loaded ${data.rung_total} Wave 1/2 rung lessons + ${data.legacy_total} legacy demos (${data.total} total) from ${data.lessons_dir}`;

    const wrap = document.getElementById("catalogMatrix");
    const tbl = document.createElement("table");
    const thead = document.createElement("thead");
    const htr = document.createElement("tr");
    const th0 = document.createElement("th");
    th0.textContent = "Band";
    htr.appendChild(th0);
    for (const sk of data.skills) {
      const th = document.createElement("th");
      th.textContent = sk.name;
      htr.appendChild(th);
    }
    thead.appendChild(htr);
    tbl.appendChild(thead);

    const tbody = document.createElement("tbody");
    for (const row of data.bands) {
      const tr = document.createElement("tr");
      const td0 = document.createElement("td");
      td0.innerHTML = `<strong>Band ${row.band}</strong><div class="muted">${row.rung_length} rung</div>`;
      tr.appendChild(td0);
      for (const sk of data.skills) {
        const td = document.createElement("td");
        const items = row.skills[sk.id] || [];
        for (const it of items) {
          const d = document.createElement("div");
          d.style.marginBottom = "4px";
          const prefix = it.rung_seq ? `L${it.rung_seq}: ` : "[Demo] ";
          d.textContent = `${prefix}${it.title} (${it.word_count}w)`;
          td.appendChild(d);
        }
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    wrap.innerHTML = "";
    wrap.appendChild(tbl);
  }

  async function loadAuthenticatedData() {
    const [cat, backends] = await Promise.all([
      apiJson("/api/teacher/catalog"),
      apiJson("/api/teacher/backends"),
    ]);
    catalogData = cat;
    populateMintSelectors();
    renderCatalogMatrix(cat);
    renderBackends(backends);
  }

  document.getElementById("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    loginError.textContent = "";
    try {
      await apiJson("/api/teacher/login", {
        method: "POST",
        body: JSON.stringify({ pin: document.getElementById("pinInput").value }),
      });
      document.getElementById("pinInput").value = "";
      loginCard.classList.add("hidden");
      consoleView.classList.remove("hidden");
      logoutBtn.classList.remove("hidden");
      await loadAuthenticatedData();
    } catch (err) {
      loginError.textContent = err.message;
    }
  });

  logoutBtn.addEventListener("click", async () => {
    await apiJson("/api/teacher/logout", { method: "POST" });
    consoleView.classList.add("hidden");
    logoutBtn.classList.add("hidden");
    loginCard.classList.remove("hidden");
  });

  function matchesTriageFilter(item, filterKey, skillKey) {
    if (!item.valid) return filterKey === "all" && !skillKey;
    if (skillKey && (item.completed_lesson.skill || "") !== skillKey) return false;
    if (filterKey === "all") return true;
    const prog = item.progression;
    const acc = item.accounting;
    const flags = prog.flags || [];
    if (filterKey === "held") return Boolean(prog.held);
    if (filterKey === "frustration") return prog.bucket === "0";
    if (filterKey === "clear") return prog.bucket === "1";
    if (filterKey === "writing_gap") {
      return flags.includes("recognition_vs_writing_gap") || (acc.x >= 2 && acc.wc >= 2);
    }
    if (filterKey === "copy_paste") {
      return flags.includes("copy_paste_habit") || acc.yc >= 2;
    }
    if (filterKey === "bottleneck") {
      return flags.some((f) => f.startsWith("skill_bottleneck:"));
    }
    return true;
  }

  function renderFilteredDecodedList() {
    const box = document.getElementById("decodeResults");
    box.innerHTML = "";
    const shown = lastDecodedResults.filter((it) => matchesTriageFilter(it, activeTriageFilter, activeSkillFilter));
    if (shown.length === 0) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = "No decoded tickets match this filter.";
      box.appendChild(empty);
      return;
    }
    for (const item of shown) {
      box.appendChild(renderDecodedTicket(item));
    }
  }

  function renderTriageFilterBar(triage) {
    const bar = document.getElementById("decodeFilterBar");
    bar.innerHTML = "";
    if (!triage || triage.valid_count === 0) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    const fc = triage.filter_counts || {};
    const chips = [
      ["all", `All (${fc.all || 0})`],
      ["held", `Held (${fc.held || 0})`],
      ["frustration", `Frustration (${fc.frustration || 0})`],
      ["writing_gap", `Writing Gap (${fc.writing_gap || 0})`],
      ["copy_paste", `Copy-Paste (${fc.copy_paste || 0})`],
      ["bottleneck", `Skill Bottleneck (${fc.bottleneck || 0})`],
      ["clear", `Clear (${fc.clear || 0})`],
    ];
    for (const [key, label] of chips) {
      if (key !== "all" && (fc[key] || 0) === 0 && activeTriageFilter !== key) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn" + (activeTriageFilter === key && !activeSkillFilter ? " active" : "");
      btn.textContent = label;
      btn.addEventListener("click", () => {
        activeTriageFilter = key;
        activeSkillFilter = "";
        renderTriageFilterBar(triage);
        renderFilteredDecodedList();
      });
      bar.appendChild(btn);
    }
    if (activeSkillFilter) {
      const clearSk = document.createElement("button");
      clearSk.type = "button";
      clearSk.className = "chip-btn active";
      clearSk.textContent = `Skill: ${SKILL_SHORT_LABELS[activeSkillFilter] || activeSkillFilter} ✕`;
      clearSk.addEventListener("click", () => {
        activeSkillFilter = "";
        renderTriageFilterBar(triage);
        renderFilteredDecodedList();
      });
      bar.appendChild(clearSk);
    }
  }

  function renderTriageSummary(triage) {
    const wrap = document.getElementById("triageSummary");
    wrap.innerHTML = "";
    if (!triage || triage.valid_count === 0) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");

    const card = document.createElement("div");
    card.className = "triage-card";

    const head = document.createElement("div");
    head.className = "triage-head";
    const hTitle = document.createElement("strong");
    hTitle.textContent = `5-Second Class Triage (${triage.valid_count} valid${triage.invalid_count ? `, ${triage.invalid_count} invalid` : ""})`;
    head.appendChild(hTitle);
    card.appendChild(head);

    if (triage.mini_lesson_hint) {
      const hint = document.createElement("div");
      hint.className = "triage-hint";
      hint.textContent = triage.mini_lesson_hint;
      card.appendChild(hint);
    }

    const kpis = document.createElement("div");
    kpis.className = "triage-kpis";
    const b = triage.buckets || {};
    const d = triage.decisions || {};
    const tiles = [
      [b["1"] || 0, "Clear (4–5u)", "ok"],
      [b["m"] || 0, "Instructional", "mid"],
      [b["0"] || 0, "Frustration", "miss"],
      [d.HOLD || 0, "Teacher Holds", "warn"],
      [d.UP || 0, "Moving Up", "ok"],
    ];
    for (const [val, lbl, cls] of tiles) {
      const tile = document.createElement("div");
      tile.className = `stat-tile triage-tile-${cls}`;
      const num = document.createElement("div");
      num.className = "stat-num";
      num.textContent = String(val);
      const text = document.createElement("div");
      text.className = "stat-lbl";
      text.textContent = lbl;
      tile.appendChild(num);
      tile.appendChild(text);
      kpis.appendChild(tile);
    }
    card.appendChild(kpis);

    if (Array.isArray(triage.by_skill) && triage.by_skill.length > 0) {
      const tblWrap = document.createElement("div");
      tblWrap.className = "table-wrap";
      const tbl = document.createElement("table");
      tbl.innerHTML =
        "<thead><tr><th>Skill (click to filter)</th><th>Tickets</th><th>Clear</th><th>Instructional</th><th>Frustration</th><th>Avg Try-1 Unaided</th></tr></thead>";
      const tbody = document.createElement("tbody");
      for (const row of triage.by_skill) {
        const tr = document.createElement("tr");
        tr.className = "triage-skill-row";
        tr.style.cursor = "pointer";
        tr.addEventListener("click", () => {
          activeSkillFilter = activeSkillFilter === row.skill ? "" : row.skill;
          activeTriageFilter = "all";
          renderTriageFilterBar(triage);
          renderFilteredDecodedList();
        });
        for (const cellText of [
          row.skill_name,
          String(row.total),
          String(row.clear),
          String(row.instructional),
          String(row.frustration),
          `${row.avg_unaided} / 5`,
        ]) {
          const td = document.createElement("td");
          td.textContent = cellText;
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      tbl.appendChild(tbody);
      tblWrap.appendChild(tbl);
      card.appendChild(tblWrap);
    }

    if (Array.isArray(triage.flag_counts) && triage.flag_counts.length > 0) {
      const fRow = document.createElement("div");
      fRow.style.marginTop = "10px";
      for (const fc of triage.flag_counts) {
        const pill = document.createElement("span");
        pill.className = "flag-pill";
        pill.title = fc.description;
        pill.textContent = `${fc.code} (${fc.count})`;
        fRow.appendChild(pill);
      }
      card.appendChild(fRow);
    }

    wrap.appendChild(card);
  }

  document.getElementById("decodeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const raw = document.getElementById("decodeInput").value.trim();
    const box = document.getElementById("decodeResults");
    box.innerHTML = "";
    document.getElementById("triageSummary").classList.add("hidden");
    document.getElementById("decodeFilterBar").classList.add("hidden");
    if (!raw) return;
    try {
      const data = await apiJson("/api/teacher/decode", {
        method: "POST",
        body: JSON.stringify({ ticket: raw }),
      });
      lastDecodedResults = data.results || [];
      lastTriage = data.triage || null;
      activeTriageFilter = "all";
      activeSkillFilter = "";
      renderTriageSummary(lastTriage);
      renderTriageFilterBar(lastTriage);
      renderFilteredDecodedList();
    } catch (err) {
      box.textContent = `Error: ${err.message}`;
    }
  });

  document.getElementById("mintForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = document.getElementById("mintOutput");
    out.classList.remove("hidden");
    out.innerHTML = "";
    try {
      const res = await apiJson("/api/teacher/mint-link", {
        method: "POST",
        body: JSON.stringify({
          band: Number(document.getElementById("mintBand").value),
          lesson_id: document.getElementById("mintLesson").value || undefined,
          expires_days: Number(document.getElementById("mintExpires").value),
          from_ticket: document.getElementById("mintFromTicket").value.trim() || undefined,
          lock_lesson: document.getElementById("mintLock").checked,
          clear_hold: document.getElementById("mintClearHold").checked,
        }),
      });
      const fullUrl = window.location.origin + res.launch_path;
      const head = document.createElement("div");
      head.style.fontWeight = "700";
      head.textContent = `Launch link ready for: ${res.lesson.title} (Band ${res.lesson.target_grade} · ${res.lesson.skill_name})`;

      const row = document.createElement("div");
      row.className = "ticket-row";
      const code = document.createElement("div");
      code.className = "ticket-code";
      code.textContent = fullUrl;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "primary";
      copyBtn.textContent = "Copy Link";
      copyBtn.addEventListener("click", () => copyText(fullUrl, copyBtn));
      const openLink = document.createElement("a");
      openLink.href = res.launch_path;
      openLink.target = "_blank";
      openLink.rel = "noopener";
      openLink.className = "btn-link";
      openLink.textContent = "Open";
      row.appendChild(code);
      row.appendChild(copyBtn);
      row.appendChild(openLink);

      out.appendChild(head);
      out.appendChild(row);
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
    }
  });

  document.getElementById("backendSwitchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("backendSwitchStatus");
    status.style.color = "";
    status.textContent = "Switching backend...";
    try {
      const res = await apiJson("/api/teacher/backend", {
        method: "POST",
        body: JSON.stringify({
          backend: document.getElementById("backendSelect").value,
          model: document.getElementById("backendModelInput").value.trim() || undefined,
          base_url: document.getElementById("backendBaseUrlInput").value.trim() || undefined,
        }),
      });
      renderBackends(res);
      status.style.color = "#15803d";
      status.textContent = `Active coach switched to ${res.active.backend} (${res.active.model}).`;
    } catch (err) {
      status.style.color = "#9a3412";
      status.textContent = err.message;
    }
  });

  async function boot() {
    const sess = await apiJson("/api/teacher/session");
    if (!sess.teacher_enabled) {
      document.getElementById("loginSubtitle").textContent =
        "Teacher console is disabled in production until TEACHER_PIN is set in .env.";
      document.getElementById("loginForm").classList.add("hidden");
      return;
    }
    if (sess.app_env === "dev") {
      document.getElementById("loginSubtitle").textContent =
        "Enter TEACHER_PIN from .env (dev default is 1234 when TEACHER_PIN is unset).";
    }
    if (sess.authenticated) {
      loginCard.classList.add("hidden");
      consoleView.classList.remove("hidden");
      logoutBtn.classList.remove("hidden");
      await loadAuthenticatedData();
    }
  }

  boot().catch((err) => {
    loginError.textContent = err.message;
  });
})();
