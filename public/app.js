(() => {
  "use strict";

  const CUSTOM_CSV_STORAGE_KEY = "mugenArchiveCustomCsv";

  const DEFAULT_MISSIONS = [
    { label: "Say hello", question: "Hello Mugen!" },
    { label: "When do we meet?", question: "When does the club meet?" },
    { label: "Where do we meet?", question: "Where does the club meet?" },
    { label: "How to join?", question: "How can I join the anime club?" },
    { label: "Club rules", question: "What are the club rules?" },
    { label: "Next screening", question: "What anime are we screening next?" },
    { label: "Fees & dues", question: "Is there a membership fee?" },
    { label: "Beginner picks", question: "What beginner-friendly anime does the club recommend?" },
  ];

  const WELCOME_MESSAGE = {
    mode: "social",
    answer:
      "Welcome to the Nightfall Archive! I’m Mugen, your anime club guide. " +
      "Ask me about club meetings, membership, rules, events, screenings, recommendations, " +
      "accessibility, location, fees, or contacts—and you can also chat casually or ask for live web updates when search is enabled.",
    mugen_note:
      "Note: Starter rows in data/anime_club_faq.csv contain [REPLACE WITH VERIFIED ...] placeholders until our group updates them.",
    matched: false,
    isWelcome: true,
  };

  function getSessionId() {
    const key = "mugenArchiveSessionId";
    let id = window.sessionStorage.getItem(key);
    if (!id) {
      id =
        window.crypto && typeof window.crypto.randomUUID === "function"
          ? window.crypto.randomUUID()
          : `sess-${Date.now()}-${Math.random().toString(16).slice(2)}`;
      window.sessionStorage.setItem(key, id);
    }
    return id;
  }

  function loadStoredCustomCsv() {
    try {
      const raw = window.sessionStorage.getItem(CUSTOM_CSV_STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed.csv_text === "string" && typeof parsed.filename === "string") {
        return parsed;
      }
    } catch (_) {
      // Ignore storage parse errors
    }
    return null;
  }

  function saveStoredCustomCsv(filename, csvText) {
    try {
      window.sessionStorage.setItem(
        CUSTOM_CSV_STORAGE_KEY,
        JSON.stringify({ filename, csv_text: csvText })
      );
    } catch (_) {
      // Ignore quota errors
    }
  }

  function clearStoredCustomCsv() {
    try {
      window.sessionStorage.removeItem(CUSTOM_CSV_STORAGE_KEY);
    } catch (_) {
      // Ignore storage errors
    }
  }

  const state = {
    sessionId: getSessionId(),
    isSending: false,
    knowledge: null,
    activeModalFilter: "all",
    history: [],
    customCsv: loadStoredCustomCsv(),
  };

  // DOM elements
  const chatLog = document.getElementById("chatLog");
  const chatForm = document.getElementById("chatForm");
  const questionInput = document.getElementById("questionInput");
  const sendBtn = document.getElementById("sendBtn");
  const clearChatBtn = document.getElementById("clearChatBtn");
  const resetChatHeaderBtn = document.getElementById("resetChatHeaderBtn");
  const typingIndicator = document.getElementById("typingIndicator");
  const inputValidation = document.getElementById("inputValidation");
  const chatErrorBanner = document.getElementById("chatErrorBanner");
  const chatErrorText = document.getElementById("chatErrorText");
  const dismissErrorBtn = document.getElementById("dismissErrorBtn");

  const guideMoodBadge = document.getElementById("guideMoodBadge");
  const guideStatusText = document.getElementById("guideStatusText");
  const llmCapPill = document.getElementById("llmCapPill");
  const searchCapPill = document.getElementById("searchCapPill");
  const setupHintBanner = document.getElementById("setupHintBanner");
  const setupHintText = document.getElementById("setupHintText");

  const headerSourceText = document.getElementById("headerSourceText");
  const csvModeTag = document.getElementById("csvModeTag");
  const activeFilename = document.getElementById("activeFilename");
  const activeRowCount = document.getElementById("activeRowCount");
  const csvUploadInput = document.getElementById("csvUploadInput");
  const restoreDefaultCsvBtn = document.getElementById("restoreDefaultCsvBtn");
  const uploadFeedback = document.getElementById("uploadFeedback");
  const missionBoard = document.getElementById("missionBoard");

  const openGuideBtn = document.getElementById("openGuideBtn");
  const closeGuideBtn = document.getElementById("closeGuideBtn");
  const guideModal = document.getElementById("guideModal");
  const guideModalSubtitle = document.getElementById("guideModalSubtitle");
  const modalFilterRow = document.getElementById("modalFilterRow");
  const guideModalBody = document.getElementById("guideModalBody");

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    headers.set("X-Archive-Session", state.sessionId);
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const response = await fetch(url, { ...options, headers });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || `Request failed with status ${response.status}.`);
    }
    return data;
  }

  function setMood(mood, statusText) {
    guideMoodBadge.setAttribute("data-mood", mood);
    guideStatusText.textContent = statusText;
  }

  function showChatError(message) {
    chatErrorText.textContent = message;
    chatErrorBanner.classList.remove("hidden");
  }

  function hideChatError() {
    chatErrorBanner.classList.add("hidden");
  }

  function showUploadFeedback(message, kind) {
    uploadFeedback.textContent = message;
    uploadFeedback.classList.remove("hidden", "is-success", "is-error");
    uploadFeedback.classList.add(kind === "error" ? "is-error" : "is-success");
  }

  function scrollChatToBottom() {
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function updateCapabilitiesUI(capabilities) {
    if (!capabilities) return;
    const llm = capabilities.llm || {};
    const search = capabilities.web_search || {};

    llmCapPill.classList.remove("is-ready", "is-unconfigured");
    if (llm.configured) {
      llmCapPill.classList.add("is-ready");
      const label =
        llm.provider === "gemini"
          ? "Gemini"
          : llm.provider === "groq"
          ? "Groq"
          : "Connected";
      llmCapPill.textContent = `LLM: ${label}`;
    } else {
      llmCapPill.classList.add("is-unconfigured");
      llmCapPill.textContent = "LLM: Not Set";
    }

    searchCapPill.classList.remove("is-ready", "is-unconfigured");
    if (search.configured) {
      searchCapPill.classList.add("is-ready");
      searchCapPill.textContent = `Search: ${search.provider === "tavily" ? "Tavily" : "Connected"}`;
    } else {
      searchCapPill.classList.add("is-unconfigured");
      searchCapPill.textContent = "Search: Not Set";
    }

    const missing = [];
    if (!llm.configured) {
      missing.push("GEMINI_API_KEY (or OPENAI_API_KEY) for LLM conversation");
    }
    if (!search.configured) {
      missing.push("TAVILY_API_KEY (or BRAVE_SEARCH_API_KEY) for live web search");
    }

    if (missing.length > 0) {
      setupHintText.innerHTML =
        `<strong>Optional AI/Search Setup:</strong> Club guide CSV lookup works with zero keys. ` +
        `To unlock all modes, add server-side environment variables: <code>${missing.join("</code> and <code>")}</code>.`;
      setupHintBanner.classList.remove("hidden");
    } else {
      setupHintBanner.classList.add("hidden");
    }
  }

  function modeBadgeInfo(payload) {
    if (payload.isWelcome) {
      return null;
    }
    const mode = payload.mode || (payload.matched ? "club_guide" : "general_knowledge");
    if (mode === "club_guide") {
      return {
        label: payload.matched ? "Club Guide · Verified" : "Club Guide · Not Found",
        cls: "is-club",
      };
    }
    if (mode === "web_search") {
      return {
        label: payload.web_search_used ? "Live Web Search" : "Web Search Unavailable",
        cls: "is-web",
      };
    }
    if (mode === "social") {
      return {
        label: "Mugen · Social",
        cls: "is-social",
      };
    }
    return {
      label: "General Knowledge · Unverified",
      cls: "is-general",
    };
  }

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "message-row is-user";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "You";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const sender = document.createElement("div");
    sender.className = "msg-sender";
    sender.textContent = "Club Member";

    const body = document.createElement("p");
    body.className = "msg-body";
    body.textContent = text;

    bubble.append(sender, body);
    row.append(avatar, bubble);
    chatLog.appendChild(row);
    scrollChatToBottom();
  }

  function appendInlineNodes(parent, text) {
    const tokenRe = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
    let lastIndex = 0;
    let match;
    while ((match = tokenRe.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      const token = match[0];
      if (token.startsWith("**") && token.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = token.slice(2, -2);
        parent.appendChild(strong);
      } else if (token.startsWith("*") && token.endsWith("*")) {
        const em = document.createElement("em");
        em.textContent = token.slice(1, -1);
        parent.appendChild(em);
      } else if (token.startsWith("`") && token.endsWith("`")) {
        const code = document.createElement("code");
        code.className = "md-inline-code";
        code.textContent = token.slice(1, -1);
        parent.appendChild(code);
      }
      lastIndex = tokenRe.lastIndex;
    }
    if (lastIndex < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
  }

  function renderRichText(text) {
    const container = document.createElement("div");
    container.className = "msg-body-rich";
    const raw = String(text || "");
    const fenceParts = raw.split(/```/);

    fenceParts.forEach((part, idx) => {
      if (idx % 2 === 1) {
        const pre = document.createElement("pre");
        pre.className = "md-pre";
        const code = document.createElement("code");
        const firstNewline = part.indexOf("\n");
        code.textContent =
          firstNewline !== -1 && /^[a-z0-9_-]+$/i.test(part.slice(0, firstNewline).trim())
            ? part.slice(firstNewline + 1).replace(/\n$/, "")
            : part.replace(/^\n|\n$/g, "");
        pre.appendChild(code);
        container.appendChild(pre);
        return;
      }

      const lines = part.split(/\r?\n/);
      let listEl = null;
      let listType = null;

      function flushList() {
        if (listEl) {
          container.appendChild(listEl);
          listEl = null;
          listType = null;
        }
      }

      lines.forEach((line) => {
        const trimmed = line.trim();
        if (!trimmed) {
          flushList();
          return;
        }
        const ulMatch = /^[-*]\s+(.*)$/.exec(trimmed);
        const olMatch = /^\d+\.\s+(.*)$/.exec(trimmed);
        const hMatch = /^#{1,3}\s+(.*)$/.exec(trimmed);

        if (ulMatch) {
          if (listType !== "ul") {
            flushList();
            listEl = document.createElement("ul");
            listEl.className = "md-list";
            listType = "ul";
          }
          const li = document.createElement("li");
          appendInlineNodes(li, ulMatch[1]);
          listEl.appendChild(li);
        } else if (olMatch) {
          if (listType !== "ol") {
            flushList();
            listEl = document.createElement("ol");
            listEl.className = "md-list";
            listType = "ol";
          }
          const li = document.createElement("li");
          appendInlineNodes(li, olMatch[1]);
          listEl.appendChild(li);
        } else if (hMatch) {
          flushList();
          const h = document.createElement("h4");
          h.className = "md-heading";
          appendInlineNodes(h, hMatch[1]);
          container.appendChild(h);
        } else {
          flushList();
          const p = document.createElement("p");
          p.className = "md-p";
          appendInlineNodes(p, trimmed);
          container.appendChild(p);
        }
      });
      flushList();
    });

    return container;
  }

  function appendBotMessage(payload) {
    const row = document.createElement("div");
    row.className = "message-row is-bot";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "M";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const sender = document.createElement("div");
    sender.className = "msg-sender";

    const senderName = document.createElement("span");
    senderName.textContent = payload.isWelcome ? "Mugen · Nightfall Archive" : "Mugen";
    sender.appendChild(senderName);

    const badgeInfo = modeBadgeInfo(payload);
    if (badgeInfo) {
      const stateTag = document.createElement("span");
      stateTag.className = `mode-tag ${badgeInfo.cls}`;
      stateTag.textContent = badgeInfo.label;
      sender.appendChild(stateTag);
    }

    const body = renderRichText(payload.answer);

    bubble.append(sender, body);

    if (payload.mugen_note) {
      const aside = document.createElement("p");
      aside.className = "mugen-aside";
      aside.textContent = payload.mugen_note;
      bubble.appendChild(aside);
    }

    if (payload.matched && payload.source) {
      const sourceCard = document.createElement("div");
      sourceCard.className = "source-card";

      const head = document.createElement("div");
      head.className = "source-card-head";

      const badge = document.createElement("span");
      badge.className = "source-badge";
      badge.textContent = "From the club guide";

      const cat = document.createElement("span");
      cat.className = "source-cat";
      cat.textContent = `${payload.source.category} · Row ${payload.source.row_number}`;

      head.append(badge, cat);

      const qLine = document.createElement("p");
      qLine.className = "source-q";
      qLine.textContent = `Supporting entry: “${payload.source.question}”`;

      sourceCard.append(head, qLine);

      if (Array.isArray(payload.source.matched_terms) && payload.source.matched_terms.length > 0) {
        const termsLine = document.createElement("div");
        termsLine.className = "source-terms";
        termsLine.textContent =
          `Matched terms: ${payload.source.matched_terms.join(", ")} (score ${payload.score})`;
        sourceCard.appendChild(termsLine);
      }

      bubble.appendChild(sourceCard);
    }

    if (Array.isArray(payload.web_sources) && payload.web_sources.length > 0) {
      const webCard = document.createElement("div");
      webCard.className = "web-sources-card";

      const head = document.createElement("div");
      head.className = "source-card-head";

      const badge = document.createElement("span");
      badge.className = "source-badge";
      badge.textContent = "Web Search Sources";
      head.appendChild(badge);
      webCard.appendChild(head);

      const list = document.createElement("ul");
      list.className = "web-sources-list";

      payload.web_sources.forEach((src) => {
        if (!src || typeof src.url !== "string") return;
        const item = document.createElement("li");
        item.className = "web-source-item";

        const link = document.createElement("a");
        link.className = "web-source-link";
        link.href = src.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = src.title || src.url;

        const meta = document.createElement("span");
        meta.className = "web-source-meta";
        const dateLabel = src.published_date
          ? `Published: ${src.published_date}`
          : "Publication date not provided";
        meta.textContent = `${dateLabel} · ${src.url}`;

        item.append(link, meta);
        list.appendChild(item);
      });

      webCard.appendChild(list);
      bubble.appendChild(webCard);
    }

    if (Array.isArray(payload.related) && payload.related.length > 0) {
      const relRow = document.createElement("div");
      relRow.className = "related-row";

      const relLabel = document.createElement("span");
      relLabel.className = "related-label";
      relLabel.textContent = "Related:";
      relRow.appendChild(relLabel);

      payload.related.forEach((item) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "related-chip";
        chip.textContent = item.question;
        chip.addEventListener("click", () => submitQuestion(item.question));
        relRow.appendChild(chip);
      });

      bubble.appendChild(relRow);
    }

    row.append(avatar, bubble);
    chatLog.appendChild(row);
    scrollChatToBottom();
  }

  function renderMissionBoard(knowledge) {
    missionBoard.innerHTML = "";
    const prompts =
      knowledge && knowledge.source_mode === "custom" && Array.isArray(knowledge.entries)
        ? knowledge.entries.slice(0, 6).map((e) => ({
            label: e.question,
            question: e.question,
          }))
        : DEFAULT_MISSIONS;

    prompts.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mission-chip";
      btn.textContent = item.label;
      btn.title = item.question;
      btn.addEventListener("click", () => submitQuestion(item.question));
      missionBoard.appendChild(btn);
    });
  }

  function updateKnowledgeUI(summary) {
    state.knowledge = summary;
    const isCustom = summary.source_mode === "custom";

    headerSourceText.textContent = `${isCustom ? "Custom CSV" : "Starter CSV"} · ${summary.total_entries} rows`;
    csvModeTag.textContent = isCustom ? "Custom Session" : "Starter CSV";
    activeFilename.textContent = summary.filename || "anime_club_faq.csv";
    activeRowCount.textContent = String(summary.total_entries);
    restoreDefaultCsvBtn.classList.toggle("hidden", !isCustom);

    updateCapabilitiesUI(summary.capabilities);
    renderMissionBoard(summary);
    if (!guideModal.classList.contains("hidden")) {
      renderGuideModal();
    }
  }

  async function loadKnowledgeSummary() {
    try {
      let summary = await apiFetch("/api/knowledge");
      if (state.customCsv && summary.source_mode !== "custom") {
        summary = await apiFetch("/api/upload-csv", {
          method: "POST",
          body: JSON.stringify(state.customCsv),
        });
      }
      updateKnowledgeUI(summary);
    } catch (err) {
      headerSourceText.textContent = "Archive offline";
      showChatError(
        `Could not load the CSV knowledge source: ${err.message} Make sure the backend server is running.`
      );
    }
  }

  function resetConversation() {
    hideChatError();
    state.history = [];
    chatLog.innerHTML = "";
    appendBotMessage(WELCOME_MESSAGE);
    setMood("welcoming", "Lantern lit · Ready to help with club info, anime chat, & live search");
    questionInput.focus();
  }

  function autoResizeInput() {
    questionInput.style.height = "auto";
    questionInput.style.height = `${Math.min(questionInput.scrollHeight, 112)}px`;
  }

  function syncSendState() {
    const hasText = questionInput.value.trim().length > 0;
    sendBtn.disabled = state.isSending || !hasText;
    if (hasText) {
      inputValidation.classList.add("hidden");
      inputValidation.textContent = "";
    }
  }

  async function submitQuestion(rawText) {
    const trimmed = rawText.trim();
    if (!trimmed) {
      inputValidation.textContent = "Please enter a message first.";
      inputValidation.classList.remove("hidden");
      questionInput.focus();
      return;
    }

    if (state.isSending) {
      return;
    }

    hideChatError();
    inputValidation.classList.add("hidden");
    appendUserMessage(trimmed);

    const historySnapshot = state.history.slice(-10);

    if (rawText === questionInput.value) {
      questionInput.value = "";
      autoResizeInput();
    }

    state.isSending = true;
    syncSendState();
    typingIndicator.classList.remove("hidden");
    setMood("thinking", "Mugen is checking the archive & lanterns…");
    scrollChatToBottom();

    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const minWait = prefersReducedMotion
      ? Promise.resolve()
      : new Promise((resolve) => window.setTimeout(resolve, 200));

    try {
      const requestPayload = {
        question: trimmed,
        history: historySnapshot,
      };
      if (state.customCsv) {
        requestPayload.custom_csv = state.customCsv;
      }

      const [response] = await Promise.all([
        apiFetch("/api/ask", {
          method: "POST",
          body: JSON.stringify(requestPayload),
        }),
        minWait,
      ]);

      appendBotMessage(response);
      updateCapabilitiesUI(response.capabilities);

      state.history.push({ role: "user", content: trimmed, mode: response.mode || "" });
      state.history.push({
        role: "assistant",
        content: response.answer || "",
        mode: response.mode || "",
      });
      if (state.history.length > 20) {
        state.history = state.history.slice(-20);
      }

      if (response.mode === "club_guide" && response.matched && response.source) {
        setMood("found", `Club guide match in ${response.source.category}`);
      } else if (response.mode === "web_search" && response.web_search_used) {
        setMood("found", "Answered with live web search citations");
      } else if (response.mode === "social") {
        setMood("welcoming", "Lantern lit · Happy to chat!");
      } else if (response.mode === "general_knowledge") {
        setMood("welcoming", "General knowledge reply (not club-verified)");
      } else {
        setMood("puzzled", "No direct club guide match found");
      }
    } catch (err) {
      showChatError(`Unable to fetch an answer: ${err.message}`);
      setMood("puzzled", "Connection issue while reaching the archive server");
    } finally {
      state.isSending = false;
      typingIndicator.classList.add("hidden");
      syncSendState();
      questionInput.focus();
    }
  }

  async function handleCsvUpload(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) {
      return;
    }

    if (!file.name.toLowerCase().endsWith(".csv") && file.type !== "text/csv") {
      showUploadFeedback("Please choose a .csv spreadsheet file.", "error");
      csvUploadInput.value = "";
      return;
    }

    try {
      const csvText = await file.text();
      const summary = await apiFetch("/api/upload-csv", {
        method: "POST",
        body: JSON.stringify({
          filename: file.name,
          csv_text: csvText,
        }),
      });
      state.customCsv = { filename: summary.filename, csv_text: csvText };
      saveStoredCustomCsv(summary.filename, csvText);
      updateKnowledgeUI(summary);
      showUploadFeedback(
        `Loaded "${summary.filename}" (${summary.total_entries} rows) for this session.`,
        "success"
      );
      appendBotMessage({
        mode: "social",
        answer:
          `I’ve switched to your uploaded guide "${summary.filename}" (${summary.total_entries} entries). ` +
          "Ask me a question to search the new spreadsheet!",
        mugen_note: "Custom session spreadsheet active.",
        matched: false,
        isWelcome: true,
      });
      setMood("found", `Custom CSV active · ${summary.total_entries} rows loaded`);
    } catch (err) {
      showUploadFeedback(err.message, "error");
    } finally {
      csvUploadInput.value = "";
    }
  }

  async function handleRestoreDefaultCsv() {
    try {
      clearStoredCustomCsv();
      state.customCsv = null;
      const summary = await apiFetch("/api/reset-csv", { method: "POST" });
      updateKnowledgeUI(summary);
      showUploadFeedback(
        `Restored starter club guide (${summary.total_entries} entries).`,
        "success"
      );
      setMood("welcoming", "Default starter CSV restored");
    } catch (err) {
      showUploadFeedback(err.message, "error");
    }
  }

  function renderGuideModal() {
    if (!state.knowledge) {
      return;
    }
    const entries = state.knowledge.entries || [];
    const categories = ["all", ...(state.knowledge.categories || []).map((c) => c.name)];

    guideModalSubtitle.textContent = `${state.knowledge.filename} · ${entries.length} entries. Click any question to ask Mugen.`;

    modalFilterRow.innerHTML = "";
    categories.forEach((cat) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `filter-pill ${state.activeModalFilter === cat ? "is-active" : ""}`;
      btn.textContent = cat === "all" ? "All Categories" : cat;
      btn.addEventListener("click", () => {
        state.activeModalFilter = cat;
        renderGuideModal();
      });
      modalFilterRow.appendChild(btn);
    });

    guideModalBody.innerHTML = "";
    const filtered =
      state.activeModalFilter === "all"
        ? entries
        : entries.filter((e) => e.category === state.activeModalFilter);

    filtered.forEach((entry) => {
      const card = document.createElement("article");
      card.className = "guide-entry-card";

      const top = document.createElement("div");
      top.className = "guide-entry-top";

      const cat = document.createElement("span");
      cat.className = "guide-entry-cat";
      cat.textContent = `${entry.category} · Row ${entry.row_number}`;

      const askBtn = document.createElement("button");
      askBtn.type = "button";
      askBtn.className = "btn btn-secondary btn-sm";
      askBtn.textContent = "Ask Mugen";
      askBtn.addEventListener("click", () => {
        closeGuideModal();
        submitQuestion(entry.question);
      });

      top.append(cat, askBtn);

      const q = document.createElement("p");
      q.className = "guide-entry-q";
      q.textContent = entry.question;

      const a = document.createElement("p");
      a.className = "guide-entry-a";
      a.textContent = entry.answer;

      const kw = document.createElement("p");
      kw.className = "guide-entry-kw";
      kw.textContent = `Keywords: ${(entry.keywords || []).join(", ") || "—"}`;

      card.append(top, q, a, kw);
      guideModalBody.appendChild(card);
    });
  }

  function openGuideModal() {
    state.activeModalFilter = "all";
    renderGuideModal();
    guideModal.classList.remove("hidden");
    closeGuideBtn.focus();
  }

  function closeGuideModal() {
    guideModal.classList.add("hidden");
    openGuideBtn.focus();
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(questionInput.value);
  });

  questionInput.addEventListener("input", () => {
    autoResizeInput();
    syncSendState();
  });

  questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion(questionInput.value);
    }
  });

  clearChatBtn.addEventListener("click", resetConversation);
  resetChatHeaderBtn.addEventListener("click", resetConversation);
  dismissErrorBtn.addEventListener("click", hideChatError);
  csvUploadInput.addEventListener("change", handleCsvUpload);
  restoreDefaultCsvBtn.addEventListener("click", handleRestoreDefaultCsv);
  openGuideBtn.addEventListener("click", openGuideModal);
  closeGuideBtn.addEventListener("click", closeGuideModal);

  guideModal.addEventListener("click", (event) => {
    if (event.target === guideModal) {
      closeGuideModal();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !guideModal.classList.contains("hidden")) {
      closeGuideModal();
    }
  });

  resetConversation();
  renderMissionBoard(null);
  syncSendState();
  loadKnowledgeSummary();
})();
