/* Hana Model Studio — vanilla JS dashboard for the local Axum API. */
(() => {
  "use strict";

  const VIEW_META = {
    overview: { title: "Overview", crumb: "hana / overview", hint: "Serving state, dataset health and the latest run at a glance." },
    input: { title: "Dữ liệu đầu vào", crumb: "hana / data input", hint: "Chỉ cần đưa dữ liệu vào; Hana tự nhận diện và xử lý theo năng lực hiện có." },
    builder: { title: "Model Builder", crumb: "hana / model builder", hint: "Reuse an existing model family or save a new training configuration." },
    monitor: { title: "Theo dõi huấn luyện", crumb: "hana / training / monitor", hint: "Theo dõi tự động tài nguyên, tiến trình, kết quả và các lỗi cần xử lý." },
    datasets: { title: "Datasets", crumb: "hana / datasets", hint: "Processed splits, quality report and version history." },
    corpus: { title: "Vietnamese Corpus Manager", crumb: "hana / language / corpus", hint: "Quản lý JSONL có nguồn, giấy phép, kiểm duyệt và kiểm tra chất lượng trước khi huấn luyện." },
    knowledge: { title: "Knowledge Base · RAG", crumb: "hana / language / knowledge", hint: "Nhập tài liệu có nguồn, kiểm duyệt và tìm kiếm BM25 với mã trích dẫn." },
    models: { title: "Models", crumb: "hana / models", hint: "Served checkpoint and versioned models in the registry." },
    training: { title: "Training", crumb: "hana / training", hint: "Validation history, early stopping and tuning trials." },
    language: { title: "Language Model Lab", crumb: "hana / model lab / language model", hint: "Huấn luyện mô hình ngôn ngữ do Hana tự khởi tạo trọng số, không nạp model bên ngoài." },
    images: { title: "Image Lab", crumb: "hana / model lab / image lab", hint: "Tạo dataset PNG tổng hợp, huấn luyện classifier MLP và VAE ảnh nhỏ từ đầu, rồi sinh ảnh mẫu thật." },
    evaluation: { title: "Evaluation", crumb: "hana / evaluation", hint: "Held-out test metrics, confusion matrix and comparisons." },
    experiments: { title: "Experiments", crumb: "hana / experiments", hint: "Every JSON report under reports/metrics." },
    inference: { title: "Local Inference", crumb: "hana / local inference", hint: "Run predictions locally with a saved checkpoint; no AI provider API key is used." },
    workflow: { title: "Automation Workflow", crumb: "hana / model lab / automation", hint: "Run data-to-model steps in one guided workflow." },
    chat: { title: "Hana Chat", crumb: "hana / chat", hint: "Trao đổi với Hana và tra cứu kết quả từ các mô hình đã sẵn sàng." },
  };
  const PRIMARY_VIEWS = new Set(["input", "monitor", "corpus", "language", "chat"]);
  const SERIES_COLORS = ["#b8412a", "#2a6c66", "#996d14", "#38607d", "#6d4a7a"];
  const REFRESH_MS = 15000;
  const MONITOR_REFRESH_MS = 5000;

  function readSessionJson(key) {
    try {
      const value = sessionStorage.getItem(key);
      return value ? JSON.parse(value) : null;
    } catch (_) {
      return null;
    }
  }

  function writeSessionJson(key, value) {
    try { sessionStorage.setItem(key, JSON.stringify(value)); } catch (_) { /* session storage is optional */ }
  }

  function removeSessionValue(key) {
    try { sessionStorage.removeItem(key); } catch (_) { /* session storage is optional */ }
  }

  const state = {
    view: "input",
    apiKey: sessionStorage.getItem("hana.apiKey") || "",
    reviewerToken: sessionStorage.getItem("hana.reviewerToken") || "",
    autoRefresh: false,
    selectedExperiment: null,
    selectedExperiments: [],
    experimentDetail: null,
    instructionDatasetDetail: null,
    instructionSplitManifest: null,
    corpusExport: null,
    corpusFilters: { query: "", status: "all", domain: "all" },
    corpusReviewTarget: null,
    corpusQuality: null,
    knowledgeResults: null,
    experimentComparison: null,
    imageBlobUrls: [],
    imagePrediction: null,
    imageBatchPrediction: null,
    comfyuiJob: null,
    comfyuiStatus: null,
    mobileclipStatus: null,
    mobileclipReport: null,
    imageProbeFile: null,
    imageUploadClass: "",
    uploadedDataset: readSessionJson("hana.uploadedDataset"),
    trainingResult: readSessionJson("hana.trainingResult"),
    chatConversations: [],
    activeConversationId: null,
    workflowBusy: false,
    trainingBusy: false,
    lastAutomationError: readSessionJson("hana.lastAutomationError"),
    trainingPollTimer: null,
    monitorPollTimer: null,
    lastData: null,
    loadSeq: 0,
    timer: null,
    toastTimer: null,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const mainEl = $("#view");
  const bannerEl = $("#banner");
  const refreshBtn = $("#refresh-btn");
  const titleEl = $("#page-title");
  const crumbEl = $("#breadcrumb");
  const keyInput = $("#api-key");
  const autoInput = $("#auto-refresh");
  const updatedEl = $("#updated-at");
  const toastEl = $("#toast");

  // ------------------------------------------------------------------
  // Formatting and escaping
  // ------------------------------------------------------------------
  const esc = (value) => String(value ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");

  // Long filesystem paths: allow the browser to break after separators instead of mid-name.
  const wbrPath = (value) => esc(value).replace(/([\\/])/g, "$1<wbr>");

  function isNum(v) { return typeof v === "number" && Number.isFinite(v); }
  function fmtFloat(v, digits = 4) {
    if (!isNum(v)) return "—";
    return v.toFixed(digits).replace(/\.?0+$/, "") || "0";
  }
  function fmtLoss(v) { return isNum(v) ? v.toFixed(6) : "—"; }
  function fmtPct(v, digits = 2) { return isNum(v) ? `${(v * 100).toFixed(digits)}%` : "—"; }
  function fmtInt(v) { return isNum(v) ? v.toLocaleString("en-US") : "—"; }
  function fmtTime(sec) {
    if (!isNum(sec) || sec <= 0) return "—";
    return new Date(sec * 1000).toLocaleString(undefined, { year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  }
  function fmtTimeShort(sec) {
    if (!isNum(sec) || sec <= 0) return "—";
    return new Date(sec * 1000).toLocaleString(undefined, { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  }
  function modelName(v) { return v ? String(v).replace(/_/g, " ") : "—"; }
  function dash(v) { return v === null || v === undefined || v === "" ? "—" : String(v); }
  function autoConfigSummary(config) {
    if (!config || !config.enabled || !config.selected) return "";
    const selected = Object.entries(config.selected).map(([key, value]) => `${key}=${value}`).join(" · ");
    const overrides = Array.isArray(config.overrides) && config.overrides.length ? ` · override: ${config.overrides.join(", ")}` : "";
    return `Auto Tune (${config.workload}): ${selected}${overrides}`;
  }

  // ------------------------------------------------------------------
  // API client
  // ------------------------------------------------------------------
  async function api(path, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    if (state.apiKey) headers["x-api-key"] = state.apiKey;
    if (state.reviewerToken) headers["x-hana-reviewer-token"] = state.reviewerToken;
    if (options.body !== undefined) headers["content-type"] = "application/json";
    let res;
    try {
      res = await fetch(path, {
        method: options.method || "GET",
        headers,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        cache: "no-store",
      });
    } catch (err) {
      const error = new Error("Cannot reach the Hana API. Is the server running?");
      error.network = true;
      throw error;
    }
    let data = null;
    const text = await res.text();
    if (text) { try { data = JSON.parse(text); } catch (_) { data = null; } }
    if (!res.ok) {
      const detail = data && (data.detail || data.message || data.error) ? (data.detail || data.message || data.error) : `Request failed with status ${res.status}`;
      const error = new Error(detail);
      error.status = res.status;
      error.body = data;
      throw error;
    }
    return data;
  }

  // ------------------------------------------------------------------
  // Small view helpers
  // ------------------------------------------------------------------
  function ribbon(items) {
    return `<dl class="ribbon">${items.map((item) =>
      `<div class="ribbon-item"><dt>${esc(item.label)}</dt><dd class="${item.tone ? `is-${item.tone}` : ""}">${item.value}${item.sub ? `<small>${esc(item.sub)}</small>` : ""}</dd></div>`
    ).join("")}</dl>`;
  }

  function defGrid(defs) {
    return `<dl class="def-grid">${defs.map(([label, value, cls]) =>
      `<div><dt>${esc(label)}</dt><dd class="${cls || ""}">${value}</dd></div>`
    ).join("")}</dl>`;
  }

  function emptyState(title, body, command) {
    return `<div class="empty-state"><h3>${esc(title)}</h3>${body ? `<p>${body}</p>` : ""}${command ? `<pre>${esc(command)}</pre>` : ""}</div>`;
  }

  function skeleton() {
    return `<div class="panel"><div class="skeleton">
      <div class="skeleton-line w-40"></div>
      <div class="skeleton-line w-80"></div>
      <div class="skeleton-line w-65"></div>
      <div class="skeleton-line w-80"></div>
      <div class="skeleton-line w-40"></div>
    </div></div>`;
  }

  function table(headers, rows, opts = {}) {
    if (!rows.length) return "";
    const head = headers.map((h) => `<th scope="col" class="${h.num ? "num" : ""}">${esc(h.label)}</th>`).join("");
    const body = rows.map((row) => `<tr class="${row._class || ""}">${row.cells.map((cell) =>
      `<td class="${cell.num ? "num" : ""}${cell.cls ? ` ${cell.cls}` : ""}">${cell.html ?? esc(cell.text ?? "—")}</td>`
    ).join("")}</tr>`).join("");
    return `<div class="table-wrap"><table>${opts.caption ? `<caption>${esc(opts.caption)}</caption>` : ""}<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
  }

  function cells(list) {
    return list.map((value) => (typeof value === "object" && value !== null ? value : { text: value }));
  }

  function appendInstructionChatMessage(role, content, citations = []) {
    const feed = $("#instruction-chat-log");
    if (!feed) return;
    feed.querySelector(".chat-empty")?.remove();
    const message = document.createElement("article");
    message.className = `chat-message ${role === "user" ? "is-user" : "is-assistant"}`;
    const avatar = document.createElement("div");
    avatar.className = "chat-avatar";
    avatar.textContent = role === "user" ? "B" : "H";
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    const head = document.createElement("div");
    head.className = "chat-message-head";
    const speaker = document.createElement("strong");
    speaker.textContent = role === "user" ? "Bạn" : "Hana · Transformer";
    const time = document.createElement("time");
    time.textContent = new Date().toLocaleTimeString();
    head.append(speaker, time);
    const paragraph = document.createElement("p");
    paragraph.textContent = content;
    bubble.append(head, paragraph);
    if (Array.isArray(citations) && citations.length) {
      const sources = document.createElement("div");
      sources.className = "chat-citations";
      const label = document.createElement("strong");
      label.textContent = "Nguồn tham chiếu";
      sources.append(label);
      for (const citation of citations) {
        const link = document.createElement("a");
        link.href = citation.source_url || "#";
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = `[${citation.citation_id || "nguồn"}] ${citation.title || "Tài liệu"}`;
        sources.append(link);
      }
      bubble.append(sources);
    }
    message.append(avatar, bubble);
    feed.append(message);
    feed.scrollTop = feed.scrollHeight;
    return paragraph;
  }

  function setWorkflowProgress(step, status, detail) {
    const panel = $("#workflow-live-progress");
    if (!panel) return;
    const labels = ["Kiểm tra dữ liệu", "Huấn luyện mô hình", "Đánh giá tập test", "Hoàn tất báo cáo"];
    const current = Math.max(1, Math.min(4, Number(step) || 1));
    panel.hidden = false;
    panel.dataset.status = status;
    panel.innerHTML = `<div class="workflow-progress-head"><strong>${esc(status === "done" ? "Workflow hoàn tất" : status === "error" ? "Workflow gặp lỗi" : `Đang thực hiện bước ${current}/4`)}</strong><span>${esc(status === "done" ? "100%" : `${Math.round((current - 1) * 25)}%`)}</span></div><ol class="workflow-progress-list">${labels.map((label, index) => {
      const number = index + 1;
      const cls = status === "done" || number < current ? "is-done" : number === current ? (status === "error" ? "is-error" : "is-current") : "";
      return `<li class="${cls}"><span>${number < current || status === "done" ? "✓" : number}</span>${esc(label)}</li>`;
    }).join("")}</ol><p class="workflow-progress-detail" id="workflow-live-status">${esc(detail || "Hana đang xử lý…")}</p>`;
  }

  function updateTrainingStatus(status) {
    const running = Boolean(status && status.running);
    const text = running
      ? "Đang huấn luyện · máy chủ xác nhận job đang chạy. Loss/accuracy theo epoch sẽ cập nhật sau khi thuật toán trả kết quả."
      : "Máy chủ hiện không có job huấn luyện đang chạy.";
    ["#training-live-status", "#workflow-live-status"].forEach((selector) => {
      const el = $(selector);
      if (el) {
        el.hidden = false;
        el.dataset.running = String(running);
        el.textContent = text;
      }
    });
  }

  function startTrainingStatusPolling() {
    clearInterval(state.trainingPollTimer);
    const poll = async () => {
      try { updateTrainingStatus(await api("/api/training/status")); }
      catch (_) { /* the training request reports its own error */ }
    };
    poll();
    state.trainingPollTimer = setInterval(poll, 1000);
  }

  function stopTrainingStatusPolling() {
    clearInterval(state.trainingPollTimer);
    state.trainingPollTimer = null;
    api("/api/training/status").then(updateTrainingStatus).catch(() => {});
  }

  function renderChat(data) {
    const instructionReady = data.language?.conversation_pipeline?.chat_ready === true && data.language?.latest_instruction?.available === true;
    const instructionChat = `<section class="panel" style="margin-bottom:18px"><div class="panel-head"><h2>Hana AI · Chat với mô hình đã huấn luyện</h2><span class="tag ${instructionReady ? "tag-good" : "tag-warn"}">${instructionReady ? "Checkpoint sẵn sàng" : "Chưa có checkpoint được duyệt"}</span></div><p class="muted">\u0110\u01b0\u1ee3c sinh tr\u1ef1c ti\u1ebfp b\u1eb1ng Transformer Hana: tr\u1ecdng s\u1ed1 kh\u1edfi t\u1ea1o ng\u1eabu nhi\u00ean, pretraining t\u1eeb corpus \u0111\u00e3 duy\u1ec7t v\u00e0 Instruction SFT. Kh\u00f4ng d\u00f9ng m\u00f4 h\u00ecnh n\u1ec1n b\u00ean ngo\u00e0i.</p><div class="hana-chat-layout"><aside class="hana-chat-sidebar"><button class="btn btn-primary" id="instruction-chat-new" data-action="new-instruction-conversation" type="button" ${instructionReady ? "" : "disabled"}>＋ Cuộc trò chuyện mới</button><div id="instruction-chat-conversations"><p class="muted">Đang tải lịch sử…</p></div></aside><div class="hana-chat-main"><div id="instruction-chat-log" class="chat-feed" aria-live="polite"><div class="chat-empty">${instructionReady ? "Tạo cuộc trò chuyện mới hoặc chọn một cuộc trò chuyện đã lưu." : "Hana chưa có checkpoint hội thoại production. Cần hoàn tất pipeline dữ liệu, SFT và phê duyệt trước khi chat."}</div></div><form id="instruction-chat-form" class="chat-composer"><textarea id="instruction-chat-message" rows="2" maxlength="4000" placeholder="Nhắn tin với Hana…" required ${instructionReady ? "" : "disabled"}></textarea><button class="btn btn-primary" type="submit" ${instructionReady ? "" : "disabled"}>Gửi</button></form></div></div></section>`;
    return `<section class="chat-shell">${instructionChat}</section>`;
  }

  function renderLanguageLab(data) {
    const latest = data.latest || null;
    const report = latest && latest.report;
    const history = report && Array.isArray(report.history) ? report.history : [];
    const historyRows = history.slice(-12).reverse().map((item) => ({ cells: [item.epoch, fmtFloat(item.mean_loss, 5), fmtFloat(item.perplexity, 3), fmtFloat(item.validation_loss, 5), fmtFloat(item.validation_perplexity, 3)] }));
    const latestTransformer = data.latest_transformer || null;
    const transformerReport = latestTransformer && latestTransformer.report;
    const transformerHistory = transformerReport && Array.isArray(transformerReport.history) ? transformerReport.history : [];
    const transformerHistoryRows = transformerHistory.slice(-12).reverse().map((item) => ({ cells: [item.epoch, fmtFloat(item.train_loss, 5), fmtFloat(item.validation_loss, 5), fmtFloat(item.validation_perplexity, 3)] }));
    const latestInstruction = data.latest_instruction || null;
    const instructionReport = latestInstruction && latestInstruction.report;
    const instructionHistory = instructionReport && Array.isArray(instructionReport.history) ? instructionReport.history : [];
    const instructionDatasets = Array.isArray(data.instruction_datasets) ? data.instruction_datasets : [];
    const availableSplits = instructionDatasets.flatMap((dataset) => (dataset.splits || []).map((split) => ({...split, source_filename:dataset.source_filename})));
    const instructionDatasetRows = instructionDatasets.map((dataset) => ({ cells: [
      { html: `<strong>${esc(dataset.source_filename || dataset.dataset_id)}</strong><small class="muted">v${fmtInt(dataset.version_number || 1)} · ${dataset.parent_dataset_id ? `con của ${esc(dataset.parent_dataset_id)}` : "phiên bản gốc"}</small><small class="muted mono">${esc(dataset.dataset_id)}</small>` },
      { text: fmtInt(dataset.record_count), num: true },
      { text: fmtInt(dataset.duplicate_count), num: true },
      { text: fmtInt(dataset.quality && dataset.quality.short_responses_under_8_chars), num: true },
      { html: `<span class="mono">${esc(String(dataset.source_sha256 || "").slice(0, 16))}…</span>` },
      { text: `${fmtInt((dataset.reviewed_indices || []).length)} đã duyệt · ${fmtTimeShort(dataset.created_at)}` },
      { html: `<button class="btn btn-small" type="button" data-action="preview-instruction-dataset" data-dataset-id="${esc(dataset.dataset_id)}">Xem dữ liệu</button>`, num: true },
    ] }));
    const instructionHistoryRows = instructionHistory.slice(-12).reverse().map((item) => ({ cells: [item.epoch, fmtFloat(item.train_loss, 5), fmtFloat(item.validation_loss, 5), fmtFloat(item.validation_perplexity, 3)] }));
    const trainingRuns = Array.isArray(data.instruction_training_history) ? data.instruction_training_history : [];
    const experiments = Array.isArray(data.language_experiments) ? data.language_experiments : [];
    const evaluationSets = Array.isArray(data.evaluation_sets) ? data.evaluation_sets : [];
    const evaluationRuns = Array.isArray(data.evaluation_runs) ? data.evaluation_runs : [];
    const conversationPipeline = data.conversation_pipeline || {};
    const pipelineCorpora = Array.isArray(conversationPipeline.corpora) ? conversationPipeline.corpora : [];
    const newestCorpus = [...pipelineCorpora].sort((a, b) => Number(b.created_at || 0) - Number(a.created_at || 0))[0] || null;
    const pipelineSplitCounts = newestCorpus && newestCorpus.pretraining_split_counts || {};
    const pipelineBlockers = [];
    if (!newestCorpus) pipelineBlockers.push("Chưa có corpus có manifest để kiểm tra.");
    else {
      if (!newestCorpus.integrity_verified) pipelineBlockers.push("SHA-256 source không khớp manifest.");
      if (newestCorpus.pending_count > 0) pipelineBlockers.push(`${fmtInt(newestCorpus.pending_count)} bản ghi vẫn chờ duyệt.`);
      if (newestCorpus.license_unverified_count > 0) pipelineBlockers.push(`${fmtInt(newestCorpus.license_unverified_count)} bản ghi chưa xác minh license.`);
      if (newestCorpus.license_evidence_missing_count > 0) pipelineBlockers.push(`${fmtInt(newestCorpus.license_evidence_missing_count)} bản ghi thiếu URL bằng chứng license.`);
      if (newestCorpus.automated_reviewer_count > 0) pipelineBlockers.push(`${fmtInt(newestCorpus.automated_reviewer_count)} bản ghi mang nhãn reviewer tự động; không được tính là duyệt thủ công.`);
      if (!newestCorpus.pretraining_split_complete) pipelineBlockers.push("Chưa có đủ train / validation / test cho pretraining.");
      if (!newestCorpus.sft_split_complete) pipelineBlockers.push("Chưa có đủ train / validation / test cho Instruction SFT.");
    }
    if (!conversationPipeline.latest_transformer_available) pipelineBlockers.push("Chưa có Hana Transformer pretraining checkpoint.");
    if (!conversationPipeline.latest_instruction_available) pipelineBlockers.push("Chưa có instruction checkpoint để Chat sử dụng.");
    const pipelineCard = `<section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Conversation Training Pipeline · Trạng thái sẵn sàng</h3><span class="tag ${conversationPipeline.chat_ready ? "tag-good" : "tag-warn"}">${conversationPipeline.chat_ready ? "Có checkpoint Chat" : "Chưa sẵn sàng"}</span></div>
      <p class="muted">Đây là kiểm tra điều kiện và nguồn dữ liệu, không phải đánh giá chất lượng câu trả lời. API export và training vẫn xác minh lại hash, license, sidecar và split trước khi chạy.</p>
      ${newestCorpus ? `<dl class="def-grid"><div><dt>Corpus gần nhất</dt><dd class="mono">${esc(newestCorpus.corpus_id)}</dd></div><div><dt>Tổng bản ghi</dt><dd>${fmtInt(newestCorpus.record_count)}</dd></div><div><dt>Được đánh dấu duyệt</dt><dd>${fmtInt(newestCorpus.approved_count)}</dd></div><div><dt>Reviewer tự động (không hợp lệ)</dt><dd>${fmtInt(newestCorpus.automated_reviewer_count)}</dd></div><div><dt>Chờ duyệt / cần xử lý</dt><dd>${fmtInt(newestCorpus.pending_count)}</dd></div><div><dt>License chưa xác minh</dt><dd>${fmtInt(newestCorpus.license_unverified_count)}</dd></div><div><dt>Thiếu bằng chứng license</dt><dd>${fmtInt(newestCorpus.license_evidence_missing_count)}</dd></div><div><dt>Pretraining train / val / test</dt><dd>${fmtInt(pipelineSplitCounts.train)} / ${fmtInt(pipelineSplitCounts.validation)} / ${fmtInt(pipelineSplitCounts.test)}</dd></div><div><dt>Instruction SFT train / val / test</dt><dd>${fmtInt(newestCorpus.sft_split_counts && newestCorpus.sft_split_counts.train)} / ${fmtInt(newestCorpus.sft_split_counts && newestCorpus.sft_split_counts.validation)} / ${fmtInt(newestCorpus.sft_split_counts && newestCorpus.sft_split_counts.test)}</dd></div><div><dt>SHA-256 source</dt><dd>${newestCorpus.integrity_verified ? "Đã khớp" : "Không khớp"}</dd></div></dl>` : `<p class="muted">Chưa tìm thấy corpus để kiểm tra.</p>`}
      <div class="section-label" style="margin-top:14px">Các điều kiện còn thiếu</div><ul class="check-list">${pipelineBlockers.length ? pipelineBlockers.map((item)=>`<li>${esc(item)}</li>`).join("") : "<li>Không còn blocker được phát hiện trong trạng thái hiện tại.</li>"}</ul>
      <p class="panel-note">Transformer pretraining: ${conversationPipeline.latest_transformer_available ? "đã có checkpoint" : "chưa có checkpoint"} · Instruction SFT: ${conversationPipeline.latest_instruction_available ? "đã có checkpoint" : "chưa có checkpoint"} · Chat: ${conversationPipeline.chat_ready ? "có thể nạp checkpoint" : "đang khóa do thiếu checkpoint"}.</p></section>`;
    const experimentRows = experiments.slice(0, 12).map((run) => ({cells:[
      {html:`<label><input type="checkbox" class="language-experiment-choice" value="${esc(run.run_id)}"> ${esc(run.model_id || run.run_id)}</label>`},
      esc(run.dataset_id || "JSONL trực tiếp"), fmtFloat(run.train_loss,5), fmtFloat(run.validation_loss,5),
      `d${fmtInt(run.training_config && run.training_config.d_model)} · ${fmtInt(run.training_config && run.training_config.n_layers)} block · seed ${fmtInt(run.training_config && run.training_config.seed)}`,
      esc(String(run.checkpoint_sha256 || "chưa có").slice(0,16)), fmtTimeShort(run.completed_at)
    ]}));
    const evaluationSetRows = evaluationSets.map((set) => {
      const archived = set.archived === true || set.partition === "archived";
      return {cells:[esc(set.name),{html:`<span class="tag ${archived ? "tag-neutral" : set.partition === "test" ? "tag-warn" : "tag-accent"}">${esc(archived ? "archived" : set.partition || "validation")}</span>`},fmtInt(set.case_count),{html:Object.entries(set.category_counts || {}).filter(([,count])=>Number(count)>0).map(([category,count])=>`<span class="tag tag-neutral">${esc(category)} - ${fmtInt(count)}</span>`).join(" ") || "-"},fmtInt(set.grounded_case_count),esc(set.evaluation_set_id),{html:archived ? `<small class="muted">Bản trùng đã lưu để đối chiếu; không chạy lại.</small>` : `<div class="table-actions"><button class="btn btn-small" type="button" data-action="run-language-evaluation" data-evaluation-set-id="${esc(set.evaluation_set_id)}">Chạy thường</button><button class="btn btn-small btn-primary" type="button" data-action="run-language-grounded-evaluation" data-evaluation-set-id="${esc(set.evaluation_set_id)}">Chạy có RAG</button></div>`}]};
    });
    const evaluationRunRows = evaluationRuns.slice(0,8).map((run) => ({cells:[esc(run.run_id),esc(run.model_id),{html:`<span class="tag ${run.partition === "test" ? "tag-warn" : "tag-accent"}">${esc(run.partition || "validation")}</span><small class="muted">${(run.category_summary || []).map((item)=>`${esc(item.category)}: ${fmtInt(item.case_count)}`).join(" · ")}</small>`},fmtInt(run.case_count),`${fmtInt(run.exact_match_count)} (${fmtFloat((run.exact_match_rate || 0)*100,1)}%)`,run.grounding_pass_rate == null ? "—" : `${fmtInt(run.grounding_pass_count)}/${fmtInt(run.grounding_scored_cases)} (${fmtFloat(run.grounding_pass_rate*100,1)}%)`,`${fmtInt(run.rated_cases)} · ${run.average_human_rating == null ? "chưa chấm" : fmtFloat(run.average_human_rating,2)+"/5"}`,fmtTimeShort(run.created_at),{html:`<details><summary>Xem ${fmtInt(run.results && run.results.length)} câu</summary><p class="muted">${esc(run.grounding_scope || "Đánh giá exact match và chấm thủ công.")}</p>${(run.results || []).slice(0,30).map((item)=>`<article class="panel" style="margin:8px 0;padding:10px"><strong>${esc(item.category || "conversation")} · Câu ${item.case_index+1}: ${esc(item.instruction)}</strong><p><b>Đáp án chuẩn:</b> ${esc(item.expected_response)}</p><p><b>Hana:</b> ${esc(item.generated_response)}</p>${item.source_reference ? `<p class="muted"><b>Nguồn đáp án:</b> ${esc(item.source_reference)}</p>` : ""}${item.scoring_rubric ? `<p class="muted"><b>Rubric:</b> ${esc(item.scoring_rubric)}</p>` : ""}<p class="muted">Exact match: ${item.exact_match ? "Có" : "Không"} · Grounding: ${item.grounding_pass == null ? "không chấm" : item.grounding_pass ? "Đạt" : "Chưa đạt"} · Nguồn kỳ vọng: ${item.expected_source_retrieved ? "đã truy xuất" : "chưa truy xuất"} · Citation: ${item.expected_citation_used ? "được dùng" : "chưa dùng"} · Abstention: ${item.abstention_detected ? "có" : "không"} · Required-term coverage: ${item.required_terms_coverage == null ? "—" : fmtFloat(item.required_terms_coverage*100,1)+"%"}</p>${(item.retrieved_citations || []).map((citation)=>`<p class="muted">[${esc(citation.citation_id)}] ${esc(citation.title)} · <a href="${esc(citation.source_url)}" target="_blank" rel="noopener">Mở nguồn</a></p>`).join("")}<form class="evaluation-rating-form chat-composer" data-run-id="${esc(run.run_id)}" data-case-index="${item.case_index}"><select name="human_rating" required><option value="">Chấm 1–5</option>${[1,2,3,4,5].map((n)=>`<option value="${n}" ${Number(item.human_rating)===n?"selected":""}>${n}</option>`).join("")}</select><input name="review_note" value="${esc(item.review_note || "")}" placeholder="Nhận xét ngắn"><button class="btn btn-small" type="submit">Lưu đánh giá</button></form></article>`).join("")}${(run.results || []).length>30?`<p class="muted">Chỉ hiển thị 30/ ${run.results.length} câu đầu trong dashboard.</p>`:""}</details>`}]}));
    const trainingRunRows = trainingRuns.slice(0, 10).map((run) => ({ cells: [
      { html: `<strong>${esc(run.model_id || run.run_id)}</strong><small class="muted">${esc(run.dataset_id || "JSONL nhập trực tiếp")}</small>` },
      { html: `${esc(run.status || "—")}${run.status === "candidate_pending_approval" ? `<div style="margin-top:6px"><button class="btn btn-small btn-primary" type="button" data-action="promote-instruction-candidate" data-model-id="${esc(run.model_id || run.run_id)}">Duyệt & đưa vào Chat</button></div>` : ""}` },
      { text: fmtInt(run.report && run.report.training_examples), num: true },
      { text: fmtInt(run.report && run.report.validation_examples), num: true },
      { text: fmtFloat(run.test_evaluation && run.test_evaluation.loss, 4) },
      { text: fmtTimeShort(run.completed_at) },
    ] }));
    const datasetDetail = state.instructionDatasetDetail;
    const datasetPreview = datasetDetail ? `<section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Xem trước: ${esc(datasetDetail.dataset && datasetDetail.dataset.source_filename)}</h3><span class="tag tag-good">SHA-256 verified</span></div>
      <p class="muted">${fmtInt(datasetDetail.quality && datasetDetail.quality.record_count)} bản ghi · instruction trung bình ${fmtFloat(datasetDetail.quality && datasetDetail.quality.instruction_chars && datasetDetail.quality.instruction_chars.average, 1)} ký tự · response trung bình ${fmtFloat(datasetDetail.quality && datasetDetail.quality.response_chars && datasetDetail.quality.response_chars.average, 1)} ký tự · ${fmtInt(datasetDetail.quality && datasetDetail.quality.short_responses_under_8_chars)} response ngắn cần xem lại.</p>
      <form id="instruction-dataset-search-form" class="chat-composer"><input id="instruction-dataset-search" type="search" placeholder="Tìm trong instruction, input, response…"><button class="btn btn-primary" type="submit">Tìm</button></form>
      ${table([{label:"#",num:true},{label:"Instruction"},{label:"Input"},{label:"Response"},{label:"Smart Editor"}], (datasetDetail.records || []).map((record) => ({cells:[record.index + 1, record.instruction, record.input || "—", record.response, {html:`<details><summary class="btn btn-small">Sửa / duyệt</summary><form class="instruction-record-editor-form stack-form" data-record-index="${record.index}"><label class="field"><span>Instruction</span><textarea name="instruction" rows="2" required>${esc(record.instruction)}</textarea></label><label class="field"><span>Input</span><textarea name="input" rows="2">${esc(record.input || "")}</textarea></label><label class="field"><span>Response</span><textarea name="response" rows="3" required>${esc(record.response)}</textarea></label><label><input type="checkbox" name="approved"> Xác nhận bản ghi đã được duyệt</label><button class="btn btn-primary btn-small" type="submit">Lưu thành phiên bản mới</button></form></details>`}]})))}
      <section class="panel" style="margin-top:14px"><div class="panel-head"><h4>Training Split Manager</h4><span class="tag tag-accent">Seeded · leakage-aware</span></div><p class="muted">Các bản ghi có cùng instruction + input đã chuẩn hóa sẽ luôn nằm cùng một tập, tránh rò rỉ câu hỏi giữa train và validation.</p><form id="instruction-split-form" class="chat-composer"><input name="seed" type="number" value="42" aria-label="Seed"><input name="validation_fraction" type="number" min="0.05" max="0.5" step="0.05" value="0.2" aria-label="Validation fraction"><button class="btn btn-primary" type="submit">Tạo split manifest</button></form>${state.instructionSplitManifest && state.instructionSplitManifest.dataset_id === datasetDetail.dataset.dataset_id ? `<p class="panel-note">Split ID: <code>${esc(state.instructionSplitManifest.split_id)}</code> · Train ${fmtInt(state.instructionSplitManifest.train_count)} · Validation ${fmtInt(state.instructionSplitManifest.validation_count)} · seed ${state.instructionSplitManifest.seed}. Manifest hash: ${esc(String(state.instructionSplitManifest.manifest_sha256 || "").slice(0,16))}…</p>` : `<p class="panel-note">Chưa tạo split manifest cho phiên bản này.</p>`}</section>
      <p class="panel-note">Hiển thị ${fmtInt(datasetDetail.records && datasetDetail.records.length)} / ${fmtInt(datasetDetail.pagination && datasetDetail.pagination.total)} kết quả. Bản ghi bị cảnh báo không tự động bị xóa.</p></section>` : "";
    return `<section class="language-lab">
      <div class="section-intro"><span class="smart-input-kicker">HANA · TRAIN FROM RANDOM INITIALIZATION</span><h2>Mô hình ngôn ngữ tự xây dựng</h2><p>Huấn luyện trọng số mới trực tiếp bằng Rust. Không tải Qwen, GPT hay mô hình có sẵn.</p></div>
      <div class="notice notice-warn"><strong>Trạng thái chính xác:</strong> Bigram là baseline. Transformer là decoder-only nhiều block, dùng causal multi-head self-attention, BPE tiếng Việt, LayerNorm và FFN; trọng số được khởi tạo ngẫu nhiên. Bên dưới có thêm huấn luyện instruction chỉ tính loss trên câu trả lời của Hana. Đây vẫn là mô hình nhỏ thử nghiệm, chưa phải LLM quy mô lớn và chưa được chứng minh có khả năng trả lời tiếng Việt tốt.</div>
      <section class="panel"><div class="panel-head"><h3>Auto Tune · Phần cứng hiện tại</h3><span class="tag tag-accent">${esc(data.hardware?.accelerator || "unknown").toUpperCase()}</span></div><dl class="def-grid"><div><dt>CPU host / hiệu lực</dt><dd>${fmtInt(data.hardware?.host_logical_cores)} / ${fmtInt(data.hardware?.logical_cores)}</dd></div><div><dt>Total RAM</dt><dd>${data.hardware?.total_memory_mb == null ? "Không đọc được" : `${fmtInt(data.hardware.total_memory_mb)} MB`}</dd></div><div><dt>Available RAM</dt><dd>${data.hardware?.available_memory_mb == null ? "Không đọc được" : `${fmtInt(data.hardware.available_memory_mb)} MB`}</dd></div><div><dt>Auto memory budget</dt><dd>${fmtInt(data.hardware?.memory_budget_mb)} MB</dd></div><div><dt>GPU inventory</dt><dd>${fmtInt((data.hardware?.gpu_devices || []).length)} · ${data.hardware?.gpu_backend_supported ? "backend khả dụng" : "chưa có GPU backend"}</dd></div><div><dt>Parallelism</dt><dd>${esc(data.hardware?.training_parallelism || "unknown")}</dd></div></dl><p class="panel-note">Auto Tune dùng preset thận trọng theo phần cứng và kích thước dữ liệu. Dù có phát hiện GPU, build hiện tại vẫn train CPU đơn luồng; đây không phải benchmark tối ưu hiệu năng.</p>${(data.auto?.policy || []).map((note) => `<p class="muted">• ${esc(note)}</p>`).join("")}</section>
      ${pipelineCard}
      <div class="grid grid-2 language-grid">
        <section class="panel"><div class="panel-head"><h3>1. Dữ liệu huấn luyện</h3><span class="tag tag-neutral">UTF-8 text</span></div>
          <form id="language-train-form" class="stack-form">
            <label class="field"><span>Corpus văn bản tiếng Việt / tiếng Anh</span><textarea id="language-corpus" rows="12" maxlength="1500000" placeholder="Dán nội dung tài liệu ở đây. Ngăn cách các tài liệu bằng một dòng trống. Ví dụ: Hana là hệ thống học máy..." required></textarea><small>Cần ít nhất 2 tài liệu không rỗng. Mỗi đoạn cách nhau bằng một dòng trống; Hana giữ riêng một phần tài liệu để validation.</small></label>
            <label class="field"><span><input name="auto" type="checkbox" checked> Tự động chọn tham số theo phần cứng và corpus</span><small>Bỏ chọn để nhập cấu hình thủ công bên dưới.</small></label>
            <div class="form-grid form-grid-2" data-auto-params>
              <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="500" value="30"></label>
              <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.000001" max="1" step="0.001" value="0.05"></label>
              <label class="field"><span>Embedding size</span><input name="hidden_size" type="number" min="1" max="512" value="32"></label>
              <label class="field"><span>Vocabulary cap</span><input name="max_vocab" type="number" min="8" max="50000" value="4000"></label>
              <label class="field"><span>Seed</span><input name="seed" type="number" value="42"></label>
            </div>
            <button class="btn btn-primary" type="submit"><span>Khởi tạo trọng số và huấn luyện</span></button>
          </form>
        </section>
        <section class="panel"><div class="panel-head"><h3>2. Model checkpoint</h3><span class="tag ${latest && latest.available ? "tag-good" : "tag-warn"}">${latest && latest.available ? "Đã huấn luyện" : "Chưa có model"}</span></div>
          ${latest && latest.available ? `<dl class="def-grid"><div><dt>Model ID</dt><dd>${esc(latest.model_id)}</dd></div><div><dt>Vocabulary (train)</dt><dd>${fmtInt(report && report.vocabulary_size)}</dd></div><div><dt>Hidden size</dt><dd>${fmtInt(report && report.hidden_size)}</dd></div><div><dt>Train pairs</dt><dd>${fmtInt(report && report.training_pairs)}</dd></div><div><dt>Validation documents</dt><dd>${fmtInt(report && report.validation_documents)}</dd></div><div><dt>Validation pairs</dt><dd>${fmtInt(report && report.validation_pairs)}</dd></div><div><dt>Training steps</dt><dd>${fmtInt(report && report.trained_steps)}</dd></div><div><dt>Final train loss</dt><dd>${fmtFloat(history.length ? history[history.length - 1].mean_loss : null, 5)}</dd></div><div><dt>Final validation loss</dt><dd>${fmtFloat(history.length ? history[history.length - 1].validation_loss : null, 5)}</dd></div><div><dt>Final validation perplexity</dt><dd>${fmtFloat(history.length ? history[history.length - 1].validation_perplexity : null, 3)}</dd></div></dl><p class="chat-detail">Checkpoint: <code>${esc(latest.checkpoint)}</code></p>${table([{label:"Epoch"},{label:"Train loss",num:true},{label:"Train ppl",num:true},{label:"Validation loss",num:true},{label:"Validation ppl",num:true}], historyRows)}` : emptyState("Chưa có mô hình ngôn ngữ", "Khi huấn luyện lần đầu, checkpoint sẽ được lưu riêng trong models/language/. Checkpoint phân loại models/checkpoints/best.json không bị thay đổi.")}
        </section>
      </div>
      <section class="panel language-generate"><div class="panel-head"><h3>3. Kiểm tra khả năng sinh token</h3></div>
        <form id="language-generate-form" class="chat-composer"><textarea id="language-prompt" rows="2" maxlength="4000" placeholder="Nhập vài token gợi ý…" required></textarea><button class="btn btn-primary" type="submit" ${latest && latest.available ? "" : "disabled"}>Generate</button></form>
        <pre id="language-generated" class="json-view" hidden></pre>
      </section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>4. Huấn luyện Transformer decoder từ đầu</h3><span class="tag tag-accent">Causal attention · AdamW</span></div>
        <p class="muted">Dùng chính corpus ở mục 1. Tài liệu vẫn được chia train/validation theo seed; chỉ train được dùng để cập nhật trọng số. Bắt đầu bằng cấu hình nhỏ để kiểm thử trên CPU.</p>
        <form id="transformer-train-form" class="stack-form">
          <label class="field"><span><input name="auto" type="checkbox" checked> Auto Tune theo phần cứng và số lượng văn bản</span><small>Bỏ chọn để dùng các tham số thủ công.</small></label>
          <div class="form-grid form-grid-2" data-auto-params>
            <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100" value="10"></label>
            <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.00001" max="0.1" step="0.0001" value="0.001"></label>
            <label class="field"><span>d_model</span><input name="d_model" type="number" min="4" max="128" step="4" value="32"></label>
            <label class="field"><span>Attention heads</span><input name="n_heads" type="number" min="1" max="16" value="4"></label>
            <label class="field"><span>Decoder blocks</span><input name="n_layers" type="number" min="1" max="8" value="2" required><small>Mỗi block có bộ Q/K/V, attention, LayerNorm và FFN riêng.</small></label>
            <label class="field"><span>Context length</span><input name="max_seq_len" type="number" min="2" max="256" value="64"></label>
            <label class="field"><span>FFN hidden size</span><input name="ff_hidden_size" type="number" min="1" max="512" value="128"></label>
            <label class="field"><span>Vocabulary cap (minimum 137)</span><input name="max_vocab" type="number" min="137" max="50000" value="4000"></label>
            <label class="field"><span>Seed</span><input name="seed" type="number" value="42"></label>
          </div>
          <button class="btn btn-primary" type="submit" ${data.transformer_training ? "disabled" : ""}><span>${data.transformer_training ? "Transformer đang huấn luyện…" : "Khởi tạo Transformer và huấn luyện"}</span></button>
        </form>
        ${latestTransformer && latestTransformer.available ? `<div class="section-label" style="margin-top:18px">Transformer checkpoint mới nhất</div><p class="notice ${data.conversation_pipeline?.latest_transformer_eligible_for_sft ? "notice-good" : "notice-warn"}">${data.conversation_pipeline?.latest_transformer_eligible_for_sft ? "Checkpoint provenance verified; eligible for production SFT after export validation." : "Checkpoint file exists, but its old corpus/export provenance is not valid under current review policy. Do not use it for production SFT."}</p><dl class="def-grid"><div><dt>Model ID</dt><dd>${esc(latestTransformer.model_id)}</dd></div><div><dt>Parameters</dt><dd>${fmtInt(transformerReport && transformerReport.parameter_count)}</dd></div><div><dt>d_model / heads / blocks</dt><dd>${esc(transformerReport && transformerReport.d_model)} / ${esc(transformerReport && transformerReport.n_heads)} / ${esc(transformerReport && (transformerReport.n_layers ?? 1))}</dd></div><div><dt>Context length</dt><dd>${fmtInt(transformerReport && transformerReport.max_seq_len)}</dd></div><div><dt>Train examples</dt><dd>${fmtInt(transformerReport && transformerReport.training_examples)}</dd></div><div><dt>Validation examples</dt><dd>${fmtInt(transformerReport && transformerReport.validation_examples)}</dd></div><div><dt>Final train loss</dt><dd>${fmtFloat(transformerHistory.length ? transformerHistory[transformerHistory.length - 1].train_loss : null, 5)}</dd></div><div><dt>Final validation loss</dt><dd>${fmtFloat(transformerHistory.length ? transformerHistory[transformerHistory.length - 1].validation_loss : null, 5)}</dd></div><div><dt>Validation perplexity</dt><dd>${fmtFloat(transformerHistory.length ? transformerHistory[transformerHistory.length - 1].validation_perplexity : null, 3)}</dd></div></dl><p class="chat-detail">Checkpoint: <code>${esc(latestTransformer.checkpoint)}</code></p>${table([{label:"Epoch"},{label:"Train loss",num:true},{label:"Validation loss",num:true},{label:"Validation ppl",num:true}], transformerHistoryRows)}` : emptyState("Chưa có Transformer checkpoint", "Sau khi huấn luyện, model và trạng thái AdamW được lưu tách riêng trong models/language/transformer/.")}
      </section>
      <section class="panel language-generate" style="margin-top:18px"><div class="panel-head"><h3>5. Chat thử với Transformer riêng của Hana</h3><span class="tag ${latestTransformer && latestTransformer.available ? "Checkpoint file exists" : "Transformer not trained"}">${latestTransformer && latestTransformer.available ? "Checkpoint sẵn sàng" : "Chưa train Transformer"}</span></div>
        <p class="notice notice-warn">Checkpoint hi?n t?i thu?c corpus c? v? kh?ng v??t qua ki?m tra provenance. Ch? d?ng ?? ki?m tra sinh token; kh?ng ph?i h?i tho?i, kh?ng ph?i Chat production v? kh?ng ???c d?ng l?m n?n SFT.</p><form id="transformer-generate-form" class="chat-composer"><textarea id="transformer-prompt" rows="2" maxlength="4000" placeholder="Nhập prompt để Transformer tự sinh phần tiếp theo…" required></textarea><button class="btn btn-primary" type="submit" ${latestTransformer && latestTransformer.available ? "" : "disabled"}>Chat với Transformer</button></form>
        <pre id="transformer-generated" class="json-view" hidden></pre>
      </section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>6. Data Input · Kho dữ liệu hội thoại</h3><span class="tag tag-accent">JSONL · versioned</span></div>
        <p class="muted">Tải tệp JSONL UTF-8 theo schema <code>instruction</code>, <code>input</code> tùy chọn, <code>response</code>. Hana kiểm tra từng dòng, loại bản ghi trùng theo nội dung chuẩn hóa, lưu tệp gốc, bản ghi chuẩn hóa và metadata SHA-256. Không tự tạo thêm dữ liệu.</p>
        <form id="instruction-dataset-upload-form" class="input-form"><label class="field field-wide"><span>Chọn tệp dữ liệu hội thoại (.jsonl, tối đa 5 MiB)</span><input id="instruction-dataset-file" type="file" accept=".jsonl,application/jsonl,application/x-ndjson" required></label><div class="form-actions"><button class="btn btn-primary" type="submit">Kiểm tra và nhập dataset</button></div></form>
        <div class="section-label" style="margin-top:18px">Dataset đã nhập · ${instructionDatasets.length} phiên bản</div>
        ${instructionDatasetRows.length ? table([{label:"Dataset"},{label:"Bản ghi hợp lệ",num:true},{label:"Trùng đã bỏ",num:true},{label:"Response ngắn",num:true},{label:"SHA-256"},{label:"Ngày nhập"},{label:"",num:true}], instructionDatasetRows) : emptyState("Chưa có dataset hội thoại", "Tải lên JSONL thật của bạn để bắt đầu xây dựng kho dữ liệu huấn luyện.")}
        ${datasetPreview}
        <p class="panel-note">Kho riêng: <code>data/language/instruction/</code>. Dataset đã nhập không tự động bắt đầu huấn luyện.</p>
      </section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Lịch sử huấn luyện Instruction SFT</h3><span class="meta">${trainingRuns.length} lần chạy</span></div>
        <p class="muted">Mỗi lần chạy lưu model ID, dataset ID, SHA-256 của normalized dataset, cấu hình, báo cáo và checkpoint để truy vết nguồn huấn luyện.</p>
        <p class="muted">SFT từ corpus đã xác minh chỉ tạo candidate. Muốn promote phải xem test loss/perplexity và provenance, chạy benchmark test đủ sáu nhóm, chấm toàn bộ case, rồi nhập benchmark run ID khi duyệt. Test set chỉ chạy một lần thành công.</p>
        ${trainingRunRows.length ? table([{label:"Run / Dataset"},{label:"Trạng thái"},{label:"Train targets",num:true},{label:"Validation targets",num:true},{label:"Test loss",num:true},{label:"Hoàn tất"}], trainingRunRows) : emptyState("Chưa có lịch sử huấn luyện", "Lịch sử sẽ xuất hiện sau lần Instruction SFT đầu tiên.")}
      </section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Training Experiment Manager</h3><span class="tag tag-accent">Compare runs</span></div><p class="muted">Chọn tối đa 10 lần chạy để so sánh loss, dataset hash, cấu hình và checkpoint. Loss chỉ là chỉ số huấn luyện, không thay thế đánh giá chất lượng hội thoại.</p>${experimentRows.length ? table([{label:"Run"},{label:"Dataset"},{label:"Train loss",num:true},{label:"Validation loss",num:true},{label:"Cấu hình"},{label:"Checkpoint SHA-256"},{label:"Hoàn tất"}],experimentRows) : emptyState("Chưa có experiment","Huấn luyện Instruction SFT để tạo experiment đầu tiên.")}<button class="btn btn-primary" type="button" data-action="compare-language-experiments">So sánh các lần chạy đã chọn</button>${state.experimentComparison ? table([{label:"Run"},{label:"Train loss"},{label:"Validation loss"},{label:"Train targets"},{label:"Validation targets"},{label:"Config / checkpoint"}],state.experimentComparison.experiments.map((run)=>({cells:[run.run_id,fmtFloat(run.train_loss,5),fmtFloat(run.validation_loss,5),fmtInt(run.training_examples),fmtInt(run.validation_examples),`${JSON.stringify(run.training_config)} · ${String(run.checkpoint_sha256 || "").slice(0,16)}…`]}))) : ""}</section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Hana Evaluation Center</h3><span class="tag tag-accent">Held-out · grounded review</span></div><p class="muted">Bộ đánh giá được lưu riêng tại <code>data/language/evaluation/</code>, không được dùng trong Instruction SFT. Mỗi case có thể khai báo <code>required_terms</code>, <code>expected_source_urls</code> hoặc <code>expected_citation_ids</code>, <code>require_citation</code> và <code>requires_abstention</code>. Chạy thường để đo phản hồi không RAG; chạy có RAG để đo retrieval hit, citation được dùng và từ chối khi không có nguồn. Các chỉ số grounding này không chứng minh quan hệ entailment; vẫn cần người chấm 1–5 và đọc nội dung.</p><form id="language-evaluation-set-form" class="stack-form"><label class="field"><span>Tên bộ kiểm thử</span><input name="name" required maxlength="100" placeholder="Ví dụ: Hana Vietnamese benchmark v1"></label><label class="field"><span>Phân vùng benchmark</span><select name="partition"><option value="validation" selected>Validation · dùng để phát triển và điều chỉnh</option><option value="test">Test · chỉ đánh giá cuối, không dùng để tinh chỉnh</option></select></label><label class="field"><span>Cases dạng JSON · category, instruction, input, expected_response, source_reference, scoring_rubric</span><textarea name="cases" rows="7" required placeholder='[{"instruction":"Dựa vào tài liệu, hãy giải thích khái niệm X","input":"","expected_response":"Đáp án chuẩn đã được người duyệt.","expected_source_urls":["https://example.org/approved-document"],"required_terms":["khái niệm X"],"require_citation":true},{"instruction":"Thông tin này có trong tài liệu đã duyệt không?","expected_response":"Chưa đủ thông tin trong nguồn đã duyệt.","requires_abstention":true}]'></textarea><small>category nhận một trong sáu giá trị: conversation, general_knowledge, reasoning, coding, rag_citations, multi_turn_memory. Với kiến thức có căn cứ, ghi source_reference và scoring_rubric. Input có thể chứa lịch sử hội thoại cho nhóm multi_turn_memory.</small></label><button class="btn btn-primary" type="submit">Tạo bộ kiểm thử độc lập</button></form>${evaluationSetRows.length ? table([{label:"Bộ kiểm thử"},{label:"Partition"},{label:"Số câu",num:true},{label:"Nhóm"},{label:"Case grounding",num:true},{label:"ID"},{label:"Chạy"}],evaluationSetRows) : emptyState("Chưa có bộ kiểm thử","Tạo test set riêng sau khi đã chuẩn bị câu hỏi, đáp án và nguồn kỳ vọng.")}${evaluationRunRows.length ? `<h4 style="margin-top:16px">Các lần đánh giá gần đây</h4>${table([{label:"Run"},{label:"Model"},{label:"Cases",num:true},{label:"Exact match"},{label:"Grounding pass"},{label:"Đã chấm"},{label:"Ngày chạy"},{label:"Duyệt thủ công"}],evaluationRunRows)}` : ""}</section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>7. Thử nghiệm Instruction SFT (không đưa vào Hana Chat chính)</h3><span class="tag tag-warn">Experimental · isolated</span></div>
        <p class="muted">Mỗi dòng là một JSON object gồm <code>instruction</code>, <code>response</code> và <code>input</code> tùy chọn. Đây là đường thử nghiệm để nghiên cứu loss và cấu hình; checkpoint tạo ra được đánh dấu experimental, không được nạp vào Hana Chat và không thay đổi checkpoint production. Muốn đưa mô hình vào Chat phải dùng corpus export đã duyệt cùng Transformer checkpoint có provenance khớp.</p>
        <form id="instruction-train-form" class="stack-form">
          <label class="field"><span>Dùng dataset đã nhập (ưu tiên) hoặc dán JSONL bên dưới</span><select id="instruction-dataset-select" name="dataset_id"><option value="">-- Chọn dataset đã nhập / dùng JSONL dán --</option>${instructionDatasets.map((dataset) => `<option value="${esc(dataset.dataset_id)}">${esc(dataset.source_filename)} · ${fmtInt(dataset.record_count)} bản ghi · ${esc(dataset.dataset_id)}</option>`).join("")}</select></label>
          <label class="field"><span>Split manifest đã lưu (tùy chọn)</span><select id="instruction-split-select" name="split_id"><option value="">-- Dùng split mặc định của SFT --</option>${availableSplits.map((split)=>`<option value="${esc(split.split_id)}" ${state.instructionSplitManifest && state.instructionSplitManifest.split_id===split.split_id?"selected":""}>${esc(split.source_filename)} · train ${fmtInt(split.train_count)} / val ${fmtInt(split.validation_count)} · seed ${split.seed} · ${esc(split.split_id)}</option>`).join("")}${state.instructionSplitManifest && !availableSplits.some((split)=>split.split_id===state.instructionSplitManifest.split_id)?`<option value="${esc(state.instructionSplitManifest.split_id)}" selected>Vừa tạo · ${esc(state.instructionSplitManifest.split_id)}</option>`:""}</select><small>Chỉ dùng split thuộc đúng dataset đã chọn; API sẽ kiểm tra dataset hash trước khi train.</small></label>
          <label class="field"><span>JSONL thủ công (tùy chọn nếu đã chọn dataset)</span><textarea id="instruction-jsonl" rows="7" maxlength="4500000" placeholder='{"instruction":"Bạn là ai?","response":"Tôi là Hana."}\n{"instruction":"AI là gì?","response":"AI là trí tuệ nhân tạo."}'></textarea><small>Chỉ dữ liệu người dùng cung cấp mới được dùng để huấn luyện; ví dụ chỉ minh họa schema.</small></label>
          <label class="field"><span><input name="auto" type="checkbox" checked> Auto Tune cho SFT thử nghiệm</span><small>Chỉ chọn cấu hình; không thay đổi trạng thái experimental và không cho phép promote.</small></label>
          <div class="form-grid form-grid-2" data-auto-params>
            <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100" value="10"></label>
            <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.00001" max="0.1" step="0.0001" value="0.001"></label>
            <label class="field"><span>d_model</span><input name="d_model" type="number" min="4" max="128" step="4" value="32"></label>
            <label class="field"><span>Attention heads</span><input name="n_heads" type="number" min="1" max="16" value="4"></label>
            <label class="field"><span>Decoder blocks</span><input name="n_layers" type="number" min="1" max="8" value="2"></label>
            <label class="field"><span>Context length</span><input name="max_seq_len" type="number" min="2" max="256" value="128"></label>
            <label class="field"><span>FFN hidden size</span><input name="ff_hidden_size" type="number" min="1" max="512" value="128"></label>
            <label class="field"><span>Vocabulary cap (min 137)</span><input name="max_vocab" type="number" min="137" max="50000" value="4000"></label>
            <label class="field"><span>Seed</span><input name="seed" type="number" value="42"></label>
          </div>
          <button class="btn" type="submit" ${data.instruction_training ? "disabled" : ""}><span>${data.instruction_training ? "Đang chạy SFT thử nghiệm…" : "Chạy SFT thử nghiệm (không promote)"}</span></button>
        </form>
        ${latestInstruction && latestInstruction.available ? `<div class="section-label" style="margin-top:18px">Instruction checkpoint mới nhất</div><dl class="def-grid"><div><dt>Model ID</dt><dd>${esc(latestInstruction.model_id)}</dd></div><div><dt>Task</dt><dd>${esc(instructionReport && instructionReport.task_type)}</dd></div><div><dt>Parameters</dt><dd>${fmtInt(instructionReport && instructionReport.parameter_count)}</dd></div><div><dt>Blocks</dt><dd>${fmtInt(instructionReport && instructionReport.n_layers)}</dd></div><div><dt>Assistant train targets</dt><dd>${fmtInt(instructionReport && instructionReport.training_examples)}</dd></div><div><dt>Assistant validation targets</dt><dd>${fmtInt(instructionReport && instructionReport.validation_examples)}</dd></div><div><dt>Final train loss</dt><dd>${fmtFloat(instructionHistory.length ? instructionHistory[instructionHistory.length - 1].train_loss : null, 5)}</dd></div><div><dt>Final validation loss</dt><dd>${fmtFloat(instructionHistory.length ? instructionHistory[instructionHistory.length - 1].validation_loss : null, 5)}</dd></div></dl><p class="chat-detail">Checkpoint: <code>${esc(latestInstruction.checkpoint)}</code></p>${table([{label:"Epoch"},{label:"Train loss",num:true},{label:"Validation loss",num:true},{label:"Validation ppl",num:true}], instructionHistoryRows)}` : emptyState("Chưa có instruction checkpoint", "Huấn luyện thành công sẽ tạo checkpoint riêng trong models/language/chat/; không ghi đè mô hình phân loại hoặc Transformer text.")}
      </section>
      <section class="panel language-generate" style="margin-top:18px"><div class="panel-head"><h3>8. Hana Chatbox · mô hình đã instruction-tune</h3><span class="tag ${latestInstruction && latestInstruction.available ? "tag-good" : "tag-warn"}">${latestInstruction && latestInstruction.available ? "Có checkpoint hội thoại" : "Cần huấn luyện instruction"}</span></div>
        <p class="muted">Chatbox này gọi trực tiếp checkpoint instruction của Hana. Nếu mô hình còn nhỏ hoặc dữ liệu ít, câu trả lời có thể chưa rõ nghĩa.</p>
        <div class="hana-chat-layout"><aside class="hana-chat-sidebar"><button class="btn btn-primary" id="instruction-chat-new" data-action="new-instruction-conversation" type="button" ${latestInstruction && latestInstruction.available ? "" : "disabled"}>＋ Cuộc trò chuyện mới</button><div id="instruction-chat-conversations"><p class="muted">Đang tải lịch sử…</p></div><details class="hana-memory-box"><summary>Bộ nhớ dài hạn</summary><form id="hana-memory-form"><textarea name="content" rows="3" maxlength="2000" placeholder="Thông tin muốn Hana ghi nhớ…" required></textarea><input name="category" maxlength="40" placeholder="Phân loại (tuỳ chọn)"><button class="btn btn-small" type="submit">Lưu bộ nhớ</button></form><p class="muted">Chỉ lưu thông tin khi bạn chủ động nhập và xác nhận.</p></details></aside><div class="hana-chat-main"><div id="instruction-chat-log" class="chat-feed" aria-live="polite"><div class="chat-empty">${latestInstruction && latestInstruction.available ? "Tạo cuộc trò chuyện mới hoặc chọn một cuộc trò chuyện đã lưu." : "Chưa có checkpoint instruction để trả lời. Hãy huấn luyện ở mục 6 trước."}</div></div>
        <form id="instruction-chat-form" class="chat-composer"><textarea id="instruction-chat-message" rows="2" maxlength="4000" placeholder="Nhắn tin cho Hana…" required></textarea><button class="btn btn-primary" type="submit" ${latestInstruction && latestInstruction.available ? "" : "disabled"}>Gửi</button></form></div></div>
      </section>
    </section>`;
  }

  // ------------------------------------------------------------------
  // Charts (authored SVG, no external libraries)
  // ------------------------------------------------------------------
  function niceScale(min, max, count = 4) {
    if (!isNum(min) || !isNum(max)) return { min: 0, max: 1, ticks: [0, 0.5, 1] };
    if (min === max) {
      const pad = Math.abs(min) * 0.05 || 0.5;
      min -= pad; max += pad;
    }
    const span = max - min;
    const rawStep = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
    const niceMin = Math.floor(min / step) * step;
    const niceMax = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = niceMin; v <= niceMax + step * 0.5; v += step) ticks.push(Number(v.toFixed(10)));
    return { min: niceMin, max: niceMax, ticks };
  }

  function lineChart(seriesList, opts = {}) {
    const series = seriesList.filter((s) => Array.isArray(s.points) && s.points.length);
    if (!series.length) return `<p class="muted">No points to chart yet.</p>`;
    const width = 680;
    const height = opts.height || 230;
    const pad = { l: 52, r: 18, t: 14, b: 30 };
    const all = series.flatMap((s) => s.points);
    const xs = all.map((p) => p[0]);
    const ys = all.map((p) => p[1]);
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const scale = niceScale(Math.min(...ys), Math.max(...ys));
    const plotW = width - pad.l - pad.r;
    const plotH = height - pad.t - pad.b;
    const sx = (x) => xMax === xMin ? pad.l + plotW / 2 : pad.l + ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = (y) => pad.t + (1 - (y - scale.min) / (scale.max - scale.min)) * plotH;

    const uniqueX = [...new Set(xs)].sort((a, b) => a - b);
    let xTicks = uniqueX;
    if (uniqueX.length > 6) {
      xTicks = Array.from({ length: 6 }, (_, i) => uniqueX[Math.round((i * (uniqueX.length - 1)) / 5)]);
    } else if (uniqueX.length === 1 && isNum(opts.xDomainMax)) {
      xTicks = [uniqueX[0], opts.xDomainMax];
    }
    const tickDecimals = xTicks.every((t) => Number.isInteger(t)) ? 0 : 1;

    const gridLines = scale.ticks.map((tick) => {
      const y = sy(tick);
      return `<line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${width - pad.r}" y2="${y.toFixed(1)}"/>` +
        `<text x="${pad.l - 9}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(fmtFloat(tick, 4))}</text>`;
    }).join("");

    const xLabels = xTicks.map((tick) => {
      const x = sx(tick);
      return `<text x="${x.toFixed(1)}" y="${height - 9}" text-anchor="middle">${esc(Number(tick).toFixed(tickDecimals))}</text>`;
    }).join("");

    const lines = series.map((s, index) => {
      const color = s.color || SERIES_COLORS[index % SERIES_COLORS.length];
      const pts = s.points;
      const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)} ${sy(p[1]).toFixed(1)}`).join(" ");
      const line = pts.length > 1
        ? `<path class="chart-line line-${(index % 5) + 1}" d="${path}" stroke="${color}" pathLength="1000" style="animation-delay:${index * 70}ms"/>`
        : "";
      const last = pts[pts.length - 1];
      const dots = pts.length === 1
        ? `<circle class="chart-dot" cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="4" fill="${color}"/>`
        : `<circle class="chart-dot" cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="3.2" fill="${color}"/>`;
      const hits = pts.map((p) =>
        `<circle class="chart-hit" cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="7"><title>${esc(s.name)} · ${esc(opts.xLabel || "x")} ${esc(fmtFloat(p[0], 2))}: ${esc(fmtFloat(p[1], 5))}</title></circle>`
      ).join("");
      return line + dots + hits;
    }).join("");

    const summary = series.map((s) => `${s.name} from ${fmtFloat(s.points[0][1], 4)} to ${fmtFloat(s.points[s.points.length - 1][1], 4)}`).join("; ");
    const legend = `<ul class="legend">${series.map((s, index) =>
      `<li><span class="legend-swatch" style="background:${s.color || SERIES_COLORS[index % SERIES_COLORS.length]}"></span>${esc(s.name)}</li>`
    ).join("")}</ul>`;

    return `<div class="chart-block">
      <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(opts.label || "Line chart")}: ${esc(summary)}">
        <g class="chart-grid">${gridLines}</g>
        <g class="chart-axis">${xLabels}</g>
        ${lines}
      </svg>
      ${legend}
    </div>`;
  }

  function barList(items, opts = {}) {
    if (!items.length) return `<p class="muted">No data.</p>`;
    const max = opts.max ?? (Math.max(...items.map((i) => i.value), 0) || 1);
    return `<ul class="bar-list">${items.map((item, index) => {
      const pct = Math.max(0, Math.min(100, (item.value / max) * 100));
      const color = item.color || opts.color || SERIES_COLORS[index % SERIES_COLORS.length];
      const display = item.display ?? fmtFloat(item.value, 4);
      return `<li class="bar-row">
        <span class="bar-label" title="${esc(item.label)}">${esc(item.label)}</span>
        <div class="bar-track" role="img" aria-label="${esc(item.label)}: ${esc(display)}">
          <div class="bar-fill" style="width:${pct.toFixed(2)}%;background:${color};animation-delay:${index * 35}ms"></div>
        </div>
        <span class="bar-value">${esc(display)}</span>
      </li>`;
    }).join("")}</ul>`;
  }

  // ------------------------------------------------------------------
  // View: Overview
  // ------------------------------------------------------------------
  function renderOverview(data) {
    const o = data.overview || {};
    const train = (data.training && data.training.train) || null;
    const ds = o.dataset || {};
    const current = ds.current || null;
    const quality = ds.quality || null;
    const served = o.served || null;
    const trainingSummary = o.training || null;
    const evaluation = o.evaluation || null;
    const history = train && Array.isArray(train.history) ? train.history : [];

    const parts = [];

    parts.push(ribbon([
      {
        label: "Active dataset",
        value: current ? `<span class="mono">${esc(current.version)}</span>` : "No dataset",
        sub: current ? `${fmtInt(current.train)} / ${fmtInt(current.val)} / ${fmtInt(current.test)} train · val · test` : "Run preprocess to create splits",
      },
      {
        label: "Best validation accuracy",
        value: trainingSummary ? fmtPct(trainingSummary.val_accuracy) : "—",
        sub: trainingSummary ? `val loss ${fmtLoss(trainingSummary.val_loss)} · epoch ${trainingSummary.best_epoch}/${trainingSummary.epochs_run}` : "No training report",
      },
      {
        label: "Held-out test accuracy",
        value: evaluation ? fmtPct(evaluation.accuracy) : "—",
        sub: evaluation ? `${evaluation.n_samples} samples · ROC-AUC ${fmtFloat(evaluation.roc_auc_macro, 4)}` : "Not evaluated yet",
      },
      {
        label: "API requests",
        value: fmtInt(o.metrics && o.metrics.requests_total),
        sub: `${fmtInt(o.metrics && o.metrics.predictions_total)} predictions served`,
      },
    ]));

    const servingPanel = `<section class="panel" aria-labelledby="ov-serving">
      <div class="panel-head"><h2 id="ov-serving">Serving</h2><span class="meta">${o.model_loaded ? "Ready" : "Unloaded"}</span></div>
      ${served ? defGrid([
        ["Model", esc(modelName(served.model_type))],
        ["Source", served.source === "registry"
          ? `<span class="tag tag-accent">${esc(served.model_name)} · v${esc(served.version)}</span>`
          : `<span class="tag">checkpoint file</span>`],
        ["Input shape", `${esc(served.n_features)} features → ${esc(served.n_classes)} classes`],
        ["Checkpoint", wbrPath(served.checkpoint), "mono"],
        ["Loaded", esc(fmtTime(served.loaded_at))],
      ]) : emptyState(
        "No model loaded",
        "The API starts with no model when the checkpoint file is missing. Train or tune a model, then restart the server or register one from the Models view.",
        "cargo run -- train --config configs/train.json"
      )}
      <p class="panel-note">REST: <code>POST /predict</code> for up to 256 rows, <code>POST /predict/batch</code> for up to 4096 rows. All rows are scaled with the checkpoint scaler.</p>
    </section>`;

    const classCounts = quality && quality.class_counts ? Object.entries(quality.class_counts).map(([label, count]) => ({
      label: `Class ${label}`, value: count, display: fmtInt(count),
    })) : [];
    const datasetPanel = `<section class="panel" aria-labelledby="ov-data">
      <div class="panel-head"><h2 id="ov-data">Dataset health</h2><span class="meta">${ds.versions_count ? `${ds.versions_count} version${ds.versions_count === 1 ? "" : "s"}` : "No versions"}</span></div>
      ${current ? defGrid([
        ["Version", `<span class="mono">${esc(current.version)}</span>`, "mono"],
        ["Format", esc(String(current.format || "—").toUpperCase())],
        ["Rows used / raw", `${fmtInt(current.n_rows_used)} / ${fmtInt(current.n_rows_raw)}`],
        ["Shape", `${esc(current.n_features)} features · ${esc(current.n_classes)} classes`],
        ["Seed", esc(current.seed)],
      ]) : emptyState("No processed dataset", "Run preprocess to detect formats, clean rows, split and fit the scaler.", "cargo run -- preprocess --config configs/train.json")}
      ${quality ? `<div class="section-label">Quality signals</div>
        ${defGrid([
          ["Missing cells", fmtInt(quality.missing_total), quality.missing_total > 0 ? "is-warn" : ""],
          ["Duplicate rows", fmtInt(quality.duplicate_rows), quality.duplicate_rows > 0 ? "is-warn" : ""],
          ["Outlier values", fmtInt(quality.outlier_total), quality.outlier_total > 0 ? "is-warn" : ""],
          ["Constant columns", (quality.constant_columns || []).length ? esc((quality.constant_columns || []).join(", ")) : "None"],
        ])}
        ${classCounts.length ? `<div class="section-label">Class counts</div>${barList(classCounts)}` : ""}` : ""}
    </section>`;

    parts.push(`<div class="grid grid-2" style="margin-top:18px">${servingPanel}${datasetPanel}</div>`);

    const lossSeries = history.length ? [
      { name: "train loss", color: SERIES_COLORS[0], points: history.map((h) => [h.epoch, h.train_loss]) },
      { name: "val loss", color: SERIES_COLORS[1], points: history.map((h) => [h.epoch, h.val_loss]) },
    ] : [];
    const trainingPanel = `<section class="panel" aria-labelledby="ov-training">
      <div class="panel-head"><h2 id="ov-training">Training curve</h2><span class="meta">${trainingSummary ? `${esc(modelName(trainingSummary.model_type))} · ${trainingSummary.epochs_run} epoch${trainingSummary.epochs_run === 1 ? "" : "s"}` : ""}</span></div>
      ${train ? lineChart(lossSeries, { label: "Training and validation loss by epoch", xLabel: "epoch" }) : emptyState(
        "No training history yet",
        "Fit a model to see train and validation loss per epoch, with the best validation epoch marked in the report.",
        "cargo run -- train --config configs/train.json"
      )}
      ${train ? `<p class="panel-note">Best epoch <strong>${esc(train.best_epoch)}</strong> of <strong>${esc(train.epochs_run)}</strong>${train.early_stopped ? " · stopped early" : ""} · checkpoint selected by lowest validation loss.</p>` : ""}
    </section>`;

    let evalBody;
    if (evaluation) {
      evalBody = defGrid([
        ["Accuracy", fmtPct(evaluation.accuracy)],
        ["Loss", fmtLoss(evaluation.loss)],
        ["ROC-AUC (macro)", fmtFloat(evaluation.roc_auc_macro, 4)],
        ["PR-AUC (macro)", fmtFloat(evaluation.pr_auc_macro, 4)],
        ["Samples", fmtInt(evaluation.n_samples)],
        ["Split", `<span class="mono">${esc(String(evaluation.split || "").split(/[\\/]/).pop() || "test")}</span>`],
      ]);
    } else {
      evalBody = emptyState(
        "No test evaluation yet",
        "Score the chosen checkpoint on the processed test split. Only run this after the model is frozen.",
        "cargo run -- evaluate --checkpoint models/checkpoints/best.json --split data/processed/test.json --out reports/metrics/test_metrics.json"
      );
    }
    const evaluationPanel = `<section class="panel" aria-labelledby="ov-eval">
      <div class="panel-head"><h2 id="ov-eval">Test evaluation</h2><span class="meta">${evaluation ? esc(modelName(evaluation.model_type)) : ""}</span></div>
      ${evalBody}
    </section>`;

    parts.push(`<div class="grid grid-2" style="margin-top:18px">${trainingPanel}${evaluationPanel}</div>`);

    const reports = data.reports || [];
    const tableRows = reports.slice(0, 6).map((report) => {
      const s = report.summary || {};
      const acc = isNum(s.accuracy) ? fmtPct(s.accuracy) : "—";
      return {
        cells: cells([
          { html: `<span class="mono">${esc(report.name)}</span>` },
          modelName(s.type || "report"),
          { text: acc, num: true },
          { html: `<button class="btn btn-small btn-ghost" type="button" data-action="inspect-experiment" data-name="${esc(report.name)}">Inspect</button>`, num: true },
        ]),
      };
    });
    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ov-reports">
      <div class="panel-head"><h2 id="ov-reports">Recent reports</h2><span class="meta">${reports.length} file${reports.length === 1 ? "" : "s"} in reports/metrics</span></div>
      ${tableRows.length
        ? table([{ label: "Report" }, { label: "Kind" }, { label: "Accuracy", num: true }, { label: "", num: true }], tableRows)
        : emptyState("No reports yet", "Metrics and tuning JSON files land in <code>reports/metrics</code> after you train, evaluate, compare or tune.", "cargo run -- train --config configs/train.json")}
    </section>`);

    return parts.join("");
  }

  // ------------------------------------------------------------------
  // View: Datasets
  // ------------------------------------------------------------------
  function renderInputData(data) {
    return `<section class="smart-input-shell" aria-labelledby="smart-input-title">
      <div class="smart-input-heading"><span class="smart-input-kicker">HANA · SMART DATA INTAKE</span><h2 id="smart-input-title">Chỉ cần đưa dữ liệu vào</h2><p>Hana tự nhận diện định dạng, kiểm tra dữ liệu, chọn luồng xử lý phù hợp và đưa tác vụ vào theo dõi. Bạn không cần tự chọn model hay hyperparameter.</p></div>
      <form id="smart-input-form" class="smart-input-card" autocomplete="off">
        <input id="smart-input-files" name="files" type="file" multiple hidden accept=".csv,.png,.jpg,.jpeg,.webp,.bmp,.gif,.tif,.tiff,.txt,.md,.json,.jsonl,.wav,.mp3,.flac,.ogg,.m4a,.mp4,.mov,.mkv,.webm,.avi">
        <div class="smart-dropzone" id="smart-dropzone" role="button" tabindex="0" aria-label="Chọn hoặc kéo thả dữ liệu vào đây">
          <div class="smart-drop-icon" aria-hidden="true">＋</div><strong>Kéo thả dữ liệu vào đây</strong><span>hoặc <button class="smart-browse" type="button" id="smart-browse">chọn tệp từ thiết bị</button></span>
          <small>CSV · JSON / JSONL · TXT / Markdown · PNG / JPEG / WEBP / BMP · WAV / MP3 / FLAC · MP4 / MOV / MKV · tối đa 100 MiB mỗi tệp</small>
        </div>
        <div class="smart-divider"><span>HOẶC DÁN NỘI DUNG</span></div>
        <label class="smart-paste-label" for="smart-input-text">Dán văn bản hoặc dữ liệu CSV</label>
        <textarea id="smart-input-text" name="content" rows="6" placeholder="Dán nội dung văn bản, JSON hoặc dữ liệu CSV tại đây…"></textarea>
        <div class="smart-input-footer"><div id="smart-detection" class="smart-detection" aria-live="polite">Chưa có dữ liệu · Hana đang chờ đầu vào</div><button class="btn btn-primary smart-submit" type="submit" id="smart-submit" disabled>Phân tích và tiếp nhận dữ liệu <span aria-hidden="true">→</span></button></div>
        <p class="smart-privacy-note">Hana hiện tự chuẩn bị và huấn luyện CSV có cấu trúc f0…fN + target. Văn bản, JSON/JSONL, ảnh, âm thanh và video được nhận diện và lưu an toàn ở trạng thái chờ adapter xử lý chuyên biệt; không tự nhận là đã train khi backend chưa có pipeline tương ứng.</p>
      </form>
      <div id="smart-input-result" class="smart-result" aria-live="polite" hidden></div>
    </section>`;
  }

  function renderBuilder(data) {
    const models = data.models || {};
    const specs = data.specs && data.specs.specs || [];
    const choices = ["softmax_regression","logistic_regression","decision_tree","random_forest","knn","svm","neural_network"];
    return `<section class="panel"><div class="panel-head"><h2>Create a model configuration</h2><span class="tag">Local · no provider API</span></div>
      <p class="muted">Hana already implements these seven model families. Choose an existing architecture first; this form saves configuration only and does not create/train a new architecture.</p>
      ${data.models && data.models.checkpoint ? `<div class="callout"><strong>Existing checkpoint detected</strong><p>${esc(data.models.checkpoint.model_type || "Model")} · ${esc(data.models.checkpoint_path || "")}. Reuse it from Models or Local Inference; no need to recreate it.</p></div>` : ""}
      <form id="model-builder-form" class="input-form">
        <label class="field"><span>Configuration name</span><input name="name" required maxlength="64" pattern="[A-Za-z0-9_-]+" placeholder="hana-classifier"></label>
        <label class="field"><span>Architecture</span><select name="model_kind">${choices.map((kind) => `<option value="${kind}">${kind}</option>`).join("")}</select></label>
        <label class="field"><span>Feature count</span><input name="n_features" type="number" min="1" max="512" required value="4"></label>
        <label class="field"><span>Class count</span><input name="n_classes" type="number" min="2" max="100" required value="2"></label>
        <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100000" value="100" required></label>
        <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.000001" max="10" step="any" value="0.2" required></label>
        <label class="field"><span>Batch size</span><input name="batch_size" type="number" min="1" max="1000000" value="64" required></label>
        <label class="field"><span>Seed</span><input name="seed" type="number" min="0" value="42" required></label>
        <div class="form-actions"><button class="btn btn-primary" type="submit">Save model configuration</button></div>
      </form></section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h2>Saved configurations</h2><span class="meta">${specs.length} configuration(s)</span></div>
        ${specs.length ? table([{label:"Name"},{label:"Architecture"},{label:"Input shape"},{label:"Status"}], specs.map((s) => ({cells:cells([s.name,s.model_kind_id,`${s.n_features} → ${s.n_classes}`,s.status])}))) : emptyState("No saved configurations","Create a configuration above. Existing trained models remain unchanged.")}
      </section>`;
  }

  function renderInference(data) {
    const served = data.models && data.models.served;
    return `<section class="panel"><div class="panel-head"><h2>Local model inference</h2><span class="tag ${served ? "tag-good" : ""}">${served ? "model loaded" : "no model loaded"}</span></div>
      ${served ? `<p class="muted">Active model: <strong>${esc(served.model_type)}</strong> · ${esc(served.n_features)} features · ${esc(served.n_classes)} classes. Input values must be raw, unscaled numeric features; Hana applies the checkpoint scaler.</p>
      <form id="inference-form" class="input-form"><label class="field field-wide"><span>Feature values (comma-separated)</span><input name="features" required placeholder="0.12,1.40,0.35,1.12"></label><div class="form-actions"><button class="btn btn-primary" type="submit">Predict locally</button></div></form><pre id="inference-result" class="code-output" hidden></pre>` : emptyState("No model loaded","Train and register a checkpoint, or set MODEL_PATH to an existing checkpoint when starting Hana.")}
      <p class="panel-note">This calls Hana's own <code>/predict</code> endpoint. No OpenAI, Gemini or other model-provider API key is involved.</p></section>`;
  }

  function renderDatasets(data) {
    const current = data.current || null;
    const quality = data.quality || null;
    const versions = Array.isArray(data.versions) ? data.versions : [];
    const parts = [];
    const assets = data.assets && data.assets.assets || [];
    const uploadedDatasets = Array.isArray(data.uploaded_datasets) ? data.uploaded_datasets : [];
    parts.push(`<section class="panel"><div class="panel-head"><h2>Raw asset inventory</h2><span class="meta">${assets.length} file(s)</span></div>
      <p class="muted">Non-tabular assets are kept separately from processed tabular datasets. Their current status is raw storage, not training-ready.</p>
      ${assets.length ? table([{label:"File"},{label:"Type"},{label:"Bytes",num:true},{label:"Status"}], assets.map((a) => ({cells:cells([a.source_filename,a.modality,fmtInt(a.size_bytes),a.status])}))) : emptyState("No multimodal assets","Upload image/text/audio/video files from Data Input.")}</section>`);

    const uploadedRows = uploadedDatasets.map((dataset) => ({
      cells: cells([
        { html: `<strong>${esc(dataset.source_filename || dataset.dataset_id)}</strong><small class="muted">${esc(dataset.dataset_id)}</small>` },
        { html: `<span class="mono">${esc(dataset.version || "—")}</span>` },
        { text: `${fmtInt(dataset.n_rows_used)} / ${fmtInt(dataset.n_rows_raw)}`, num: true },
        { text: `${fmtInt(dataset.n_features)} · ${fmtInt(dataset.n_classes)}`, num: true },
        { text: `${fmtInt(dataset.train)} / ${fmtInt(dataset.val)} / ${fmtInt(dataset.test)}`, num: true },
        { text: fmtTimeShort(dataset.created_at) },
        { html: `<button class="btn btn-small btn-primary" type="button" data-action="train-dataset" data-dataset-id="${esc(dataset.dataset_id)}">Train</button>`, num: true },
      ]),
    }));
    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ds-uploaded">
      <div class="panel-head"><h2 id="ds-uploaded">Uploaded prepared datasets</h2><span class="meta">${uploadedDatasets.length} dataset(s)</span></div>
      <p class="muted">Các CSV được tải lên từ Data Input được lưu trong workspace riêng. Chọn một dataset để mở Training; checkpoint mặc định không bị ghi đè.</p>
      ${uploadedRows.length ? table([
        {label:"Source file"},{label:"Version"},{label:"Rows used / raw",num:true},{label:"Features · classes",num:true},
        {label:"Train / val / test",num:true},{label:"Created"},{label:"",num:true},
      ], uploadedRows) : emptyState("No uploaded datasets","Đưa một CSV có nhãn vào Data Input để Hana kiểm tra và tạo dataset có thể huấn luyện.")}
    </section>`);

    parts.push(`<div class="ribbon">${ribbon.bind(null)([
      { label: "Current version", value: current ? `<span class="mono">${esc(current.version)}</span>` : "None", sub: current ? fmtTime(current.created_at) : "Run preprocess first" },
      { label: "Rows", value: current ? fmtInt(current.n_rows_used) : "—", sub: current ? `${fmtInt(current.n_rows_raw)} raw rows` : "" },
      { label: "Splits", value: current ? `${fmtInt(current.train)} / ${fmtInt(current.val)} / ${fmtInt(current.test)}` : "—", sub: "train / val / test" },
      { label: "Features · classes", value: current ? `${current.n_features} · ${current.n_classes}` : "—", sub: current ? String(current.format || "").toUpperCase() : "" },
    ])}</div>`);

    const manifestDefs = current ? [
      ["Version", `<span class="mono">${esc(current.version)}</span>`, "mono"],
      ["Created", esc(fmtTime(current.created_at))],
      ["Format", esc(String(current.format || "—").toUpperCase())],
      ["Raw path", wbrPath(current.raw_file), "mono"],
      ["Raw SHA-256", `<span class="mono">${esc(String(current.raw_sha256 || "").slice(0, 20))}…</span>`, "mono"],
      ["Seed", esc(current.seed)],
      ["Val / test size", `${esc(current.val_size)} / ${esc(current.test_size)}`],
      ["Processed dir", wbrPath(data.processed_dir), "mono"],
    ] : null;

    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ds-current">
      <div class="panel-head"><h2 id="ds-current">Current manifest</h2>${current ? `<span class="tag tag-good">content-addressed</span>` : ""}</div>
      ${manifestDefs ? defGrid(manifestDefs) : emptyState("No processed dataset", "Preprocess reads the raw file, records quality signals and writes deterministic train/val/test splits plus a scaler.", "cargo run -- preprocess --config configs/train.json")}
    </section>`);

    let qualityBody;
    if (quality && quality.features) {
      const featureRows = Object.entries(quality.features).map(([name, f]) => ({
        cells: cells([
          { html: `<span class="mono">${esc(name)}</span>` },
          { text: fmtInt(f.count), num: true },
          { text: fmtFloat(f.mean, 3), num: true },
          { text: fmtFloat(f.std, 3), num: true },
          { text: fmtFloat(f.min, 3), num: true },
          { text: fmtFloat(f.q1, 3), num: true },
          { text: fmtFloat(f.median, 3), num: true },
          { text: fmtFloat(f.q3, 3), num: true },
          { text: fmtFloat(f.max, 3), num: true },
          { text: fmtInt(f.outliers), num: true, cls: f.outliers > 0 ? "is-warn" : "" },
        ]),
      }));
      const classItems = Object.entries(quality.class_counts || {}).map(([label, count]) => ({
        label: `Class ${label}`, value: count, display: fmtInt(count),
      }));
      qualityBody = `
        ${defGrid([
          ["Rows", fmtInt(quality.n_rows), quality.n_rows === 0 ? "is-bad" : ""],
          ["Missing cells", fmtInt(quality.missing_total), quality.missing_total > 0 ? "is-warn" : ""],
          ["Duplicate rows", fmtInt(quality.duplicate_rows), quality.duplicate_rows > 0 ? "is-warn" : ""],
          ["Outlier values", fmtInt(quality.outlier_total), quality.outlier_total > 0 ? "is-warn" : ""],
          ["Constant columns", (quality.constant_columns || []).length ? esc(quality.constant_columns.join(", ")) : "None"],
        ])}
        ${classItems.length ? `<div class="section-label">Class distribution</div>${barList(classItems)}` : ""}
        <div class="section-label">Feature statistics</div>
        ${table([
          { label: "Feature" }, { label: "N", num: true }, { label: "Mean", num: true }, { label: "Std", num: true },
          { label: "Min", num: true }, { label: "Q1", num: true }, { label: "Median", num: true }, { label: "Q3", num: true },
          { label: "Max", num: true }, { label: "Outliers", num: true },
        ], featureRows)}`;
    } else {
      qualityBody = emptyState("No quality report", "Preprocess writes <code>quality_report.json</code> with missing, duplicate, outlier and class-balance signals.", "cargo run -- preprocess --config configs/train.json");
    }
    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ds-quality">
      <div class="panel-head"><h2 id="ds-quality">Quality report</h2><span class="meta">missing / duplicates / IQR outliers</span></div>
      ${qualityBody}
    </section>`);

    const versionRows = versions.slice().reverse().map((v) => {
      const isCurrent = current && v.version === current.version;
      return {
        _class: isCurrent ? "is-active-row" : "",
        cells: cells([
          { html: `<span class="mono">${esc(v.version)}</span>` },
          String(v.format || "—").toUpperCase(),
          { text: fmtInt(v.n_rows_raw), num: true },
          { text: fmtInt(v.n_rows_used), num: true },
          { text: `${v.train} / ${v.val} / ${v.test}`, num: true },
          { text: `${v.n_features} · ${v.n_classes}`, num: true },
          { text: v.seed, num: true },
          { text: fmtTimeShort(v.created_at), cls: "nowrap" },
          { html: isCurrent ? `<span class="tag tag-accent">current</span>` : `<span class="tag">archived</span>`, num: true },
        ]),
      };
    });
    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ds-versions">
      <div class="panel-head"><h2 id="ds-versions">Dataset versions</h2><span class="meta">${versions.length} recorded in manifest history</span></div>
      ${versionRows.length
        ? table([{ label: "Version" }, { label: "Format" }, { label: "Rows raw", num: true }, { label: "Rows used", num: true }, { label: "Train / val / test", num: true }, { label: "Feat · cls", num: true }, { label: "Seed", num: true }, { label: "Created" }, { label: "", num: true }], versionRows)
        : emptyState("No dataset versions", "Every preprocess run records a deterministic version id derived from the raw file hash and split settings.")}
    </section>`);

    return parts.join("");
  }

  // ------------------------------------------------------------------
  // View: Models
  // ------------------------------------------------------------------
  function renderModels(data) {
    const served = data.served || null;
    const registry = Array.isArray(data.models) ? data.models : [];
    const checkpoint = data.checkpoint || null;
    const parts = [];

    parts.push(ribbon([
      { label: "Served model", value: served ? esc(modelName(served.model_type)) : "None", sub: served ? (served.source === "registry" ? `${served.model_name} · v${served.version}` : "checkpoint file") : "API returns 503" },
      { label: "Input shape", value: served ? `${served.n_features} → ${served.n_classes}` : "—", sub: "features → classes" },
      { label: "Registered models", value: fmtInt(registry.length), sub: `${registry.reduce((n, m) => n + (m.versions || []).length, 0)} versions total` },
      { label: "Registry directory", value: `<span class="mono" style="font-size:0.82rem">${wbrPath(data.registry_dir)}</span>` },
    ]));

    const servedBody = served
      ? defGrid([
          ["Model type", esc(modelName(served.model_type))],
          ["Source", served.source === "registry" ? `<span class="tag tag-accent">${esc(served.model_name)} v${esc(served.version)}</span>` : `<span class="tag">checkpoint file</span>`],
          ["Loaded at", esc(fmtTime(served.loaded_at))],
          ["Served file", wbrPath(served.checkpoint), "mono"],
        ]) + (checkpoint ? `<div class="section-label">Checkpoint metadata</div>${defGrid([
          ["Model type", esc(modelName(checkpoint.model_type))],
          ["Trained at epoch", `${esc(checkpoint.metadata.best_epoch)} (seed ${esc(checkpoint.metadata.seed)})`],
          ["Val loss", fmtLoss(checkpoint.metadata.val_loss)],
          ["Val accuracy", fmtPct(checkpoint.metadata.val_accuracy)],
          ["L2", esc(checkpoint.metadata.l2)],
          ["Checkpoint path", wbrPath(data.checkpoint_path), "mono"],
        ])}` : "")
      : emptyState("No serving checkpoint", "Register a checkpoint below or restart the API with MODEL_PATH pointing to a trained checkpoint.", "cargo run -- train --config configs/train.json");

    parts.push(`<div class="grid grid-2" style="margin-top:18px">
      <section class="panel" aria-labelledby="md-served">
        <div class="panel-head"><h2 id="md-served">Serving now</h2>${served ? `<span class="tag tag-good">live</span>` : `<span class="tag">unloaded</span>`}</div>
        ${servedBody}
      </section>
      <section class="panel" aria-labelledby="md-register">
        <div class="panel-head"><h2 id="md-register">Register current checkpoint</h2></div>
        <p class="muted" style="margin:0 0 12px">Copies the serving checkpoint file into the registry as a new immutable version and activates it for /predict. Activating a registry version keeps /predict in sync.</p>
        <form id="register-form" class="inline-form" autocomplete="off">
          <label class="field" for="register-name"><span>Model name</span>
            <input id="register-name" name="name" type="text" required maxlength="64" placeholder="e.g. tabular-baseline" spellcheck="false" autocomplete="off">
          </label>
          <label class="field" for="register-dataset"><span>Dataset version (optional)</span>
            <input id="register-dataset" name="dataset_version" type="text" placeholder="e.g. 26bcf03b746c10a0" spellcheck="false">
          </label>
          <button class="btn btn-primary" type="submit" data-action="register">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>
            Register version
          </button>
        </form>
        <p class="form-hint">Names use letters, digits, <code>-</code> and <code>_</code>. Rollback activates the version registered before the current active one.</p>
      </section>
    </div>`);

    const modelBlocks = registry.length ? registry.map((model) => {
      const manifest = model;
      const versions = Array.isArray(manifest.versions) ? manifest.versions : [];
      const oldest = versions.reduce((min, v) => Math.min(min, v.version), Infinity);
      const rows = versions.slice().sort((a, b) => b.version - a.version).map((v) => {
        const isActive = v.version === manifest.active_version;
        return {
          _class: isActive ? "is-active-row" : "",
          cells: cells([
            { html: `<span class="mono">v${esc(v.version)}</span>${isActive ? ` <span class="tag tag-accent">active</span>` : ""}<span class="sub">${esc(fmtTimeShort(v.created_at))}</span>` },
            modelName(v.model_type),
            { text: fmtLoss(v.val_loss), num: true },
            { text: fmtPct(v.val_accuracy), num: true },
            { html: v.dataset_version ? `<span class="mono">${esc(v.dataset_version)}</span>` : "—" },
            {
              html: isActive
                ? `<button class="btn btn-small" type="button" disabled>Serving</button>`
                : `<button class="btn btn-small" type="button" data-action="activate" data-name="${esc(manifest.name)}" data-version="${esc(v.version)}">Activate</button>`,
              num: true,
            },
          ]),
        };
      });
      return `<div class="stack" style="gap:10px;margin-top:18px">
        <div class="panel-head" style="margin-bottom:0;align-items:center">
          <div>
            <h3><span class="mono">${esc(manifest.name)}</span></h3>
            <p>Active version v${esc(manifest.active_version)} · ${versions.length} version${versions.length === 1 ? "" : "s"}</p>
          </div>
          <button class="btn btn-small" type="button" data-action="rollback" data-name="${esc(manifest.name)}" ${manifest.active_version <= oldest ? "disabled" : ""}>
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10a6 6 0 1 0 1.8-4.3"/><path d="M4 3.5v3h3"/></svg>
            Roll back
          </button>
        </div>
        ${table([{ label: "Version" }, { label: "Model" }, { label: "Val loss", num: true }, { label: "Val accuracy", num: true }, { label: "Dataset version" }, { label: "", num: true }], rows)}
      </div>`;
    }).join("") : emptyState(
      "No registered models yet",
      "Train a checkpoint and register it here, or from the CLI. Registered versions stay on disk under <code>models/registry/</code>.",
      "cargo run -- register --checkpoint models/checkpoints/best.json --name tabular-baseline"
    );

    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="md-registry">
      <div class="panel-head"><h2 id="md-registry">Model registry</h2><span class="meta">activate or roll back directly from the table</span></div>
      ${modelBlocks}
    </section>`);

    return parts.join("");
  }

  // ------------------------------------------------------------------
  // View: Training
  // ------------------------------------------------------------------
  function renderTuning(tuning) {
    if (!tuning) return "";
    const trials = Array.isArray(tuning.trials) ? tuning.trials.slice().sort((a, b) => (a.rank || 999) - (b.rank || 999)) : [];
    const rows = trials.slice(0, 15).map((trial) => {
      const params = Object.entries(trial.params || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" · ");
      const ok = !trial.failed;
      return {
        _class: trial.rank === 1 ? "is-active-row" : "",
        cells: cells([
          { text: trial.rank || "—", num: true },
          { html: `<span class="mono" style="font-size:0.78rem">${esc(params)}</span>` },
          modelName(trial.model_type),
          { text: ok ? fmtLoss(trial.val_loss) : "—", num: true },
          { text: ok ? fmtPct(trial.val_accuracy) : "—", num: true },
          {
            html: ok ? `<span class="tag tag-good">ok</span>` : `<span class="tag tag-warn" title="${esc(trial.failed || "")}">failed</span>`,
            num: true,
          },
        ]),
      };
    });
    return `<section class="panel" style="margin-top:18px" aria-labelledby="tr-tuning">
      <div class="panel-head"><h2 id="tr-tuning">Tuning trials</h2><span class="meta">${esc(tuning.n_trials)} trials · ${esc(tuning.n_failed)} failed · ranked by validation loss</span></div>
      ${rows.length
        ? table([{ label: "Rank", num: true }, { label: "Params" }, { label: "Model" }, { label: "Val loss", num: true }, { label: "Val accuracy", num: true }, { label: "Status", num: true }], rows)
        : emptyState("No tuning trials", "Run a grid search on the validation split to rank hyperparameter combinations.", "cargo run -- tune --config configs/train.json --grid configs/tune.json --save-best models/checkpoints/best.json")}
    </section>`;
  }

  function renderTraining(data) {
    const report = (state.trainingResult && state.trainingResult.report) || data.train || null;
    const tuning = data.tuning || null;
    const trainingInput = state.uploadedDataset && state.uploadedDataset.dataset_id ? `<section class="panel" aria-labelledby="training-start-title"><div class="panel-head"><h2 id="training-start-title">Train with the latest prepared dataset</h2><span class="tag tag-good">dataset ready</span></div>
      <p class="muted">Dataset <code>${esc(state.uploadedDataset.version || state.uploadedDataset.dataset_id)}</code> đã được tiếp nhận từ trang Input. Chọn cấu hình huấn luyện tại đây; trang Input chỉ dùng để nhập dữ liệu.</p>
      <form id="dataset-train-form" class="input-form" autocomplete="off">
        <label class="field"><span>Model name (optional)</span><input id="dataset-model-name" name="model_name" maxlength="64" placeholder="hana-classifier"></label>
        <label class="field"><span>Model family</span><select id="dataset-model" name="model_kind">${["softmax_regression","logistic_regression","decision_tree","random_forest","knn","svm","neural_network"].map((kind) => `<option value="${kind}">${kind}</option>`).join("")}</select></label>
        <label class="field"><span><input name="auto" type="checkbox" checked> Hana tự chọn thông số theo phần cứng và dataset</span><small>Mặc định tự động; bỏ chọn chỉ khi muốn tự đặt hyperparameter.</small></label>
        <div class="form-grid" data-auto-params>
        <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100000" value="100"></label>
        <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.000001" max="10" step="any" value="0.2"></label>
        <label class="field"><span>Batch size</span><input name="batch_size" type="number" min="1" max="1000000" value="64"></label>
        <label class="field"><span>Random seed</span><input name="seed" type="number" min="0" value="42"></label>
        </div>
        <p class="form-hint">Current model implementations train locally on CPU. Optimizer/GPU options are not available in the current backend.</p>
        <div class="form-actions"><button class="btn btn-primary" type="submit"><span>Start training</span></button></div>
      </form></section>` : "";
    if (!report) {
      return `${trainingInput}<section class="panel">
        <div class="training-live-status" id="training-live-status" aria-live="polite" hidden></div>
        ${emptyState("No training report yet", "Train a model to record per-epoch loss and accuracy. The checkpoint keeps the model with the lowest validation loss.", "cargo run -- train --config configs/train.json")}
      </section>${renderTuning(tuning)}`;
    }
    const history = Array.isArray(report.history) ? report.history : [];
    const lossSeries = [
      { name: "train loss", color: SERIES_COLORS[0], points: history.map((h) => [h.epoch, h.train_loss]) },
      { name: "val loss", color: SERIES_COLORS[1], points: history.map((h) => [h.epoch, h.val_loss]) },
    ];
    const accSeries = [
      { name: "val accuracy", color: SERIES_COLORS[2], points: history.map((h) => [h.epoch, h.val_accuracy]) },
    ];
    const parts = [trainingInput];
    parts.push(`<section class="panel training-monitor" aria-label="Training monitor"><div class="panel-head"><h2>Training Monitor</h2><span class="tag tag-good">${history.length ? "Run completed" : "No epoch history"}</span></div><div class="training-monitor-meta"><span><strong>${esc(history.length)}</strong> recorded epoch/fit entries</span><span>Best epoch <strong>${esc(report.best_epoch ?? "—")}</strong></span><span>Early stopping <strong>${report.early_stopped ? "Yes" : "No"}</strong></span></div><div class="training-live-status" id="training-live-status" aria-live="polite">Kết quả của lần huấn luyện gần nhất. Biểu đồ dùng dữ liệu history thực tế do backend trả về.</div></section>`);
    parts.push(ribbon([
      { label: "Model", value: esc(modelName(report.model_type)), sub: report.dataset_version ? `dataset ${report.dataset_version}` : "no dataset version linked" },
      { label: "Best epoch", value: `${esc(report.best_epoch)} / ${esc(report.epochs_run)}`, sub: report.early_stopped ? "stopped early" : "full schedule" },
      { label: "Best val loss", value: fmtLoss(report.val_loss), sub: `L2 ${report.l2}` },
      { label: "Best val accuracy", value: fmtPct(report.val_accuracy), sub: `seed ${report.seed}` },
    ]));
    parts.push(`<div class="grid grid-even" style="margin-top:18px">
      <section class="panel" aria-labelledby="tr-loss">
        <div class="panel-head"><h2 id="tr-loss">Loss by epoch</h2><span class="meta">lower is better</span></div>
        ${lineChart(lossSeries, { label: "Train and validation loss by epoch", xLabel: "epoch" })}
        <p class="panel-note">Checkpoint restored from epoch <strong>${esc(report.best_epoch)}</strong>.</p>
      </section>
      <section class="panel" aria-labelledby="tr-acc">
        <div class="panel-head"><h2 id="tr-acc">Validation accuracy</h2><span class="meta">0 to 1</span></div>
        ${lineChart(accSeries, { label: "Validation accuracy by epoch", xLabel: "epoch" })}
        <p class="panel-note">${history.length === 1 ? "One-shot model: trees, forests and KNN fit in a single pass and report one entry." : `${history.length} epochs recorded.`}</p>
      </section>
    </div>`);
    parts.push(renderTuning(tuning));
    return parts.join("");
  }

  function qualityAssessmentSummary(assessment) {
    if (!assessment || typeof assessment !== "object") return "";
    const findings = Array.isArray(assessment.findings) ? assessment.findings : [];
    const repairs = Array.isArray(assessment.automatic_repairs_performed) ? assessment.automatic_repairs_performed : [];
    const statusLabel = assessment.status === "clean" ? "Không phát hiện cảnh báo" : assessment.status === "blocked" ? "Dữ liệu bị chặn" : "Cần xem xét chất lượng";
    const findingHtml = findings.length
      ? `<ul>${findings.map((finding) => `<li><strong>${esc(finding.code || "quality")}</strong> · ${esc(finding.message || "")}<br><span class="muted">Đề xuất: ${esc(finding.recommended_action || "Kiểm tra dữ liệu nguồn.")}</span></li>`).join("")}</ul>`
      : `<p class="muted">Không phát hiện vấn đề chất lượng theo các phép kiểm tra hiện có.</p>`;
    const repairHtml = repairs.length ? `<p><strong>Đã xử lý theo cấu hình:</strong></p><ul>${repairs.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>` : "";
    return `<section class="notice ${findings.length ? "notice-warn" : "notice-info"}" style="margin-top:12px"><strong>${esc(statusLabel)}</strong>${assessment.requires_human_review ? `<p>Hana đề nghị kiểm tra thủ công trước khi sử dụng kết quả cho mục đích quan trọng.</p>` : ""}${findingHtml}${repairHtml}</section>`;
  }

  function dataRepairSummary(report) {
    if (!report || typeof report !== "object") return "";
    const diagnostics = Array.isArray(report.diagnostics_preview) ? report.diagnostics_preview : [];
    const preview = diagnostics.slice(0, 8).map((item) =>
      `<li><strong>Dòng ${fmtInt(item.source_line || item.record_index)}${item.column ? ` · ${esc(item.column)}` : ""}</strong> · ${esc(item.issue_code)} <span class="muted">(${esc(item.repair_status)})</span><br><span class="muted">${esc(item.recommended_action || "")}</span></li>`
    ).join("");
    return `<section class="notice ${report.review_count ? "notice-warn" : "notice-info"}" style="margin-top:12px"><strong>Chẩn đoán và sửa dữ liệu</strong>${defGrid([
      ["Dòng bị ảnh hưởng", fmtInt(report.affected_records)],
      ["Phát hiện", fmtInt(report.findings_count)],
      ["Sửa đã áp dụng", fmtInt(report.applied_count)],
      ["Cần xem xét", fmtInt(report.review_count)],
    ])}<p class="muted">Bản gốc được giữ nguyên. Bản đã chuẩn bị và manifest kiểm toán được lưu riêng trong workspace.</p>${preview ? `<details><summary>Xem nhanh chẩn đoán (${Math.min(diagnostics.length, 8)})</summary><ul>${preview}</ul></details>` : ""}${report.findings_count > diagnostics.length ? `<p class="muted">API chỉ hiển thị ${diagnostics.length} chẩn đoán đầu; toàn bộ báo cáo được lưu riêng.</p>` : ""}${report.report_url ? `<p><a href="${esc(report.report_url)}" target="_blank" rel="noopener">Mở báo cáo chẩn đoán đầy đủ (phân trang API)</a></p>` : ""}</section>`;
  }

  function renderWorkflow(data) {
    const datasets = Array.isArray(data.uploaded_datasets) ? data.uploaded_datasets : [];
    const selectedId = state.uploadedDataset && state.uploadedDataset.dataset_id;
    const selected = datasets.find((item) => item.dataset_id === selectedId) || datasets[0];
    if (!selected) return `<section class="workflow-shell"><div class="workflow-intro"><span class="smart-input-kicker">HANA · AUTOMATION</span><h2>Từ dữ liệu đến mô hình đã đánh giá</h2><p>Chọn dataset đã chuẩn bị. Hana sẽ kiểm tra điều kiện, huấn luyện model, lưu checkpoint riêng và đánh giá trên tập test theo thứ tự.</p></div><section class="panel">${emptyState("Chưa có dataset sẵn sàng", "Đưa CSV có nhãn vào Data Input trước. Các tệp hình ảnh/âm thanh/video hiện chỉ được lưu thô, chưa thể chạy workflow huấn luyện.")}<button class="btn btn-primary" type="button" data-view="input">Đi đến Data Input</button></section></section>`;
    const options = datasets.map((item) => `<option value="${esc(item.dataset_id)}" ${item.dataset_id === selected.dataset_id ? "selected" : ""}>${esc(item.source_filename || item.dataset_id)} · ${fmtInt(item.n_rows_used)} rows · ${esc(item.n_features)} features / ${esc(item.n_classes)} classes</option>`).join("");
    return `<section class="workflow-shell">
      <div class="workflow-intro"><span class="smart-input-kicker">HANA · AUTOMATION</span><h2>Một lần chạy, trọn quy trình ML</h2><p>Chọn dữ liệu và cấu hình một lần. Hana tự chạy huấn luyện, lưu checkpoint thí nghiệm và đánh giá trên tập test. Model đang serving không bị thay thế.</p></div>
      <div class="workflow-steps"><div class="workflow-step"><span>01</span><strong>Dataset check</strong><small>Manifest & splits</small></div><div class="workflow-step"><span>02</span><strong>Train model</strong><small>Local CPU</small></div><div class="workflow-step"><span>03</span><strong>Evaluate</strong><small>Held-out test</small></div><div class="workflow-step"><span>04</span><strong>Report</strong><small>Chat & artifacts</small></div></div>
      <section class="panel workflow-config"><div class="panel-head"><h2>Cấu hình chạy tự động</h2><span class="tag tag-good">${datasets.length} dataset(s) sẵn sàng</span></div>
        <form id="workflow-form" class="input-form" autocomplete="off">
          <label class="field field-wide"><span>Dataset</span><select name="dataset_id">${options}</select></label>
          <label class="field"><span>Model family</span><select name="model_kind">${["random_forest","softmax_regression","neural_network","decision_tree","logistic_regression","svm","knn"].map((kind) => `<option value="${kind}" ${kind === "random_forest" ? "selected" : ""}>${kind}</option>`).join("")}</select></label>
          <label class="field field-wide"><span><input name="auto" type="checkbox" checked> Auto Tune theo RAM, số dòng, số đặc trưng và model family</span><small>Bỏ chọn để dùng các tham số thủ công bên dưới. Model vẫn được lưu thành experiment riêng, không tự chuyển sang serving.</small></label>
          <div class="form-grid" data-auto-params>
          <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100000" value="100" required></label>
          <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.000001" max="10" step="any" value="0.2" required></label>
          <label class="field"><span>Batch size</span><input name="batch_size" type="number" min="1" max="1000000" value="64" required></label>
          <label class="field"><span>Random seed</span><input name="seed" type="number" min="0" value="42" required></label>
          </div>
          <label class="field field-wide"><span>Registry name (optional)</span><input name="model_name" maxlength="64" pattern="[A-Za-z0-9_-]+" placeholder="hana-experiment-01"><small>Nhập tên để tự đăng ký phiên bản sau khi train; không tự kích hoạt serving.</small></label>
          <div class="workflow-actions"><button class="btn btn-primary" type="submit" id="workflow-run-btn">Chạy toàn bộ quy trình <span aria-hidden="true">→</span></button><span class="muted">Tự động chạy train → test → lưu báo cáo. API hiện chưa stream tiến độ từng epoch.</span></div>
        </form>
      </section>
      <section class="panel workflow-progress" id="workflow-live-progress" aria-live="polite" hidden></section>
      <section class="workflow-safety"><strong>Quy tắc an toàn</strong><span>Checkpoint riêng theo dataset</span><span>Không ghi đè <code>models/checkpoints/best.json</code></span><span>Không tự chuyển model sang serving</span></section>
    </section>`;
  }

  // ------------------------------------------------------------------
  // View: Evaluation
  // ------------------------------------------------------------------
  function confusionMatrixHtml(cm, labels) {
    const max = Math.max(1, ...cm.flat());
    const head = `<tr><th scope="col"><span class="muted">actual ↓ / predicted →</span></th>${labels.map((l) => `<th scope="col">Pred ${esc(l)}</th>`).join("")}</tr>`;
    const rows = cm.map((row, i) => `<tr><th scope="row">True ${esc(labels[i])}</th>${row.map((v, j) => {
      const alpha = max > 0 ? v / max : 0;
      const bg = v === 0 ? "#f4f1ea" : `rgba(184, 65, 42, ${(0.12 + alpha * 0.72).toFixed(2)})`;
      const color = alpha > 0.6 ? "#fff" : "var(--ink)";
      return `<td class="${v === 0 ? "zero" : ""}" style="background:${bg};color:${color}" title="True ${esc(labels[i])} → predicted ${esc(labels[j])}: ${esc(v)}">${esc(v)}</td>`;
    }).join("")}</tr>`).join("");
    return `<div style="overflow-x:auto"><table class="matrix" aria-label="Confusion matrix, rows are actual classes and columns are predicted classes"><thead>${head}</thead><tbody>${rows}</tbody></table></div>`;
  }

  function renderEvaluation(data) {
    const test = (state.trainingResult && state.trainingResult.evaluation && state.trainingResult.evaluation.report) || data.test || null;
    const compare = data.compare || null;
    const cv = data.cv || null;
    const parts = [];

    if (!test) {
      parts.push(`<section class="panel">${emptyState(
        "No test evaluation yet",
        "Once a checkpoint is chosen using the validation split, score it on the held-out test split to get accuracy, per-class precision/recall/F1, ROC-AUC, PR-AUC and the confusion matrix.",
        "cargo run -- evaluate --checkpoint models/checkpoints/best.json --split data/processed/test.json --out reports/metrics/test_metrics.json"
      )}</section>`);
    } else {
      parts.push(ribbon([
        { label: "Accuracy", value: fmtPct(test.accuracy), sub: `${test.n_samples} test samples` },
        { label: "Loss", value: fmtLoss(test.loss), sub: modelName(test.model_type) },
        { label: "ROC-AUC (macro)", value: fmtFloat(test.roc_auc_macro, 4), sub: "one-vs-rest" },
        { label: "PR-AUC (macro)", value: fmtFloat(test.pr_auc_macro, 4), sub: "average precision" },
      ]));

      const classes = Object.keys(test.per_class || {}).sort((a, b) => Number(a) - Number(b));
      const classRows = classes.map((cls) => {
        const m = test.per_class[cls] || {};
        const auc = (test.per_class_auc || {})[cls] || {};
        return {
          cells: cells([
            { html: `<span class="mono">class ${esc(cls)}</span>` },
            { text: fmtPct(m.precision), num: true },
            { text: fmtPct(m.recall), num: true },
            { text: fmtPct(m.f1), num: true },
            { text: fmtInt(m.support), num: true },
            { text: fmtFloat(auc.roc_auc, 4), num: true },
            { text: fmtFloat(auc.pr_auc, 4), num: true },
          ]),
        };
      });

      parts.push(`<div class="grid grid-2" style="margin-top:18px">
        <section class="panel" aria-labelledby="ev-matrix">
          <div class="panel-head"><h2 id="ev-matrix">Confusion matrix</h2><span class="meta">rows: actual · columns: predicted</span></div>
          ${Array.isArray(test.confusion_matrix) ? confusionMatrixHtml(test.confusion_matrix, classes.length === test.confusion_matrix.length ? classes.map((c) => `class ${c}`) : test.confusion_matrix.map((_, i) => `class ${i}`)) : `<p class="muted">Not available.</p>`}
        </section>
        <section class="panel" aria-labelledby="ev-classes">
          <div class="panel-head"><h2 id="ev-classes">Per-class metrics</h2><span class="meta">test split</span></div>
          ${classRows.length ? table([
            { label: "Class" }, { label: "Precision", num: true }, { label: "Recall", num: true }, { label: "F1", num: true },
            { label: "Support", num: true }, { label: "ROC-AUC", num: true }, { label: "PR-AUC", num: true },
          ], classRows) : `<p class="muted">No per-class metrics.</p>`}
        </section>
      </div>`);
    }

    const compareRows = compare && Array.isArray(compare.results) ? compare.results.map((row) => ({
      _class: row.rank === 1 ? "is-active-row" : "",
      cells: cells([
        { text: `#${row.rank}`, num: true },
        modelName(row.model_type),
        { text: fmtPct(row.accuracy), num: true },
        { text: fmtFloat(row.loss, 4), num: true },
        { text: fmtPct(row.macro_f1), num: true },
        { text: fmtFloat(row.roc_auc_macro, 4), num: true },
        { text: fmtFloat(row.pr_auc_macro, 4), num: true },
        { html: `<span class="mono" style="font-size:0.78rem" title="${esc(row.checkpoint)}">${esc(String(row.checkpoint || "—").split(/[\\/]/).pop())}</span>` },
      ]),
    })) : [];
    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ev-compare">
      <div class="panel-head"><h2 id="ev-compare">Model comparison</h2><span class="meta">${compare ? `${compare.n_samples} samples · ${esc(String(compare.split || "").split(/[\\/]/).pop())}` : ""}</span></div>
      ${compareRows.length
        ? table([{ label: "Rank", num: true }, { label: "Model" }, { label: "Accuracy", num: true }, { label: "Loss", num: true }, { label: "Macro F1", num: true }, { label: "ROC-AUC", num: true }, { label: "PR-AUC", num: true }, { label: "Checkpoint" }], compareRows)
        : emptyState("No comparison yet", "Evaluate several checkpoints on the same split and rank them by accuracy, then loss.", "cargo run -- compare --checkpoints models/checkpoints/a.json,models/checkpoints/b.json")}
    </section>`);

    const foldRows = cv && Array.isArray(cv.folds) ? cv.folds.map((fold) => ({
      cells: cells([
        { text: `fold ${fold.fold}`, num: true },
        { text: `${fold.n_train} / ${fold.n_val}`, num: true },
        { text: fmtPct(fold.accuracy), num: true },
        { text: fmtFloat(fold.loss, 4), num: true },
        { text: fmtPct(fold.macro_f1), num: true },
        { text: fmtFloat(fold.roc_auc_macro, 4), num: true },
        { text: `${fold.best_epoch} / ${fold.epochs_run}`, num: true },
      ]),
    })) : [];
    parts.push(`<section class="panel" style="margin-top:18px" aria-labelledby="ev-cv">
      <div class="panel-head"><h2 id="ev-cv">Cross-validation</h2><span class="meta">${cv ? `${esc(cv.k)}-fold · ${esc(modelName(cv.model_type))} · accuracy ${fmtPct(cv.accuracy_mean)} ± ${fmtPct(cv.accuracy_std)}` : ""}</span></div>
      ${foldRows.length
        ? table([{ label: "Fold", num: true }, { label: "Train / test", num: true }, { label: "Accuracy", num: true }, { label: "Loss", num: true }, { label: "Macro F1", num: true }, { label: "ROC-AUC", num: true }, { label: "Best / run epoch", num: true }], foldRows)
        : emptyState("No cross-validation report yet", "Run stratified k-fold cross-validation on the raw data; each fold fits its own scaler on the fold training split.", "cargo run -- cv --config configs/train.json --folds 5")}
    </section>`);

    return parts.join("");
  }

  // ------------------------------------------------------------------
  // View: Experiments
  // ------------------------------------------------------------------
  function renderExperiments(data, detail) {
    const source = data || state.lastData || {};
    const reports = Array.isArray(source.reports) ? source.reports : [];
    const rows = reports.map((report) => {
      const s = report.summary || {};
      const isSelected = state.selectedExperiment === report.name;
      const extra = s.accuracy !== null && s.accuracy !== undefined ? fmtPct(s.accuracy)
        : s.n_trials !== null && s.n_trials !== undefined ? `${s.n_trials} trials`
        : s.entries !== null && s.entries !== undefined ? `${s.entries} rows`
        : "—";
      return {
        _class: isSelected ? "is-active-row" : "",
        cells: cells([
          { html: `<label class="experiment-select"><input type="checkbox" data-action="toggle-experiment-compare" data-name="${esc(report.name)}" ${state.selectedExperiments.includes(report.name) ? "checked" : ""} aria-label="Chọn ${esc(report.name)} để so sánh"><span class="mono">${esc(report.name)}</span></label>` },
          modelName(s.type || "report"),
          { text: s.dataset_id || "—" },
          { text: s.status || "report" },
          { text: s.val_accuracy !== undefined && s.val_accuracy !== null ? fmtPct(s.val_accuracy) : extra, num: true },
          { text: s.accuracy !== undefined && s.accuracy !== null ? fmtPct(s.accuracy) : "—", num: true },
          { text: s.macro_f1 !== undefined && s.macro_f1 !== null ? fmtPct(s.macro_f1) : "—", num: true },
          { text: fmtTimeShort(report.modified_at), cls: "nowrap" },
          { html: `<button class="btn btn-small" type="button" data-action="inspect-experiment" data-name="${esc(report.name)}">${isSelected ? "Reload" : "Inspect"}</button>`, num: true },
        ]),
      };
    });

    const listPanel = `<section class="panel" aria-labelledby="ex-list">
      <div class="panel-head"><h2 id="ex-list">Thí nghiệm đã lưu</h2><span class="meta">${reports.length} báo cáo · chọn tối đa 4 để so sánh</span></div>
      <div class="experiment-toolbar"><span class="muted">Đã chọn ${state.selectedExperiments.length}/4</span><button class="btn btn-small" type="button" data-action="compare-experiments" ${state.selectedExperiments.length < 2 ? "disabled" : ""}>So sánh đã chọn</button><span class="meta">${esc(source.dir || "reports/metrics")}</span></div>
      ${rows.length
        ? table([{ label: "Experiment" }, { label: "Model" }, { label: "Dataset" }, { label: "Status" }, { label: "Val acc", num: true }, { label: "Test acc", num: true }, { label: "Macro F1", num: true }, { label: "Modified" }, { label: "", num: true }], rows)
        : emptyState("No experiment reports yet", "Train, evaluate, tune or compare models to produce JSON reports here.")}
    </section>`;

    const selectedRows = reports.filter((report) => state.selectedExperiments.includes(report.name));
    const comparePanel = selectedRows.length >= 2 ? `<section class="panel experiment-compare-panel"><div class="panel-head"><h2>So sánh thí nghiệm</h2><span class="meta">Metric được lấy từ báo cáo từng lần chạy</span></div>${table([{label:"Experiment"},{label:"Model"},{label:"Dataset"},{label:"Validation accuracy",num:true},{label:"Validation loss",num:true},{label:"Test accuracy",num:true},{label:"Macro F1",num:true}], selectedRows.map((item)=>{const s=item.summary||{};return {cells:cells([item.name,s.type,s.dataset_id||"—",{text:fmtPct(s.val_accuracy),num:true},{text:fmtLoss(s.val_loss),num:true},{text:fmtPct(s.accuracy),num:true},{text:s.macro_f1==null?"—":fmtPct(s.macro_f1),num:true}])};}))}</section>` : "";

    let detailPanel;
    if (detail && detail.data) {
      const d = detail.data;
      const defs = [
        ["Name", `<span class="mono">${esc(detail.name)}</span>`, "mono"],
        ["File", wbrPath(detail.file), "mono"],
      ];
      if (isNum(d.accuracy)) defs.push(["Accuracy", fmtPct(d.accuracy)]);
      if (isNum(d.loss)) defs.push(["Loss", fmtLoss(d.loss)]);
      if (d.model_type) defs.push(["Model", esc(modelName(d.model_type))]);
      if (isNum(d.val_accuracy)) defs.push(["Val accuracy", fmtPct(d.val_accuracy)]);
      if (isNum(d.val_loss)) defs.push(["Val loss", fmtLoss(d.val_loss)]);
      detailPanel = `<section class="panel" aria-labelledby="ex-detail">
        <div class="panel-head"><h2 id="ex-detail">Inspector</h2><span class="meta">${esc(detail.name)}.json</span></div>
        ${defGrid(defs)}
        <div class="section-label">Raw report</div>
        <pre class="json-view">${esc(JSON.stringify(d, null, 2))}</pre>
      </section>`;
    } else {
      detailPanel = `<section class="panel" aria-labelledby="ex-detail">
        <div class="panel-head"><h2 id="ex-detail">Inspector</h2></div>
        ${emptyState("Select a report", "Choose a report on the left to read its full JSON, including per-class metrics, tuning trials, CV folds or comparison rows.")}
      </section>`;
    }

    return `${listPanel}${comparePanel}<div class="grid grid-2" style="margin-top:18px">${detailPanel}</div>`;
  }

  // ------------------------------------------------------------------
  // Loading and rendering
  // ------------------------------------------------------------------
  function corpusRecordContent(record) {
    const parts = [];
    for (const key of ["instruction", "input", "response", "text"]) {
      if (typeof record[key] === "string" && record[key].trim()) {
        parts.push(`${key.toUpperCase()}\n${record[key]}`);
      }
    }
    if (Array.isArray(record.messages)) {
      for (const message of record.messages) {
        if (message && typeof message.content === "string") {
          parts.push(`${String(message.role || "message").toUpperCase()}\n${message.content}`);
        }
      }
    }
    return parts.join("\n\n────────────────────────────────────────\n\n") || "Không tìm thấy trường nội dung văn bản trong bản ghi.";
  }

  function renderCorpusReviewForm(record, initialStatus = "approved") {
    if (!record) return "";
    const review = record.review || {};
    const source = record.source || {};
    const evidence = record.evidence || {};
    const evidencePanel = record.instruction
      ? (evidence.quote
        ? `<div class="corpus-review-source"><strong>Bằng chứng nội dung:</strong><blockquote>${esc(evidence.quote)}</blockquote><small>Vị trí ký tự ${fmtInt(evidence.start_char)}–${fmtInt(evidence.end_char)} · SHA-256 nguồn: <code>${esc(evidence.source_text_sha256 || "")}</code></small><small>Người duyệt cần đối chiếu trích đoạn, vị trí và câu trả lời với toàn bộ tài liệu gốc.</small></div>`
        : `<div class="notice notice-warn">Bản ghi SFT chưa có evidence span hợp lệ; không thể duyệt để export.</div>`)
      : "";
    const checked = (value) => value === true ? "checked" : "";
    return `<section class="corpus-review-panel" aria-labelledby="corpus-review-heading">
      <div class="panel-head"><div><h3 id="corpus-review-heading">Kiểm duyệt bản ghi</h3><p class="panel-note">${esc(record.sample_id)} · ${esc(source.title || "Không có tiêu đề")}</p></div><button class="btn btn-ghost btn-small" type="button" data-action="close-corpus-review">Đóng</button></div>
      <div class="corpus-review-source"><div><strong>Nguồn:</strong> ${esc(source.publisher || "Chưa rõ")}</div><div><strong>License khai báo:</strong> ${esc(source.license || "Chưa khai báo")}</div><div><strong>URL tài liệu:</strong> ${/^https?:\/\//i.test(source.url || "") ? `<a href="${esc(source.url)}" target="_blank" rel="noopener noreferrer">Mở tài liệu gốc</a>` : "Không có URL HTTP(S) hợp lệ"}</div><div><strong>URL license khai báo:</strong> ${/^https?:\/\//i.test(source.license_url || "") ? `<a href="${esc(source.license_url)}" target="_blank" rel="noopener noreferrer">Mở điều khoản license</a>` : "Không có URL HTTP(S) hợp lệ"}</div>${source.attribution ? `<div><strong>Ghi công:</strong> ${esc(source.attribution)}</div>` : ""}</div>
      ${evidencePanel}
      <form id="corpus-review-form" class="corpus-review-form" data-sample-id="${esc(record.sample_id)}">
        <label class="field"><span>Kết quả kiểm duyệt</span><select name="status"><option value="needs_revision" selected>Yêu cầu chỉnh sửa / giữ chờ</option><option value="rejected">Từ chối</option><option value="approved">Phê duyệt (chỉ khi token reviewer hợp lệ và đủ toàn bộ điều kiện)</option></select></label>
        <label class="field"><span>Mã định danh reviewer (hiển thị)</span><input name="reviewer" maxlength="160" value="${esc(review.reviewer || "")}" placeholder="Tên hiển thị, không dùng để xác thực"></label>
        <label class="field"><span>Reviewer access token riêng *</span><input name="reviewer_token" type="password" minlength="32" autocomplete="off" placeholder="${state.reviewerToken ? "Đã có token trong phiên; để trống để tiếp tục dùng" : "Token do quản trị viên cấp cho tài khoản của bạn"}"><small>Token chỉ được lưu trong session của trình duyệt. Không dùng API key dashboard làm token reviewer.</small></label>
        <label class="field"><span>Ghi chú / lý do quyết định</span><textarea name="notes" rows="3" maxlength="4000" placeholder="Nêu căn cứ, vấn đề phát hiện hoặc nội dung cần chỉnh sửa…">${esc(review.notes || "")}</textarea></label>
        <div class="corpus-review-checks"><strong>Danh sách xác minh trước khi duyệt</strong>
          <label><input type="checkbox" name="source_license_verified" ${checked(record.source_license_verified)}> Đã mở và xác minh license áp dụng cho chính tài liệu này, gồm quyền tái sử dụng, ghi công và điều kiện chia sẻ.</label>
          <label class="field"><span>URL bằng chứng license theo tài liệu *</span><input name="license_evidence_url" type="url" value="${esc(review.license_evidence_url || "")}" placeholder="https://…"><small>Ưu tiên trang nguồn có thông tin license hoặc xác nhận từ chủ sở hữu quyền; URL license chung không thay thế bằng chứng áp dụng cho tài liệu.</small></label>
          <label><input type="checkbox" name="privacy_checked" ${checked(record.privacy_checked)}> Đã rà soát toàn bộ nội dung về dữ liệu cá nhân và thông tin định danh.</label>
          <label><input type="checkbox" name="factuality_checked" ${checked(review.factuality_checked)}> Đã kiểm tra độ chính xác, tính nhất quán và các thông tin quan trọng.</label>
          <label><input type="checkbox" name="safety_checked" ${checked(review.safety_checked)}> Đã kiểm tra an toàn, nội dung nguy hại và nội dung không phù hợp.</label>
        </div>
        <p class="notice notice-warn">Mỗi reviewer phải dùng token riêng do quản trị viên cấu hình ở máy chủ. Hana ghi nhận ID đã xác thực vào audit log; token không được ghi vào manifest hoặc nhật ký quyết định. Chọn “Phê duyệt” chỉ khi đã kiểm tra thực tế toàn bộ bằng chứng nguồn và điều kiện license.</p>
        <p class="panel-note">Hana vẫn kiểm tra allowlist license và dấu hiệu dữ liệu cá nhân ở phía máy chủ; các checkbox không thay thế đánh giá pháp lý.</p>
        <div class="form-actions"><button class="btn btn-primary" type="submit">Lưu quyết định kiểm duyệt</button><button class="btn btn-ghost" type="button" data-action="close-corpus-review">Hủy</button></div>
      </form>
    </section>`;
  }

  function renderCorpus(data) {
    const corpora = Array.isArray(data.corpora) ? data.corpora : [];
    const sortedCorpora = [...corpora].sort((a, b) => Number(b.created_at || 0) - Number(a.created_at || 0));
    const rows = sortedCorpora.map((item) => ({cells:[
      {html:`<strong>${esc(item.source_filename || item.corpus_id)}</strong><small class="muted">${esc(item.corpus_id)}</small>`},
      {text:fmtInt(item.record_count),num:true},{text:fmtInt(item.approved_count),num:true},
      {text:fmtInt(item.pending_count),num:true},{text:fmtInt(item.privacy_flag_count),num:true},
      {text:fmtInt(item.unverified_license_count),num:true},
      {html:`<span class="status-pill">${esc(item.status)}</span>`},
      {html:`<button class="btn btn-small" type="button" data-action="open-corpus" data-corpus-id="${esc(item.corpus_id)}">Chi tiết</button>`}
    ]}));
    const selected = state.corpusDetail;
    const quality = state.corpusQuality && selected && state.corpusQuality.corpus_id === selected.corpus_id ? state.corpusQuality : null;
    const latestExport = state.corpusExport && selected && state.corpusExport.corpus_id === selected.corpus_id ? state.corpusExport : null;
    const allRecords = selected && Array.isArray(selected.records) ? selected.records : [];
    const smartReview = quality && quality.intelligent_review ? quality.intelligent_review : null;
    const smartReviewById = new Map((smartReview?.priority_queue || []).map((item) => [item.sample_id, item]));
    const filters = state.corpusFilters || { query: "", status: "all", domain: "all" };
    const domains = [...new Set(allRecords.map((record) => record.domain).filter(Boolean))].sort();
    const query = String(filters.query || "").trim().toLocaleLowerCase();
    const records = allRecords.filter((record) => {
      const status = record.review && record.review.status || "pending";
      if (filters.status !== "all" && status !== filters.status) return false;
      if (filters.domain !== "all" && record.domain !== filters.domain) return false;
      if (!query) return true;
      const searchable = [record.sample_id, record.domain, record.task_type, record.source?.title, record.source?.publisher, record.source?.url, corpusRecordContent(record)].join(" ").toLocaleLowerCase();
      return searchable.includes(query);
    });
    const hasApprovedText = allRecords.some((record) => record.review && record.review.status === "approved" && typeof record.text === "string");
    const recordRows = records.map((record) => ({cells:[
      (() => { const triage = smartReviewById.get(record.sample_id); return {html:`<span class="tag ${triage?.risk_level === "critical" ? "tag-warn" : triage?.risk_level === "high" ? "tag-warn" : "tag-accent"}">${esc(triage?.risk_level || "unscored")}</span><small class="muted">Risk ${fmtInt(triage?.risk_score || 0)}/100 · ${fmtInt(triage?.finding_count || 0)} cảnh báo</small>`}; })(),
      {html:`<strong>${esc(record.sample_id)}</strong><details class="corpus-record-preview"><summary>Xem nội dung để kiểm duyệt</summary><div class="corpus-record-preview-meta"><strong>${esc(record.source && record.source.title || "Không có tiêu đề nguồn")}</strong><small>${esc(record.source && record.source.publisher || "Không rõ nhà xuất bản / tác giả")} · ${esc(record.language || "")}</small>${record.source && /^https?:\/\//i.test(record.source.url || "") ? `<a href="${esc(record.source.url)}" target="_blank" rel="noopener noreferrer">Mở trang nguồn</a>` : "<small>URL nguồn không hợp lệ hoặc không có.</small>"}${record.source && record.source.attribution ? `<small>Ghi công: ${esc(record.source.attribution)}</small>` : ""}${record.source && record.source.notes ? `<small>Ghi chú nguồn: ${esc(record.source.notes)}</small>` : ""}</div><pre class="corpus-record-preview-text">${esc(corpusRecordContent(record))}</pre></details>`},
      {text:record.domain},{text:record.task_type},{text:record.review && record.review.status},
      {html:`<span>${esc(record.source && record.source.publisher || "—")}</span><small class="muted">${esc(record.source && record.source.license || "")}</small>`},
      {html:`<span class="mono">${esc(record.source && record.source.url || "—")}</span>`},
      {html:`<small>License: ${record.source_license_verified === true ? "✓" : "—"} · Bằng chứng: ${record.review && record.review.license_evidence_url ? `<a href="${esc(record.review.license_evidence_url)}" target="_blank" rel="noopener noreferrer">đã lưu</a>` : "—"} · Privacy: ${record.privacy_checked === true ? "✓" : "—"} · Fact: ${record.review && record.review.factuality_checked === true ? "✓" : "—"} · Safety: ${record.review && record.review.safety_checked === true ? "✓" : "—"}</small>`},
      {html:`<div class="table-actions"><button class="btn btn-small" data-action="review-corpus-record" data-status="${esc(["needs_revision","rejected"].includes(record.review?.status) ? record.review.status : "needs_revision")}" data-sample-id="${esc(record.sample_id)}">Kiểm duyệt</button></div>`}
    ]}));
    const exportPanel = latestExport ? `<div class="notice notice-info" style="margin-top:14px"><strong>SFT / pretraining export:</strong> <code>${esc(latestExport.export_id)}</code><p class="panel-note">SFT: ${fmtInt(latestExport.total_examples)} · pretraining documents: ${fmtInt(latestExport.pretraining_total_documents)}. Train / validation / test đã được chia theo nhóm nguồn.</p><div class="form-actions">${latestExport.pretraining_total_documents > 0 ? `<button class="btn btn-primary" type="button" data-action="train-pretraining-export">Huấn luyện Transformer từ đầu</button>` : ""}${latestExport.total_examples > 0 ? `<button class="btn btn-primary" type="button" data-action="train-sft-export">Instruction fine-tuning từ checkpoint</button>` : ""}</div></div>` : "";
    const approved = allRecords.filter((record) => record.review?.status === "approved").length;
    const rejected = allRecords.filter((record) => record.review?.status === "rejected").length;
    const needsRevision = allRecords.filter((record) => record.review?.status === "needs_revision").length;
    const pending = allRecords.filter((record) => !record.review?.status || record.review.status === "pending").length;
    const reviewed = approved + rejected + needsRevision;
    const progress = allRecords.length ? Math.round(reviewed / allRecords.length * 100) : 0;
    const events = selected && Array.isArray(selected.review_events) ? [...selected.review_events].reverse() : [];
    const reviewRecord = state.corpusReviewTarget ? allRecords.find((record) => record.sample_id === state.corpusReviewTarget.sampleId) : null;
    const reviewPanel = reviewRecord ? renderCorpusReviewForm(reviewRecord, state.corpusReviewTarget.status) : "";
    const historyRows = events.map((event) => ({cells:[
      {text:event.sample_id},{text:event.status},{text:event.reviewer},{text:fmtTime(event.at)},
      {text:event.notes || "—"},
      {html:`License ${event.source_license_verified === true ? "✓" : "—"} · Privacy ${event.privacy_checked === true ? "✓" : "—"} · Fact ${event.factuality_checked === true ? "✓" : "—"} · Safety ${event.safety_checked === true ? "✓" : "—"}`},
      {html:event.license_evidence_url && /^https?:\/\//i.test(event.license_evidence_url) ? `<a href="${esc(event.license_evidence_url)}" target="_blank" rel="noopener noreferrer">Bằng chứng license</a>` : "—"}
    ]}));
    const qualityPanel = quality ? `<section class="corpus-quality panel"><div class="panel-head"><div><h3>Corpus Quality Center</h3><p class="panel-note">Số liệu từ manifest và nội dung thực tế; không phải chứng nhận pháp lý.</p></div><span class="meta">Seed ${fmtInt(quality.split?.seed ?? 42)}</span></div>
      <div class="corpus-quality-ribbon"><div><small>Tổng mẫu</small><strong>${fmtInt(quality.record_count)}</strong></div><div><small>Gắn nhãn approved</small><strong>${fmtInt(quality.review_status_counts?.approved || 0)}</strong></div><div><small>Pending</small><strong>${fmtInt(quality.review_status_counts?.pending || 0)}</strong></div><div><small>Cần sửa</small><strong>${fmtInt(quality.review_status_counts?.needs_revision || 0)}</strong></div><div><small>Rejected</small><strong>${fmtInt(quality.review_status_counts?.rejected || 0)}</strong></div></div>
      <div class="corpus-quality-grid"><section><h4>License & quyền sử dụng</h4><p>Đã xác minh: <strong>${fmtInt(quality.license_verified_count)}</strong> · Chưa xác minh: <strong>${fmtInt(quality.license_unverified_count)}</strong></p><p>Thiếu bằng chứng theo tài liệu: <strong>${fmtInt(quality.license_evidence_missing_count)}</strong></p>${Object.entries(quality.license_counts || {}).map(([name,count])=>`<p>${esc(name)}: ${fmtInt(count)}</p>`).join("")}</section>
      <section><h4>Chất lượng & trùng lặp</h4><p>Duplicate được ghi nhận: <strong>${fmtInt(quality.duplicate_count)}</strong></p><p class="muted">${esc(quality.duplicate_check_note || "Chưa có mô tả phạm vi kiểm tra duplicate.")}</p><p>PII heuristic flags: <strong>${fmtInt(quality.pii_heuristic_flag_count)}</strong></p><p>NFC warnings: <strong>${fmtInt(quality.nfc_warning_count)}</strong></p><p class="corpus-quality-warning">${esc(quality.pii_heuristic_note || "Regex PII chỉ là heuristic.")} Không thể kết luận dữ liệu không có PII khi số cờ bằng 0.</p></section>
      <section><h4>Domain coverage</h4>${Object.entries(quality.domain_counts || {}).map(([name,count])=>`<p>${esc(name)} <strong>${fmtInt(count)}</strong></p>`).join("") || `<p class="muted">Chưa có dữ liệu.</p>`}</section>
      <section><h4>Source coverage</h4>${Object.entries(quality.source_counts || {}).map(([name,count])=>`<p>${esc(name)} <strong>${fmtInt(count)}</strong></p>`).join("") || `<p class="muted">Chưa có dữ liệu.</p>`}</section></div>
      <div class="corpus-split-report"><h4>Train / validation / test readiness</h4><p>Nhóm split: <strong>${fmtInt(quality.split?.distinct_groups)}</strong> · Mẫu đủ điều kiện: <strong>${fmtInt(quality.split?.approved_exportable_records)}</strong> · Leakage groups: <strong>${fmtInt(quality.split?.leakage_group_count)}</strong></p><div class="corpus-split-counts">${Object.entries(quality.split?.record_counts || {}).map(([name,count])=>`<span>${esc(name)}: <strong>${fmtInt(count)}</strong></span>`).join("") || "Chưa có mẫu đủ điều kiện."}</div><p><span class="tag ${quality.export_readiness?.ready ? "tag-good" : "tag-warn"}">${quality.export_readiness?.ready ? "Đạt kiểm tra readiness sơ bộ" : "Chưa đủ điều kiện export"}</span></p>${(quality.export_readiness?.blocking_reasons || []).length ? `<ul>${quality.export_readiness.blocking_reasons.map(reason=>`<li>${esc(reason)}</li>`).join("")}</ul>` : ""}<p class="panel-note">Chia nhóm deterministic 80/10/10 theo split_group (fallback sample_id), seed 42. Không tự động duyệt hoặc bắt đầu huấn luyện.</p></div></section>` : `<section class="panel corpus-quality"><h3>Corpus Quality Center</h3><p class="muted">Chưa tải báo cáo chất lượng. Mở chi tiết corpus để truy vấn API.</p></section>`;
    const smartReviewPanel = smartReview ? `<section class="panel" style="margin-top:18px"><div class="panel-head"><div><h3>Hana Intelligent Review Engine</h3><p class="panel-note">${esc(smartReview.engine)} · sàng lọc và xếp hàng ưu tiên, không tự phê duyệt.</p></div><span class="tag tag-accent">Human-in-the-loop</span></div><div class="corpus-quality-ribbon"><div><small>Approved chưa xác minh</small><strong>${fmtInt(smartReview.unverified_approval_count || 0)}</strong></div><div><small>Critical risk</small><strong>${fmtInt(smartReview.risk_level_counts?.critical || 0)}</strong></div><div><small>High risk</small><strong>${fmtInt(smartReview.risk_level_counts?.high || 0)}</strong></div><div><small>Medium risk</small><strong>${fmtInt(smartReview.risk_level_counts?.medium || 0)}</strong></div><div><small>Low risk</small><strong>${fmtInt(smartReview.risk_level_counts?.low || 0)}</strong></div></div><p class="notice notice-warn">Risk score là điểm rủi ro heuristic theo quy tắc, không phải xác suất chính xác, kết luận pháp lý hay chứng nhận sự thật. Tất cả đề xuất đều cần người có thẩm quyền kiểm tra.</p><h4>Ứng viên trùng lặp gần</h4><p class="panel-note">${fmtInt(smartReview.near_duplicate_scan?.candidate_pair_count || 0)} cặp · đã quét ${fmtInt(smartReview.near_duplicate_scan?.scanned_records || 0)}/${fmtInt(smartReview.near_duplicate_scan?.total_records || 0)} bản ghi · ngưỡng Jaccard 0.88. Đây là trùng lặp từ vựng, không phải tương đồng ngữ nghĩa.</p>${(smartReview.near_duplicate_scan?.candidate_pairs || []).slice(0,10).map((pair)=>`<p><code>${esc(pair.left_sample_id)}</code> ↔ <code>${esc(pair.right_sample_id)}</code> · ${fmtPct(pair.similarity)}</p>`).join("") || `<p class="muted">Chưa phát hiện cặp vượt ngưỡng trong phạm vi đã quét.</p>`}<h4>Hàng đợi cần xem trước</h4>${(smartReview.priority_queue || []).slice(0,12).map((item,index)=>`<details class="corpus-record-preview"><summary><strong>${index+1}. ${esc(item.sample_id)}</strong> · Risk ${fmtInt(item.risk_score)}/100 · ${esc(item.risk_level)} · ${esc(item.recommendation)} · ${fmtInt(item.finding_count)} vấn đề</summary><ul>${(item.findings || []).map((finding)=>`<li><strong>${esc(finding.code)}</strong> — ${esc(finding.message)}<br><small>${esc(finding.recommended_action)}</small></li>`).join("") || "<li>Không phát hiện cờ theo bộ quy tắc hiện tại; vẫn cần người duyệt.</li>"}</ul><button class="btn btn-small" type="button" data-action="review-corpus-record" data-status="needs_revision" data-sample-id="${esc(item.sample_id)}">Mở hồ sơ để kiểm tra</button></details>`).join("") || `<p class="muted">Không có bản ghi trong hàng đợi.</p>`}<p class="panel-note">${(smartReview.limitations || []).map((item)=>esc(item)).join(" · ")}</p></section>` : "";
    const auditNotice = selected && quality ? `<p class="panel-note">Reviewer audit journal: <strong>${esc(quality.intelligent_review?.review_audit?.status || "unknown")}</strong> · ${fmtInt(quality.intelligent_review?.review_audit?.sequence || 0)} sự kiện · ${Number(quality.intelligent_review?.review_audit?.sequence || 0) === 0 ? "chưa có sự kiện" : quality.intelligent_review?.review_audit?.tamper_evident ? "đã kiểm tra chuỗi hash" : "cần kiểm tra tính toàn vẹn"}.</p>` : "";
    const detail = selected ? `<section class="panel" style="margin-top:18px"><div class="panel-head"><h2>Chi tiết corpus</h2><span class="meta">${esc(selected.corpus_id)}</span></div><p class="muted">SHA-256: <code>${esc(selected.source_sha256)}</code></p><p class="panel-note">Tệp source.jsonl được giữ bất biến; thao tác duyệt chỉ cập nhật manifest kiểm duyệt.</p><div class="corpus-progress"><div class="corpus-progress-head"><strong>Tiến độ kiểm duyệt</strong><span>${progress}% · ${reviewed} đã có quyết định (${approved} duyệt, ${needsRevision} cần sửa, ${rejected} từ chối) · ${pending} chờ xử lý</span></div><div class="corpus-progress-track"><span style="width:${progress}%"></span></div></div><p class="panel-note">Chỉ bản ghi approved, đã kiểm tra nguồn/license và quyền riêng tư mới được export. Văn bản thô đi vào pretraining; instruction/dialogue đi vào SFT. Cả hai giữ provenance và split_group.</p><div class="form-actions">${hasApprovedText ? `<button class="btn" type="button" data-action="derive-sft-candidates">Tạo SFT candidate từ văn bản đã duyệt</button>` : ""}<button class="btn btn-primary" type="button" data-action="export-corpus" ${selected.approved_count > 0 ? "" : "disabled"}>Xuất SFT + pretraining đã duyệt (seed 42)</button></div>${exportPanel}${reviewPanel}<form id="corpus-filter-form" class="corpus-filters"><label class="field"><span>Tìm trong nội dung và nguồn</span><input name="query" type="search" value="${esc(filters.query)}" placeholder="ID, từ khóa, tác giả, URL…"></label><label class="field"><span>Trạng thái</span><select name="status"><option value="all" ${filters.status === "all" ? "selected" : ""}>Tất cả trạng thái</option><option value="pending" ${filters.status === "pending" ? "selected" : ""}>Chờ duyệt</option><option value="approved" ${filters.status === "approved" ? "selected" : ""}>Đã duyệt</option><option value="needs_revision" ${filters.status === "needs_revision" ? "selected" : ""}>Cần sửa</option><option value="rejected" ${filters.status === "rejected" ? "selected" : ""}>Từ chối</option></select></label><label class="field"><span>Lĩnh vực</span><select name="domain"><option value="all">Tất cả lĩnh vực</option>${domains.map((domain) => `<option value="${esc(domain)}" ${filters.domain === domain ? "selected" : ""}>${esc(domain)}</option>`).join("")}</select></label><div class="corpus-filter-actions"><button class="btn btn-primary" type="submit">Lọc bản ghi</button><button class="btn btn-ghost" type="button" data-action="reset-corpus-filters">Đặt lại</button></div></form><p class="panel-note">Đang hiển thị ${fmtInt(records.length)} / ${fmtInt(allRecords.length)} bản ghi. Chỉ lọc giao diện, không sửa dữ liệu nguồn.</p>${recordRows.length ? table([{label:"Risk triage"},{label:"Sample ID / nội dung"},{label:"Lĩnh vực"},{label:"Loại tác vụ"},{label:"Trạng thái"},{label:"Nhà xuất bản / license"},{label:"URL nguồn"},{label:"Kiểm tra"},{label:"Thao tác"}],recordRows) : emptyState("Không có bản ghi phù hợp", "Thử thay đổi từ khóa hoặc bộ lọc trạng thái/lĩnh vực.")}<section class="corpus-history"><div class="panel-head"><h3>Lịch sử kiểm duyệt</h3><span class="meta">${fmtInt(events.length)} sự kiện</span></div>${historyRows.length ? table([{label:"Sample ID"},{label:"Kết quả"},{label:"Người duyệt"},{label:"Thời điểm"},{label:"Ghi chú"},{label:"Checklist"},{label:"Bằng chứng"}],historyRows) : `<p class="muted">Chưa có sự kiện kiểm duyệt nào được ghi nhận.</p>`}</section></section>` : "";
    return `<section class="language-lab"><div class="section-intro"><span class="eyebrow">DATA GOVERNANCE</span><h2>Kho dữ liệu tiếng Việt có truy xuất nguồn</h2><p>Kiểm tra schema, nguồn, giấy phép, riêng tư và trạng thái duyệt trước khi đưa dữ liệu vào huấn luyện.</p></div>
      <div class="notice notice-warn">Tải lên không đồng nghĩa với được phép huấn luyện. Corpus mới luôn ở trạng thái <strong>pending_review</strong>; Hana không tự phê duyệt nguồn hoặc giấy phép.</div>
      <div class="notice notice-warn"><strong>Xác thực reviewer:</strong> quyết định kiểm duyệt cần token riêng do quản trị viên cấu hình ở máy chủ. Tên hiển thị không phải bằng chứng danh tính. Mỗi quyết định được ghi vào audit journal nối chuỗi SHA-256; nếu journal bị sửa hoặc không khớp manifest, thao tác duyệt sẽ bị khóa.</div>
      <section class="panel"><div class="panel-head"><h3>Nhập corpus JSONL</h3><span class="meta">Draft 2020-12 · UTF-8 · tối đa 5 MiB</span></div><form id="corpus-upload-form" class="input-form"><label class="field field-wide"><span>Tệp JSONL theo schema Vietnamese Corpus Record</span><input id="corpus-upload-file" type="file" accept=".jsonl,application/x-ndjson" required></label><p class="panel-note">Hỗ trợ text_document_record cho pretraining và instruction_record / dialogue_record cho SFT. Mỗi mẫu cần nguồn, giấy phép, split_group và trạng thái kiểm duyệt. Tệp gốc không bị ghi đè.</p><button class="btn btn-primary" type="submit">Kiểm tra và nhập corpus</button></form></section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Corpus đã nhập</h3><span class="meta">${fmtInt(corpora.length)} corpus</span></div>${rows.length ? table([{label:"Corpus / tệp"},{label:"Mẫu",num:true},{label:"Đã duyệt",num:true},{label:"Chờ duyệt",num:true},{label:"Cảnh báo riêng tư",num:true},{label:"Chưa xác minh license",num:true},{label:"Trạng thái"},{label:""}],rows) : emptyState("Chưa có corpus", "Tải lên JSONL có nguồn và giấy phép để bắt đầu quản lý dữ liệu tiếng Việt.")}</section>${selected ? smartReviewPanel + qualityPanel : ""}${auditNotice}${detail}</section>`;
  }

  function renderKnowledge(data) {
    const documents = Array.isArray(data.documents) ? data.documents : [];
    const rows = documents.map((doc) => ({cells:[
      {html:`<strong>${esc(doc.title)}</strong><small class="muted">${esc(doc.document_id)}</small>`},
      esc(doc.publisher), esc(doc.license), fmtInt(doc.chunk_count),
      {html:`<span class="status-pill">${esc(doc.status)}</span>`},
      {html:doc.status === "pending_review" ? `<button class="btn btn-small" data-action="review-knowledge" data-document-id="${esc(doc.document_id)}">Duyệt tài liệu</button>` : "—"}
    ]}));
    const results = state.knowledgeResults && Array.isArray(state.knowledgeResults.results) ? state.knowledgeResults.results : [];
    const resultCards = results.length ? results.map((item) => `<article class="knowledge-result"><div class="knowledge-result-head"><strong>[${esc(item.citation_id)}] ${esc(item.title)}</strong><span class="meta">BM25 ${fmtFloat(item.score,4)}</span></div><p>${esc(item.snippet)}</p><small>${esc(item.license)} · SHA-256 ${esc(String(item.source_sha256 || "").slice(0,16))}…</small><a href="${esc(item.source_url)}" target="_blank" rel="noopener noreferrer">Mở nguồn</a></article>`).join("") : `<p class="muted">Chưa có kết quả. Chỉ tài liệu đã duyệt và còn nguyên SHA-256 mới được tìm kiếm.</p>`;
    return `<section class="language-lab"><div class="section-intro"><span class="smart-input-kicker">HANA · LOCAL RETRIEVAL</span><h2>Knowledge Base · RAG</h2><p>Nhập tài liệu văn bản có nguồn và giấy phép, duyệt thủ công rồi tìm kiếm bằng BM25. Không dùng embedding hoặc dịch vụ AI bên ngoài.</p></div>
      <div class="notice notice-warn">Tài liệu mới ở trạng thái pending_review và không xuất hiện trong kết quả tìm kiếm cho đến khi được duyệt. URL/giấy phép do người nhập cung cấp vẫn cần được kiểm tra thực tế.</div>
      <section class="panel"><div class="panel-head"><h3>Nhập tài liệu văn bản</h3><span class="meta">UTF-8 · tối đa 5 MiB · nguồn có giấy phép mở</span></div>
        <form id="knowledge-upload-form" class="stack-form"><label class="field"><span>Tiêu đề tài liệu</span><input name="title" required maxlength="240" placeholder="Tên tài liệu"></label><label class="field"><span>Nhà xuất bản / tác giả</span><input name="publisher" required maxlength="160" placeholder="Đơn vị xuất bản"></label><label class="field"><span>URL nguồn</span><input name="source_url" type="url" required placeholder="https://..."></label><div class="form-grid form-grid-2"><label class="field"><span>License ID</span><select name="license"><option>CC-BY-4.0</option><option>CC-BY-SA-4.0</option><option>CC0-1.0</option><option>MIT</option><option>APACHE-2.0</option><option>PUBLIC-DOMAIN</option></select></label><label class="field"><span>URL giấy phép</span><input name="license_url" type="url" required placeholder="https://..."></label></div><label class="field"><span>Nội dung tài liệu</span><textarea name="content" rows="9" required maxlength="5000000" placeholder="Dán nội dung văn bản có quyền sử dụng…"></textarea></label><button class="btn btn-primary" type="submit">Lưu tài liệu chờ kiểm duyệt</button></form>
      </section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Kho tài liệu</h3><span class="meta">${fmtInt(documents.length)} tài liệu</span></div>${rows.length ? table([{label:"Tài liệu / ID"},{label:"Nhà xuất bản"},{label:"License"},{label:"Chunks",num:true},{label:"Trạng thái"},{label:""}],rows) : emptyState("Chưa có tài liệu","Nhập tài liệu có nguồn và license ở biểu mẫu phía trên.")}</section>
      <section class="panel" style="margin-top:18px"><div class="panel-head"><h3>Tìm kiếm ngữ nghĩa từ khóa · BM25</h3><span class="tag tag-accent">Local lexical search</span></div><form id="knowledge-search-form" class="chat-composer"><input name="query" required maxlength="1000" placeholder="Nhập câu hỏi hoặc từ khóa cần tra cứu…"><button class="btn btn-primary" type="submit">Tìm tài liệu</button></form><p class="panel-note">BM25 xếp hạng các đoạn văn bản theo mức độ khớp từ khóa; đây chưa phải tìm kiếm ngữ nghĩa bằng embedding.</p>${resultCards}</section></section>`;
  }

  // ------------------------------------------------------------------
  // Image Lab: synthetic PNG dataset, MLP classifier and tiny VAE
  // ------------------------------------------------------------------
  function revokeImageBlobUrls() {
    for (const url of state.imageBlobUrls) {
      try { URL.revokeObjectURL(url); } catch (_) { /* ignore */ }
    }
    state.imageBlobUrls = [];
  }

  async function hydrateImagePreviews() {
    const nodes = Array.from(mainEl.querySelectorAll("img[data-image-src]"));
    await Promise.all(nodes.map(async (img) => {
      try {
        const headers = {};
        if (state.apiKey) headers["x-api-key"] = state.apiKey;
        const res = await fetch(img.dataset.imageSrc, { headers, cache: "no-store" });
        if (!res.ok) throw new Error(String(res.status));
        const blob = await res.blob();
        if (!img.isConnected) return;
        const url = URL.createObjectURL(blob);
        state.imageBlobUrls.push(url);
        img.src = url;
        img.classList.add("is-loaded");
      } catch (_) {
        const card = img.closest(".image-card");
        if (card) card.classList.add("is-missing");
      }
    }));
    for (const img of Array.from(mainEl.querySelectorAll("img[data-image-file-preview]"))) {
      if (!state.imageProbeFile) continue;
      try {
        const url = URL.createObjectURL(state.imageProbeFile);
        state.imageBlobUrls.push(url);
        img.src = url;
        img.classList.add("is-loaded");
      } catch (_) {
        const card = img.closest(".image-card");
        if (card) card.classList.add("is-missing");
      }
    }
  }

  function imageMetric(label, value) {
    return `<div><small>${esc(label)}</small><strong>${value}</strong></div>`;
  }

  function renderImagePrediction() {
    const prediction = state.imagePrediction;
    const probe = state.imageProbeFile
      ? `<figure class="image-card image-probe">
          <img data-image-file-preview alt="Ảnh tải lên để dự đoán" width="96" height="96">
          <figcaption><strong>Ảnh tải lên</strong><span>${esc(state.imageProbeFile.name || "image")}</span><span>${fmtInt(state.imageProbeFile.size)} bytes</span></figcaption>
        </figure>`
      : "";
    if (!prediction) {
      return `<div class="image-prediction-shell">${probe}<p class="panel-note">Chưa có dự đoán. Huấn luyện classifier, rồi bấm “Dự đoán” trên một ảnh mẫu hoặc chọn ảnh tải lên ở biểu mẫu phía trên.</p></div>`;
    }
    const rows = (prediction.probabilities || []).map((item) => {
      const pct = Math.max(0, Math.min(100, (Number(item.probability) || 0) * 100));
      return `<div class="image-prob"><span>${esc(item.class)}</span><div class="image-prob-track"><i style="width:${pct.toFixed(2)}%"></i></div><b>${fmtPct(item.probability)}</b></div>`;
    }).join("");
    return `<div class="image-prediction-shell">${probe}<div class="image-prediction">
      <div class="image-prediction-head"><span class="tag tag-accent">${esc(prediction.predicted_class)}</span><strong>${fmtPct(prediction.confidence)} tin cậy</strong><code>${esc(prediction.path || prediction.uploaded_path || "")}</code></div>
      <div class="image-prob-list">${rows}</div>
    </div></div>`;
  }

  function renderImageLab(data) {
    const manifest = data.dataset && data.dataset.manifest;
    const datasetPath = (data.dataset && data.dataset.path) || "data/raw/images/shapes";
    const classifier = data.classifier || {};
    const classifierMeta = classifier.metadata || null;
    const generator = data.vae || {};
    const generatorMeta = generator.metadata || null;
    const generated = data.generated || null;
    const defaults = data.defaults || {};
    const dd = Object.assign({ classes: ["circle", "square", "cross"], per_class: 24, image_size: 32, seed: 42 }, defaults.dataset || {});
    const dc = Object.assign({ epochs: 30, image_size: 16, hidden_size: 32, learning_rate: 0.01, batch_size: 16, seed: 42 }, defaults.classifier || {});
    const dv = Object.assign({ epochs: 25, image_size: 16, hidden_size: 48, latent_dim: 6, learning_rate: 0.01, beta: 0.02, batch_size: 16, seed: 42 }, defaults.vae || {});
    const dg = Object.assign({ samples_per_class: 2, scale: 4, seed: 42 }, defaults.generate || {});
    const classifierAuto = data.auto_previews?.classifier?.selected || dc;
    const vaeAuto = data.auto_previews?.vae?.selected || dv;
    const hardware = data.hardware || {};
    const datasetAuto = data.auto_previews?.dataset?.selected || dd;
    const generateAuto = data.auto_previews?.generate?.selected || dg;
    const clustering = data.clustering || null;
    const clusterGroups = clustering && Array.isArray(clustering.clusters) ? clustering.clusters : [];
    const clusterBlock = clusterGroups.length
      ? `<div class="image-cluster-grid">${clusterGroups.map((group) => `<article class="panel"><strong>Nhóm ${fmtInt(group.cluster_id + 1)}</strong><span class="meta">${fmtInt(group.image_count)} ảnh</span><p class="panel-note">Ảnh đại diện: ${esc((group.representative || "").split(/[\\/]/).pop() || "—")}</p><small>${(group.members || []).slice(0, 5).map((path) => esc(path.split(/[\\/]/).pop())).join(" · ")}${group.image_count > 5 ? " · …" : ""}</small></article>`).join("")}</div><p class="panel-note">${esc(clustering.limitation || "")}</p>`
      : `<p class="panel-note">Chưa có kết quả gom nhóm. Tải ảnh vào kho chưa gán nhãn rồi chọn số nhóm.</p>`;
    const batchPrediction = state.imageBatchPrediction || data.latest_batch_prediction || null;
    const batchReport = batchPrediction?.report;
    const batchItems = batchReport?.items || [];
    const autoLabelCounts = batchItems.reduce((counts, item) => { const key = item.label_status || item.status || "unknown"; counts[key] = (counts[key] || 0) + 1; return counts; }, {});
    const autoLabelRows = batchItems.slice(0, 100).map((item) => `<tr><td>${esc((item.path || "").split(/[\\/]/).pop())}</td><td>${esc(item.prediction?.predicted_class || item.error || "—")}</td><td>${item.prediction ? fmtPct(item.confidence ?? item.prediction.confidence) : "—"}</td><td>${item.top_two_margin == null ? "—" : fmtPct(item.top_two_margin)}</td><td><span class="tag ${item.label_status === "auto_labeled" ? "tag-good" : item.label_status === "duplicate" ? "tag-accent" : "tag-warn"}">${esc(item.label_status || "error")}</span><small>${esc(item.decision_reason || "")}</small></td></tr>`).join("");
    const batchPredictionBlock = batchReport
      ? `<div class="panel-head image-subhead"><h3>Bảng điều khiển tự động phân nhãn</h3><span class="meta">${fmtInt(batchReport.success_count)} dự đoán · ${fmtInt(batchReport.failure_count)} lỗi</span></div>
        <div class="image-metrics"><div><small>Tự gán nhãn</small><strong>${fmtInt(batchReport.auto_labeled_count || 0)}</strong></div><div><small>Cách ly</small><strong>${fmtInt(batchReport.quarantined_count || 0)}</strong></div><div><small>Ảnh trùng</small><strong>${fmtInt(batchReport.duplicate_count || 0)}</strong></div><div><small>Quality gate</small><strong>${batchReport.model_quality_gate?.passed ? "Đạt" : "Không đạt"}</strong></div></div>
        <p class="panel-note">${esc(batchReport.decision_policy?.note || "")} Ngưỡng hiện tại: confidence ≥ ${fmtPct(batchReport.decision_policy?.minimum_softmax_score)} và margin ≥ ${fmtPct(batchReport.decision_policy?.minimum_top_two_margin)}; validation accuracy ≥ ${fmtPct(batchReport.model_quality_gate?.minimum_validation_accuracy)} với ít nhất ${fmtInt(batchReport.model_quality_gate?.minimum_validation_count)} ảnh validation. Ảnh không đạt được giữ trong kho cách ly.</p>
        <div class="table-wrap"><table><thead><tr><th>Tên ảnh</th><th>Nhãn dự đoán</th><th>Confidence</th><th>Margin top-2</th><th>Quyết định tự động / lý do</th></tr></thead><tbody>${autoLabelRows || "<tr><td colspan='5'>Không có kết quả.</td></tr>"}</tbody></table></div>
        ${batchItems.length > 100 ? `<p class="panel-note">Bảng chỉ hiển thị 100/${fmtInt(batchItems.length)} ảnh đầu; toàn bộ kết quả nằm trong báo cáo JSON.</p>` : ""}
        <p class="panel-note">Đã gán: ${fmtInt(autoLabelCounts.auto_labeled || 0)} · Cách ly: ${fmtInt(autoLabelCounts.quarantined || 0)} · Trùng: ${fmtInt(autoLabelCounts.duplicate || 0)} · Báo cáo: <code>${esc(batchPrediction.report_path || "")}</code></p>`
      : `<p class="panel-note">Chưa có báo cáo tự động phân nhãn. Hana sẽ kiểm tra chất lượng checkpoint, độ tin cậy, khoảng cách top-2 và trùng lặp trước khi quyết định thêm ảnh vào dataset.</p>`;
    const comfy = data.comfyui || state.comfyuiStatus || {};
    const comfyOutputs = (state.comfyuiJob?.saved_outputs || []).map((item) => {
      const evaluation = item.evaluation;
      const promptScore = evaluation?.prompt_alignment?.cosine_similarity;
      const criteria = evaluation?.prompt_alignment?.criteria_ranked_lowest_first || [];
      const reference = evaluation?.reference_consistency || {};
      const roleLabels = { subject: "Chủ thể", style: "Phong cách", composition: "Bố cục", color: "Màu sắc", detail: "Chi tiết", general: "Chung" };
      const roleScores = Object.entries(reference.by_role || {}).map(([role, score]) => `${roleLabels[role] || role}: ${Number(score.mean_cosine_similarity).toFixed(3)} (${fmtInt(score.count)} ảnh)`).join(" · ");
      const scoreText = Number.isFinite(promptScore)
        ? `Khớp prompt tổng: ${Number(promptScore).toFixed(3)} · Tham chiếu TB: ${Number.isFinite(reference.mean_cosine_similarity) ? Number(reference.mean_cosine_similarity).toFixed(3) : "chưa có"}`
        : evaluation?.status === "unavailable"
          ? `Đánh giá ngữ nghĩa chưa chạy: ${esc(evaluation.error || "MobileCLIP chưa sẵn sàng")}`
          : evaluation?.status === "skipped" ? "Bỏ qua đánh giá ngữ nghĩa: job không lưu prompt đánh giá" : "Đang chờ đánh giá ngữ nghĩa";
      const criteriaText = criteria.slice(0, 3).map((criterion) => `${esc(criterion.criterion)} (${Number(criterion.cosine_similarity).toFixed(3)})`).join(" · ");
      const referenceCoverage = Number.isFinite(reference.requested_reference_count)
        ? `Tham chiếu: ${fmtInt(reference.valid_reference_count || 0)}/${fmtInt(reference.requested_reference_count)} đã so sánh${reference.omitted_reference_count ? ` · bỏ qua ${fmtInt(reference.omitted_reference_count)} (giới hạn)` : ""}`
        : "";
      return `<figure class="image-card"><img data-image-src="${esc(item.url)}" alt="ComfyUI output" width="160" height="160" loading="lazy"><figcaption><strong>ComfyUI output</strong><span>${esc(item.file)}</span><span>${fmtInt(item.quality?.width)}×${fmtInt(item.quality?.height)} · ${fmtInt(item.quality?.bytes)} bytes</span><span>${esc(item.quality?.visual_information_flag || "quality not assessed")}</span><span>${scoreText}</span>${referenceCoverage ? `<small>${referenceCoverage}</small>` : ""}${roleScores ? `<small>Độ tương đồng theo vai trò: ${esc(roleScores)}</small>` : ""}${criteriaText ? `<small>Tiêu chí prompt yếu hơn: ${criteriaText}</small>` : ""}<small>Điểm cosine tương đối, không phải xác suất hay điểm thẩm mỹ.</small></figcaption></figure>`;
    }).join("");
    const promptComposerBlock = `<section class="panel image-section"><div class="panel-head"><h3>5 · Hana Prompt Studio · hiểu yêu cầu</h3><span class="meta">Rule-based composer</span></div>
      <form id="image-prompt-form" class="stack-form image-form"><label class="field"><span>Mô tả ảnh bằng tiếng Việt</span><textarea name="description" rows="3" maxlength="1800" placeholder="Ví dụ: Một chú mèo cam ngồi bên cửa sổ ngày mưa, phong cách minh họa 3D…" required></textarea></label>
      <div class="form-grid"><label class="field"><span>Phong cách</span><input name="style" placeholder="photorealistic, 3D, anime, watercolor…"></label><label class="field"><span>Bố cục</span><input name="composition" placeholder="close-up, wide shot, centered…"></label><label class="field"><span>Ánh sáng</span><input name="lighting" placeholder="soft natural light, cinematic…"></label><label class="field"><span>Tỷ lệ</span><select name="aspect_ratio"><option value="1:1">1:1 · Vuông</option><option value="16:9">16:9 · Ngang</option><option value="9:16">9:16 · Dọc</option><option value="4:3">4:3</option><option value="3:2">3:2</option></select></label><label class="field"><span>Mức chi tiết</span><input name="detail_level" placeholder="high detail, intricate textures…"></label><label class="field"><span>Negative prompt tùy chọn</span><input name="negative_prompt" placeholder="những điều cần tránh"></label></div>
      <button class="btn btn-primary" type="submit">Phân tích yêu cầu và tạo prompt</button><p class="panel-note" id="image-prompt-preview">Prompt sau khi soạn sẽ được đưa vào ô prompt ComfyUI. Bộ hiện tại là composer theo luật, không giả lập khả năng hiểu sâu của LLM.</p></form></section>`;
    const comfyuiBlock = `<section class="panel image-section"><div class="panel-head"><h3>6 · ComfyUI · sinh ảnh và chỉnh sửa ảnh tham chiếu</h3><span class="tag ${comfy.online ? "tag-good" : "tag-warn"}">${comfy.online ? "Local service online" : "Local service offline"}</span></div>
      <p class="panel-note">${comfy.online ? "ComfyUI đã phản hồi trên máy local. Hana gửi workflow API-format đến hàng đợi local." : `Chưa kết nối được ComfyUI tại ${esc(comfy.base_url || "http://127.0.0.1:8188")}. Cài và chạy ComfyUI local; Hana không tự tải checkpoint hoặc gửi ảnh ra Internet.`} Privacy: local-only.</p>
      <form id="comfyui-generate-form" class="stack-form image-form"><label class="field"><span>ComfyUI API workflow JSON</span><textarea name="workflow" rows="7" placeholder="Dán workflow dạng API export từ ComfyUI (JSON object)" required></textarea></label>
      <div class="form-grid"><label class="field"><span>Prompt để đánh giá ảnh (nhập cả khi workflow đã có prompt)</span><input name="prompt" maxlength="8000" placeholder="Mô tả ảnh cần sinh hoặc chỉnh sửa"></label><label class="field"><span>Prompt node ID</span><input name="prompt_node_id" placeholder="Ví dụ: 6"></label><label class="field"><span>Prompt input key</span><input name="prompt_input" value="text"></label><label class="field"><span>Negative prompt</span><input name="negative_prompt" maxlength="4000" placeholder="blurry, watermark…"></label><label class="field"><span>Negative node ID</span><input name="negative_prompt_node_id" placeholder="Ví dụ: 7"></label><label class="field"><span>Negative input key</span><input name="negative_prompt_input" value="text"></label><label class="field"><span>Seed (tùy chọn)</span><input name="seed" type="number" min="0" step="1" placeholder="Để workflow tự chọn"></label><label class="field"><span>Seed node ID</span><input name="seed_node_id" placeholder="Ví dụ: 3"></label><label class="field"><span>Seed input key</span><input name="seed_input" value="seed"></label><label class="field field-wide"><span>Ảnh tham chiếu thủ công (tùy chọn)</span><input name="reference" type="file" accept=".png,.jpg,.jpeg,.bmp,.gif,.webp,image/png,image/jpeg,image/bmp,image/gif,image/webp"></label><label class="field"><span>LoadImage node ID thủ công</span><input name="image_node_id" placeholder="Ví dụ: 10"></label><label class="field"><span>Image input key</span><input name="image_input" value="image"></label><label class="field field-wide"><span>Chủ đề để MobileCLIP tự tìm ảnh tham chiếu trong bộ nhớ</span><input name="reference_query" maxlength="2000" placeholder="Ví dụ: mèo cam trong phong cách hoạt hình 3D, ánh sáng dịu"></label><label class="field"><span>Số ảnh tham chiếu tự chọn (1–8)</span><input name="reference_limit" type="number" min="1" max="8" value="3"></label><label class="field field-wide"><span>Danh sách LoadImage node ID (theo thứ tự ảnh được chọn)</span><input name="reference_node_ids" placeholder="11,12,13"></label><label class="field field-wide"><span>IP-Adapter node IDs (mỗi ảnh một node, cùng thứ tự)</span><input name="adapter_node_ids" placeholder="20,21,22"></label><label class="field"><span>Sampler node ID (thường KSampler)</span><input name="sampler_node_id" placeholder="3"></label><label class="field"><span>Model input key</span><input name="adapter_model_input" value="model"></label><label class="field"><span>Image input key trên IP-Adapter</span><input name="adapter_image_input" value="image"></label><label class="field"><span>Model output index</span><input name="adapter_model_output" type="number" min="0" max="16" value="0"></label><label class="field field-wide"><span>Vai trò từng ảnh (để trống = Hana tự nhận diện; subject, style, composition, color, detail, general)</span><input name="reference_roles" placeholder="Để Hana tự phân tích hoặc nhập subject,style,composition"></label><label class="field field-wide"><span>Trọng số từng ảnh (tùy chọn; 0–2, ghi đè preset vai trò)</span><input name="adapter_weights" placeholder="1.0,0.7,0.5"></label><label class="field"><span>Weight input key</span><input name="adapter_weight_input" value="weight"></label></div>
      <button class="btn btn-primary" type="submit" ${!comfy.online ? "disabled" : ""}>Gửi workflow đến ComfyUI local</button><p class="panel-note">Để kết hợp nhiều ảnh thực sự: khai báo đủ LoadImage node IDs, IP-Adapter node IDs và KSampler node ID. Hana sẽ nối chuỗi model: model gốc → IP-Adapter 1 → IP-Adapter 2 → … → KSampler; đồng thời nối ảnh tương ứng vào từng IP-Adapter. Các node phải có input model/image và output model tương thích.</p></form>
      ${state.comfyuiJob ? `<div class="panel-head image-subhead"><h4>Job ${esc(state.comfyuiJob.prompt_id || "")}</h4><button class="btn btn-small" type="button" data-action="comfyui-refresh-job" data-prompt-id="${esc(state.comfyuiJob.prompt_id || "")}">Kiểm tra kết quả</button></div><p class="panel-note">${esc(state.comfyuiJob.note || (state.comfyuiJob.queued ? "Đang chờ ComfyUI thực thi." : ""))}</p>${comfyOutputs ? `<div class="image-grid">${comfyOutputs}</div>` : ""}` : ""}</section>`;
    const mobileclip = data.mobileclip || state.mobileclipStatus || {};
    const semanticReport = state.mobileclipReport?.report || mobileclip.latest_report || (data.mobileclip_report && data.mobileclip_report.report ? data.mobileclip_report.report : null);
    const semanticGroups = semanticReport?.clusters || [];
    const mobileclipBlock = `<section class="panel image-section"><div class="panel-head"><h3>7 · MobileCLIP-S0 · phân nhóm theo nội dung</h3><span class="tag ${mobileclip.online ? "tag-good" : "tag-warn"}">${mobileclip.online ? "Model local sẵn sàng" : "Chưa có model runtime"}</span></div>
      <p class="panel-note">${mobileclip.online ? `MobileCLIP-S0 đang chạy trên ${esc(mobileclip.device || "local runtime")}, embedding ${esc(mobileclip.embedding_dim || 512)} chiều.` : `Chưa kết nối MobileCLIP-S0 tại ${esc(mobileclip.base_url || "http://127.0.0.1:8099")}. Cần cài sidecar và tải checkpoint local theo tools/MOBILECLIP_SETUP.md.`} Ảnh chỉ được gửi tới loopback; không dùng cloud API. Semantic embedding giúp nhóm ảnh có nội dung gần nhau, không tự tạo nhãn huấn luyện.</p>
      <form id="mobileclip-cluster-form" class="stack-form image-form"><label class="field"><span>Số nhóm ngữ nghĩa (2–64)</span><input name="clusters" type="number" min="2" max="64" value="4" required></label><button class="btn btn-primary" type="submit" ${!mobileclip.online || data.job?.running ? "disabled" : ""}>Trích xuất embedding và phân nhóm MobileCLIP-S0</button><p class="panel-note">Tối đa 500 ảnh/lượt, tối đa 4 ảnh chạy inference đồng thời. Embedding được chuẩn hóa L2 rồi gom nhóm bằng cosine K-means. Nếu model chưa sẵn sàng, vẫn dùng được phương pháp grayscale K-means ở trên.</p></form>
      ${semanticGroups.length ? `<div class="image-cluster-grid">${semanticGroups.map((group) => `<article class="panel"><strong>Nhóm ngữ nghĩa ${fmtInt(group.cluster_id + 1)}</strong><span class="meta">${fmtInt(group.image_count)} ảnh</span><p class="panel-note">Đại diện: ${esc((group.representative || "").split(/[\\/]/).pop() || "—")}</p><small>${(group.members || []).slice(0, 6).map((path) => esc(path.split(/[\\/]/).pop())).join(" · ")}${group.image_count > 6 ? " · …" : ""}</small></article>`).join("")}</div><p class="panel-note">${esc(semanticReport.algorithm || "")} · ${fmtInt(semanticReport.image_count)} ảnh · ${fmtInt(semanticReport.failed_count || 0)} lỗi · trạng thái nhãn: chưa duyệt. ${esc(semanticReport.limitation || "")}</p>` : `<p class="panel-note">Chưa có báo cáo phân nhóm ngữ nghĩa MobileCLIP-S0.</p>`}
      <form id="image-memory-search-form" class="stack-form image-form"><label class="field"><span>Truy xuất ảnh tương tự (đường dẫn ảnh trong inbox)</span><input name="query_path" placeholder="data/raw/images/uploads/reference.png" required></label><button class="btn btn-secondary" type="submit" ${!mobileclip.online ? "disabled" : ""}>Tìm ảnh tham chiếu tương tự</button><div id="image-memory-results"></div></form>
      <form id="image-text-match-form" class="stack-form image-form"><h4>Hiểu ảnh bằng mô tả văn bản (Image–Text Matching)</h4><label class="field"><span>Đường dẫn ảnh trong inbox</span><input name="query_path" placeholder="data/raw/images/uploads/reference.png" required></label><label class="field"><span>Các mô tả/nhãn ứng viên (mỗi dòng một mô tả, tối đa 64)</span><textarea name="candidates" rows="5" placeholder="một con mèo màu cam\nmột chú chó đang chạy\nmột chiếc xe ô tô màu đỏ" required></textarea></label><button class="btn btn-primary" type="submit" ${!mobileclip.online ? "disabled" : ""}>So sánh ảnh với mô tả bằng MobileCLIP</button><div id="image-text-match-results"></div><p class="panel-note">Điểm là cosine similarity giữa embedding ảnh và văn bản, không phải xác suất. Hana chỉ xếp hạng các mô tả đã nhập, không tự xác minh nhãn.</p></form></section>`;

      const mobileclipBatchBlock = `<section class="panel image-section"><div class="panel-head"><h3>8 · Tự động xếp nhóm ảnh theo mô tả</h3><span class="meta">Tối đa 500 ảnh · 64 nhãn</span></div>
        <form id="mobileclip-batch-form" class="stack-form image-form"><label class="field"><span>Các nhóm/nội dung muốn tìm (mỗi dòng một mô tả)</span><textarea name="candidates" rows="5" maxlength="32000" placeholder="mèo đang nằm\nchó đang chạy\nphong cảnh núi\nxe ô tô màu đỏ" required></textarea></label><button class="btn btn-primary" type="submit" ${!mobileclip.online || data.job?.running ? "disabled" : ""}>Phân loại toàn bộ ảnh trong inbox bằng MobileCLIP</button><p class="panel-note">Hana dùng chung embedding văn bản cho cả lô, xử lý tối đa 500 ảnh và chia kết quả theo mô tả đứng đầu. Điểm similarity chỉ là thứ hạng tương đối, không phải xác suất hay nhãn đã xác minh.</p></form><div id="mobileclip-batch-results"></div></section>`;

      const previewItems = [];
    const seenPerClass = {};
    for (const item of (manifest && manifest.items) || []) {
      seenPerClass[item.class] = (seenPerClass[item.class] || 0) + 1;
      if (seenPerClass[item.class] <= 2 && previewItems.length < 9) previewItems.push(item);
    }
    const datasetCards = previewItems.map((item) => {
      const rootPath = `${datasetPath}/${item.path}`;
      const predictBtn = classifierMeta
        ? `<button class="btn btn-small" type="button" data-action="image-predict" data-image-path="${esc(rootPath)}">Dự đoán</button>`
        : "";
      return `<figure class="image-card">
        <img data-image-src="/api/images/dataset/file?path=${encodeURIComponent(item.path)}" alt="${esc(item.class)} ${esc(item.index)}" width="96" height="96" loading="lazy">
        <figcaption><strong>${esc(item.class)}</strong><span>${esc(item.path)}</span>${predictBtn}</figcaption>
      </figure>`;
    }).join("");

    const datasetBlock = manifest
      ? `<div class="panel-head image-subhead"><h3>Ảnh mẫu trong dataset</h3><span class="meta">${fmtInt(manifest.total_images)} ảnh · nguồn ${manifest.image_size}×${manifest.image_size} px · seed ${manifest.seed}</span></div>
        <div class="image-grid">${datasetCards}</div>
        <p class="panel-note">${esc(manifest.note || "")} · Lưu tại <code>${esc(datasetPath)}</code>.</p>`
      : `<p class="panel-note">Chưa có dataset tổng hợp. Tạo dataset PNG tổng hợp hoặc tải ảnh của bạn lên bên dưới; mỗi class cần ít nhất 2 ảnh để chia train/validation.</p>`;

    const uploads = (data.dataset && data.dataset.uploads) || [];
    const uploadClassOptions = Array.from(new Set([
      ...(dd.classes || []),
      ...((manifest && manifest.classes) || []),
      ...uploads.map((item) => item.class),
    ].filter(Boolean)));
    const uploadCards = uploads.slice(-12).reverse().map((item) => {
      const rootPath = `${datasetPath}/${item.path}`;
      const predictBtn = classifierMeta
        ? `<button class="btn btn-small" type="button" data-action="image-predict" data-image-path="${esc(rootPath)}">Dự đoán</button>`
        : "";
      return `<figure class="image-card">
        <img data-image-src="/api/images/dataset/file?path=${encodeURIComponent(item.path)}" alt="${esc(item.class)} ${esc(item.original_filename || item.file || "")}" width="96" height="96" loading="lazy">
        <figcaption><strong>${esc(item.class)}</strong><span>${esc(item.original_filename || item.file || "")}</span><span>${esc(item.width)}×${esc(item.height)} px · ${fmtInt(item.bytes)} bytes</span>${predictBtn}</figcaption>
      </figure>`;
    }).join("");
    const uploadClass = state.imageUploadClass || (dd.classes && dd.classes[0]) || "circle";
    const uploadsBlock = `<div class="panel-head image-subhead"><h3>Ảnh người dùng tải lên</h3><span class="meta">${fmtInt(uploads.length)} ảnh · PNG / JPEG / BMP · tối đa 16 MiB/ảnh</span></div>
      ${uploads.length
        ? `<div class="image-grid">${uploadCards}</div>${uploads.length > 12 ? `<p class="panel-note">Đang hiển thị 12 ảnh tải lên mới nhất trong ${fmtInt(uploads.length)} ảnh.</p>` : ""}`
        : `<p class="panel-note">Chưa có ảnh tải lên. Chọn một hoặc nhiều ảnh và class nhận ảnh bên dưới; ảnh hợp lệ sẽ được dùng cho lần huấn luyện classifier/VAE tiếp theo.</p>`}
      <form id="image-upload-form" class="stack-form image-form">
        <div class="form-grid">
          <label class="field"><span>Class nhận ảnh</span><input name="class" list="image-class-options" value="${esc(uploadClass)}" pattern="[a-z0-9_\\-]{1,32}" maxlength="32" required></label>
          <label class="field field-wide"><span>Ảnh PNG / JPEG / BMP / GIF / WebP (có thể chọn nhiều ảnh)</span><input name="files" type="file" accept=".png,.jpg,.jpeg,.bmp,.gif,.webp,image/png,image/jpeg,image/bmp,image/gif,image/webp" multiple required></label>
        </div>
        <datalist id="image-class-options">${uploadClassOptions.map((name) => `<option value="${esc(name)}"></option>`).join("")}</datalist>
        <button class="btn btn-primary" type="submit">Thêm ảnh vào dataset</button>
        <p class="panel-note">Ảnh được kiểm tra decode pixel rồi lưu tại <code>${esc(datasetPath)}/&lt;class&gt;/</code> và ghi vào <code>uploads.json</code>. Cần ít nhất 2 ảnh mỗi class để chia train/validation; sau khi thêm, huấn luyện lại classifier/VAE để dùng ảnh mới.</p>
      </form>`;

    const classifierBlock = classifierMeta
      ? `<div class="image-metrics">
          ${imageMetric("Val accuracy", fmtPct(classifierMeta.best_val_accuracy))}
          ${imageMetric("Train accuracy", fmtPct(classifierMeta.train_accuracy))}
          ${imageMetric("Best epoch", `${esc(classifierMeta.best_epoch)} / ${esc(classifierMeta.epochs_run)}`)}
          ${imageMetric("Val loss", fmtFloat(classifierMeta.best_val_loss, 4))}
          ${imageMetric("Classes", esc((classifierMeta.classes || []).join(", ")))}
          ${imageMetric("Train / val", `${esc(classifierMeta.train_count)} / ${esc(classifierMeta.val_count)}`)}
          ${imageMetric("Input", `${esc(classifierMeta.image_size)}×${esc(classifierMeta.image_size)} ${Number(classifierMeta.input_channels || 1) === 3 ? "RGB màu (3 kênh)" : "grayscale (checkpoint cũ)"}`)}
          ${imageMetric("Hidden units", esc(classifierMeta.hidden_size))}
        </div>
        <p class="panel-note">Checkpoint: <code>${esc(classifier.checkpoint_path || "")}</code> · Fingerprint: <code>${esc(String(classifierMeta.feature_fingerprint || "").slice(0, 16))}…</code></p>`
      : `<p class="panel-note">Chưa có classifier checkpoint. Bộ phân loại mới học ảnh màu RGB đủ 3 kênh; ảnh xám cũng được chuyển thành RGB khi nạp. Checkpoint grayscale cũ vẫn được đọc tương thích cho đến khi huấn luyện lại.</p>`;

    const generatorBlock = generatorMeta
      ? `<div class="image-metrics">
          ${imageMetric("Best val loss", fmtFloat(generatorMeta.best_val_loss, 4))}
          ${imageMetric("Val reconstruction MSE", fmtFloat(generatorMeta.final_val_mse, 5))}
          ${imageMetric("Val KL", fmtFloat(generatorMeta.final_val_kl, 5))}
          ${imageMetric("Best epoch", `${esc(generatorMeta.best_epoch)} / ${esc(generatorMeta.epochs_run)}`)}
          ${imageMetric("Latent dim", esc(generatorMeta.latent_dim))}
          ${imageMetric("Hidden units", esc(generatorMeta.hidden_size))}
          ${imageMetric("Classes", esc((generatorMeta.classes || []).join(", ")))}
          ${imageMetric("Train / val", `${esc(generatorMeta.train_count)} / ${esc(generatorMeta.val_count)}`)}
        </div>
        <p class="panel-note">Checkpoint: <code>${esc(generator.checkpoint_path || "")}</code> · Native ${esc(generatorMeta.image_size)}×${esc(generatorMeta.image_size)} px grayscale (mỗi pixel là xác suất Bernoulli được giải mã thành ảnh xám).</p>`
      : `<p class="panel-note">Chưa có VAE checkpoint. Generator là class-conditional VAE nhỏ (encoder/decoder MLP, latent 1 chiều trở lên); không phải diffusion hay text-to-image.</p>`;

    const generatedCards = ((generated && generated.items) || []).map((item) => `<figure class="image-card">
        <img data-image-src="/api/images/generated/${encodeURIComponent(item.file)}" alt="${esc(item.class)} sample ${esc(item.sample_index)}" width="96" height="96" loading="lazy">
        <figcaption><strong>${esc(item.class)}</strong><span>${esc(item.width)}×${esc(item.height)} · mean ${fmtFloat(item.mean_intensity, 3)}</span><span>${esc(item.file)}</span></figcaption>
      </figure>`).join("");
    const generatedBlock = generated && generated.items && generated.items.length
      ? `<div class="panel-head image-subhead"><h3>Ảnh vừa sinh</h3><span class="meta">${fmtInt(generated.items.length)} PNG · ${fmtInt(generated.samples_per_class)} mẫu/class · scale ${esc(generated.scale)} · seed ${esc(generated.seed)}</span></div>
        <div class="image-grid">${generatedCards}</div>
        <p class="panel-note">${esc(generated.note || "")}</p>`
      : `<p class="panel-note">Chưa có ảnh sinh. Huấn luyện VAE rồi bấm “Sinh ảnh PNG” để lấy mẫu từ latent ~ N(0, I) theo từng class.</p>`;

    const limitations = (data.limitations || []).map((item) => `<li>${esc(item)}</li>`).join("");
    return `<div class="image-lab language-lab">
      <div class="section-intro">
        <span class="smart-input-kicker">HANA · IMAGE LAB</span>
        <h2>Train &amp; tạo ảnh từ đầu</h2>
        <p>Huấn luyện classifier MLP trên ảnh màu RGB đủ 3 kênh; VAE hiện vẫn sinh ảnh grayscale. Toàn bộ trọng số MLP được khởi tạo và huấn luyện trong Rust; không gọi API AI bên ngoài.</p>
      </div>
      <section class="panel auto-tune-overview"><div class="panel-head"><h3>Auto Tune đang bật · tự cấu hình theo máy và dataset</h3><span class="tag tag-good">Mặc định tự động</span></div><div class="image-metrics"><div><small>CPU logic</small><strong>${fmtInt(hardware.logical_cores)}</strong></div><div><small>Ngân sách RAM</small><strong>${fmtInt(hardware.memory_budget_mb)} MB</strong></div><div><small>Dataset</small><strong>${fmtInt(data.dataset?.image_count)} ảnh / ${fmtInt(data.dataset?.class_count)} class</strong></div><div><small>Backend</small><strong>${esc(hardware.accelerator || "CPU").toUpperCase()} · ${esc(hardware.training_parallelism || "unknown")}</strong></div></div><p class="panel-note">Hana tự chọn epochs, kích thước ảnh, hidden units, batch size, learning rate và các tham số phù hợp. Chỉ cần nhấn nút huấn luyện. Không cần nhập thông số. Cấu hình được lưu cùng báo cáo để kiểm tra lại.</p></section>
      <div class="notice notice-warn"><strong>Giới hạn đã biết</strong><ul class="image-limits">${limitations}</ul></div>

      <section class="panel">
        <div class="panel-head"><h3>1 · Dataset ảnh (tổng hợp + tải lên)</h3><span class="meta">PNG · JPEG · BMP · circle / square / cross hoặc class tùy chọn</span></div>
        <div class="auto-config-preview"><strong>Thông số dataset do Hana tự tính</strong><span>${datasetAuto.per_class} ảnh/class · ${datasetAuto.image_size}px · seed ${datasetAuto.seed}</span><small>Tự cân đối theo RAM và giới hạn CPU của máy đang chạy Hana.</small></div>
        <form id="image-dataset-form" class="stack-form">
          <label class="field"><span>Classes cần tạo (phân tách bằng dấu phẩy)</span><input name="classes" value="${esc((dd.classes || []).join(","))}" required></label>
          <input type="hidden" name="auto" value="true"><button class="btn btn-primary" type="submit">Tự cấu hình và tạo dataset PNG</button>
        </form>
        ${datasetBlock}
        ${uploadsBlock}
      </section>

      <section class="panel image-section">
        <div class="panel-head"><h3>2 · Image classifier · MLP từ đầu</h3><span class="meta">softmax · mini-batch Adam · validation split</span></div>
        ${classifierBlock}
        <div class="auto-config-preview"><strong>Cấu hình Hana dự kiến</strong><span>${classifierAuto.epochs} epochs · ${classifierAuto.image_size}px · hidden ${classifierAuto.hidden_size} · batch ${classifierAuto.batch_size} · LR ${classifierAuto.learning_rate}</span><small>Tự tính lại ngay khi dataset hoặc phần cứng thay đổi.</small></div>
        <form id="image-classifier-form" class="stack-form image-form">
          <input type="hidden" name="auto" value="true"><button class="btn btn-primary" type="submit" ${data.job?.running ? "disabled" : ""}>Tự động cấu hình và huấn luyện classifier</button>
        </form>
        <form id="image-predict-upload-form" class="stack-form image-form">
          <div class="form-grid">
            <label class="field field-wide"><span>Ảnh cần dự đoán (PNG / JPEG / BMP / GIF / WebP, tối đa 16 MiB)</span><input name="file" type="file" accept=".png,.jpg,.jpeg,.bmp,.gif,.webp,image/png,image/jpeg,image/bmp,image/gif,image/webp" required></label>
          </div>
          <button class="btn btn-primary" type="submit">Dự đoán ảnh tải lên</button>
          <p class="panel-note">Ảnh được gửi tới checkpoint classifier hiện tại và lưu tại <code>data/raw/images/uploads/</code>; ảnh dự đoán không được thêm vào dataset huấn luyện.</p>
        </form>
        <div class="panel-head image-subhead"><h3>Dự đoán ảnh</h3><span class="meta">MLP forward pass · xác suất softmax</span></div>
        ${renderImagePrediction()}
      </section>

      <section class="panel image-section">
        <div class="panel-head"><h3>3 · Smart Auto Labeler · tự động phân nhãn</h3><span class="meta">Batch · confidence gate · margin gate · SHA-256</span></div>
        <form id="image-inbox-form" class="stack-form image-form">
          <label class="field"><span>Chọn nhiều ảnh PNG / JPEG / BMP / GIF / WebP (mỗi ảnh tối đa 16 MiB)</span><input name="files" type="file" accept=".png,.jpg,.jpeg,.bmp,.gif,.webp,image/png,image/jpeg,image/bmp,image/gif,image/webp" multiple required></label>
          <button class="btn btn-primary" type="submit">Tải ảnh vào kho chưa gán nhãn</button>
          <p class="panel-note">Ảnh được lưu riêng trong <code>data/raw/images/uploads/</code>, không tự đưa vào tập huấn luyện và không bị đổi nhãn.</p>
        </form>
        <form id="image-cluster-form" class="stack-form image-form">
          <label class="field"><span>Số nhóm cần tạo (2–64)</span><input name="clusters" type="number" min="2" max="64" value="4" required></label>
          <button class="btn btn-primary" type="submit" ${data.job?.running ? "disabled" : ""}>Phân tích và gom nhóm toàn bộ ảnh trong kho</button>
          <p class="panel-note">Kho hiện có ${fmtInt(data.image_inbox_count || 0)} ảnh. Mỗi lượt tối đa 5.000 ảnh; có thể chia tập lớn thành các lô. Thuật toán hiện tại dùng đặc trưng ảnh xám để gom nhóm sơ bộ, chưa hiểu ngữ nghĩa như mô hình vision pretrained.</p>
        </form>
        <form id="image-batch-predict-form" class="stack-form image-form">
          <label class="field"><span>Số xác suất class hiển thị mỗi ảnh (1–64)</span><input name="top_k" type="number" min="1" max="64" value="8" required></label>
          <button class="btn btn-primary" type="submit" ${data.job?.running || !classifierMeta ? "disabled" : ""}>Phân loại hàng loạt ảnh trong kho</button>
          <p class="panel-note">Tối đa 500 ảnh/lượt. Hana tự gán nhãn khi checkpoint đạt validation gate, confidence ≥ 90%, margin top-2 ≥ 30% và ảnh chưa tồn tại trong dataset. Các trường hợp còn lại tự động cách ly; không cần duyệt từng ảnh.</p>
        </form>
        ${batchPredictionBlock}
        ${clusterBlock}
      </section>

      <section class="panel image-section">
        <div class="panel-head"><h3>4 · Image VAE · sinh ảnh từ đầu</h3><span class="meta">encoder/decoder MLP · ELBO · latent N(0, I)</span></div>
        ${generatorBlock}
        <div class="auto-config-preview"><strong>Cấu hình Hana dự kiến</strong><span>${vaeAuto.epochs} epochs · ${vaeAuto.image_size}px · hidden ${vaeAuto.hidden_size} · latent ${vaeAuto.latent_dim} · batch ${vaeAuto.batch_size} · LR ${vaeAuto.learning_rate} · β ${vaeAuto.beta}</span><small>Tự cân đối theo quy mô dữ liệu và ngân sách RAM.</small></div>
        <form id="image-vae-form" class="stack-form image-form">
          <input type="hidden" name="auto" value="true"><button class="btn btn-primary" type="submit" ${data.job?.running ? "disabled" : ""}>Tự động cấu hình và huấn luyện VAE</button>
        </form>
      </section>

      <section class="panel image-section">
        <div class="panel-head"><h3>5 · Sinh ảnh PNG từ VAE</h3><span class="meta">latent ~ N(0, I) · nearest-neighbor upscale</span></div>
        <div class="auto-config-preview"><strong>Thông số sinh ảnh do Hana tự tính</strong><span>${generateAuto.samples_per_class} mẫu/class · scale ${generateAuto.scale} · seed ${generateAuto.seed}</span><small>Giữ mức sinh mẫu phù hợp với bộ nhớ và VAE hiện có.</small></div>
        <form id="image-generate-form" class="stack-form">
          <label class="field"><span>Chỉ sinh một số class (để trống = tất cả)</span><input name="classes" placeholder="circle,square"></label>
          <input type="hidden" name="auto" value="true"><button class="btn btn-primary" type="submit">Tự cấu hình và sinh ảnh PNG</button>
        </form>
        ${generatedBlock}
      </section>
      ${promptComposerBlock}
      ${comfyuiBlock}
      ${mobileclipBlock}
      ${mobileclipBatchBlock}
    </div>`;
  }

  async function runImageAction(form, busyLabel, task) {
    const button = form.querySelector("button[type=submit]");
    const label = button ? button.textContent : "";
    if (button) { button.disabled = true; button.textContent = busyLabel; }
    try {
      await task();
    } catch (err) {
      toast(err.message || "Thao tác ảnh thất bại.", true);
    } finally {
      if (button) { button.disabled = false; button.textContent = label; }
    }
  }

  function renderImageView() {
    revokeImageBlobUrls();
    mainEl.innerHTML = renderCurrent(state.lastData || {});
    hydrateImagePreviews();
  }

  async function refreshImageLab() {
    const [images, comfyui, mobileclip] = await Promise.all([api("/api/images"), api("/api/images/comfyui/status"), api("/api/images/mobileclip/status")]);
    state.comfyuiStatus = comfyui;
    state.mobileclipStatus = mobileclip;
    state.lastData = { ...images, comfyui, mobileclip };
    renderImageView();
  }

  async function uploadImageFile(path, file) {
    const headers = {};
    if (state.apiKey) headers["x-api-key"] = state.apiKey;
    if (file.type) headers["content-type"] = file.type;
    let res;
    try {
      res = await fetch(path, { method: "POST", headers, body: file, cache: "no-store" });
    } catch (_) {
      throw new Error("Không kết nối được Hana API.");
    }
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_) { data = null; }
    if (!res.ok) {
      throw new Error((data && (data.detail || data.error)) || `HTTP ${res.status}${res.status === 413 ? " (ảnh vượt quá 16 MiB)" : ""}`);
    }
    return data || {};
  }

  async function fetchView(view) {
    switch (view) {
      case "overview": {
        const [overview, training, experiments] = await Promise.all([
          api("/api/overview"), api("/api/training"), api("/api/experiments"),
        ]);
        return { overview, training, reports: experiments.reports || [] };
      }
      case "input": {
        const [config, assets] = await Promise.all([api("/api/config"), api("/api/data/assets")]);
        return { ...config, assets };
      }
      case "builder": {
        const [models, specs] = await Promise.all([api("/api/models"), api("/api/model-specs")]);
        return { models, specs };
      }
      case "monitor": {
        const [hardware, trainingStatus, training, language, images, experiments, nodes, assets] = await Promise.all([
          api("/api/system/hardware"), api("/api/training/status"), api("/api/training"), api("/api/language"), api("/api/images"), api("/api/experiments"), api("/api/cluster/nodes"), api("/api/data/assets"),
        ]);
        return { hardware, trainingStatus, training: { ...training, status: trainingStatus }, language, images, nodes, assets, reports: experiments.reports || [] };
      }
      case "datasets":
        return Promise.all([api("/api/datasets"), api("/api/data/assets")]).then(([datasets, assets]) => ({...datasets, assets}));
      case "corpus":
        return api("/api/language/corpus");
      case "knowledge":
        return api("/api/language/knowledge");
      case "models":
        return api("/api/models");
      case "training":
        return api("/api/training");
      case "language":
        return api("/api/language");
      case "images":
        return Promise.all([api("/api/images"), api("/api/images/comfyui/status"), api("/api/images/mobileclip/status")]).then(([images, comfyui, mobileclip]) => ({ ...images, comfyui, mobileclip }));
      case "evaluation":
        return api("/api/evaluation");
      case "experiments": {
        const list = await api("/api/experiments");
        if (state.selectedExperiment) {
          try {
            state.experimentDetail = await api(`/api/experiments/${encodeURIComponent(state.selectedExperiment)}`);
          } catch (err) {
            if (err.status === 404) {
              state.selectedExperiment = null;
              state.experimentDetail = null;
            } else {
              throw err;
            }
          }
        }
        return list;
      }
      case "inference":
        return { models: await api("/api/models") };
      case "workflow":
        return api("/api/datasets");
      case "chat": {
        const [training, evaluation, experiments, language] = await Promise.all([
          api("/api/training"), api("/api/evaluation"), api("/api/experiments"), api("/api/language"),
        ]);
        return { training, evaluation, experiments, language };
      }
      default:
        throw new Error(`Unknown view: ${view}`);
    }
  }

  function setBusy(busy) {
    refreshBtn.classList.toggle("is-busy", busy);
    refreshBtn.disabled = busy;
    const label = refreshBtn.querySelector("span");
    if (label) label.textContent = busy ? "Đang tải…" : "Làm mới";
  }

  function showBanner(html) {
    bannerEl.innerHTML = html;
    bannerEl.hidden = !html;
  }

  function renderAuthState(message) {
    mainEl.innerHTML = `<div class="state-panel state-auth">
      <h3>API key required</h3>
      <p>${esc(message || "Enter the API key from HANA_API_KEY in the top bar, then refresh.")}</p>
      <p class="muted">The key is kept only in this browser tab's session storage and sent as <code>x-api-key</code>.</p>
    </div>`;
  }

  function renderErrorState(message) {
    mainEl.innerHTML = `<div class="state-panel state-error">
      <h3>Could not load this view</h3>
      <p>${esc(message)}</p>
      <button class="btn" type="button" data-action="retry">Try again</button>
    </div>`;
  }

  function renderTrainingMonitor(data) {
    const hw = data.hardware?.hardware || data.hardware || {};
    const train = data.training || {};
    const image = data.images || {};
    const language = data.language || {};
    const active = [];
    if (train.status?.running) active.push("Tabular ML");
    if (image.job?.running) active.push("Image Lab");
    if (language.bigram_training || language.transformer_training || language.instruction_training || language.conversation_pipeline?.training_in_progress) active.push("Language / Transformer");
    const classifier = image.classifier?.metadata;
    const vae = image.vae?.metadata;
    const latestTabular = train.train || train.training || null;
    const latestTransformer = language.latest_transformer?.metadata || language.latest_transformer || null;
    const autoWorkloads = (data.hardware?.auto?.workloads || []).map((name) => `<span class="monitor-chip">${esc(modelName(name))}</span>`).join("");
    const stat = (label, value, hint = "") => `<div class="monitor-stat"><small>${esc(label)}</small><strong>${esc(value)}</strong>${hint ? `<span>${esc(hint)}</span>` : ""}</div>`;
    const gpuRows = (hw.gpu_devices || []).map((gpu) => `<article class="monitor-job"><strong>${esc(gpu.name)}</strong><p>${esc(String(gpu.vendor || "unknown").toUpperCase())} · ${gpu.memory_total_mb == null ? "VRAM không đọc được" : `${fmtInt(gpu.memory_total_mb)} MB VRAM`}</p><small>Nguồn phát hiện: ${esc(gpu.detection_source || "system")}</small></article>`).join("");
    const hardwareDetail = `<section class="panel"><div class="panel-head"><h3>Hardware Profiler · máy đang chạy Hana</h3><span class="tag ${hw.gpu_backend_supported ? "tag-good" : "tag-warn"}">${hw.gpu_backend_supported ? "GPU backend khả dụng" : "Backend train CPU"}</span></div><div class="monitor-stats">${stat("CPU host", hw.cpu_model || "Không đọc được", `${fmtInt(hw.host_logical_cores)} luồng host`)}${stat("CPU hiệu lực", `${fmtFloat(hw.cpu_limit_cores ?? hw.logical_cores, 2)} core`, hw.containerized ? "Đã áp dụng cgroup quota" : "Theo máy host")}${stat("RAM khả dụng", hw.available_memory_mb == null ? "—" : `${fmtInt(hw.available_memory_mb)} MB`)}${stat("Ngân sách Auto Tune", `${fmtInt(hw.memory_budget_mb)} MB`, "Giới hạn an toàn")}${stat("GPU phát hiện", fmtInt((hw.gpu_devices || []).length), hw.gpu_memory_total_mb == null ? "VRAM chưa đọc được" : `${fmtInt(hw.gpu_memory_total_mb)} MB VRAM tối đa`)}</div><div class="monitor-job-grid">${gpuRows || `<article class="monitor-job"><strong>Không phát hiện GPU</strong><p>Auto Tune vẫn tự tính cấu hình phù hợp CPU/RAM.</p></article>`}</div><p class="panel-note">${hw.gpu_available ? "GPU phần cứng đã được phát hiện nhưng backend train GPU chưa được tích hợp; mọi tác vụ vẫn chạy CPU." : "Không có GPU được phát hiện."} ${esc(hw.training_parallelism || "single_threaded")}. Profile được tính lại trên từng máy/instance và có xét giới hạn container.</p></section>`;
    const nodeData = data.nodes || {};
    const nodeRows = (nodeData.nodes || []).map((node) => {
      const nodeHw = node.hardware || {};
      const online = node.connection_state === "online";
      return `<article class="monitor-job"><div class="monitor-job-head"><strong>${esc(node.name || node.node_id)}</strong><span class="tag ${online ? "tag-good" : "tag-warn"}">${online ? esc(node.status || "online") : "Offline"}</span></div><p>${esc(node.node_id)} · ${esc(nodeHw.os || "OS?")} / ${esc(nodeHw.arch || "arch?")}</p><div class="monitor-chip-list"><span class="monitor-chip">CPU ${fmtInt(nodeHw.logical_cores)} core</span><span class="monitor-chip">RAM ${nodeHw.available_memory_mb == null ? "—" : `${fmtInt(nodeHw.available_memory_mb)} MB`}</span><span class="monitor-chip">GPU ${fmtInt((nodeHw.gpu_devices || []).length)}</span><span class="monitor-chip">${nodeHw.gpu_backend_supported ? "GPU backend" : "CPU backend"}</span></div><small>Heartbeat ${fmtInt(node.heartbeat_age_seconds)} giây trước · Agent ${esc(node.agent_version || "?")} · Protocol ${fmtInt(node.protocol_version)}</small>${node.current_job_id ? `<small>Job: ${esc(node.current_job_id)}</small>` : ""}</article>`;
    }).join("");
    const nodePanel = `<section class="panel"><div class="panel-head"><h3>Node Fleet · các máy đã đăng ký</h3><span class="tag ${nodeData.online_count ? "tag-good" : "tag-warn"}">${fmtInt(nodeData.online_count)} online / ${fmtInt(nodeData.node_count)} tổng</span></div><div class="monitor-job-grid">${nodeRows || `<article class="monitor-job"><strong>Chưa có worker node</strong><p>Registry đã sẵn sàng nhận đăng ký có xác thực. Cần cấu hình HANA_NODE_TOKEN và cài Node Agent tương thích trên máy worker.</p></article>`}</div><p class="panel-note">Heartbeat timeout: ${fmtInt(nodeData.heartbeat_timeout_seconds)} giây · Protocol ${fmtInt(nodeData.protocol_version)} · ${nodeData.registration_enabled ? "Đã bật xác thực đăng ký node" : "Chưa cấu hình HANA_NODE_TOKEN"}. ${nodeData.dispatch_enabled ? "Job dispatch đã bật." : "Chưa phân phối job từ xa: hiện chỉ quản lý node và xem trước tài nguyên, chưa có worker execution/lease/artifact transport."}</p></section>`;
    const previewDetail = (data.hardware?.auto?.image_previews || []).filter((item) => item.selected).map((item) => `<article class="monitor-job"><strong>${esc(modelName(item.workload))}</strong><p>${esc(Object.entries(item.selected).map(([key, value]) => `${key}: ${value}`).join(" · "))}</p></article>`).join("");
    const jobCard = (name, running, description) => `<article class="monitor-job"><div class="monitor-job-head"><strong>${esc(name)}</strong><span class="tag ${running ? "tag-warn" : "tag-good"}">${running ? "Đang chạy" : "Không chạy"}</span></div><p>${esc(description)}</p></article>`;
    const rawAssets = data.assets?.assets || [];
    const rawAssetRows = rawAssets.slice(-12).reverse().map((asset) => ({cells:cells([asset.source_filename || asset.asset_id, asset.modality, asset.status || "stored_unprocessed", fmtInt(asset.size_bytes)])}));
    const assetQueuePanel = `<section class="panel"><div class="panel-head"><h3>Dữ liệu đang chờ pipeline chuyên biệt</h3><span class="meta">${fmtInt(rawAssets.length)} tệp</span></div><p class="panel-note">Tệp được tiếp nhận nhưng chưa có bộ giải mã/huấn luyện tương ứng sẽ ở trạng thái chờ. Hana không tự gán nhãn hoặc tuyên bố đã train khi chưa xử lý được dữ liệu.</p>${rawAssetRows.length ? table([{label:"Tệp"},{label:"Loại"},{label:"Trạng thái"},{label:"Bytes",num:true}], rawAssetRows) : emptyState("Chưa có dữ liệu chờ", "Tệp mới sẽ xuất hiện tại đây sau khi tiếp nhận.")}</section>`;
    const lastFailure = state.lastAutomationError || train.status?.last_failure;
    const failurePanel = lastFailure ? `<section class="panel"><div class="panel-head"><h3>Lần xử lý cần chú ý</h3><span class="tag tag-warn">${esc(lastFailure.stage || "failed")}</span></div><p>${esc(lastFailure.message || lastFailure.error || "Tác vụ chưa hoàn tất.")}</p><small>${esc(lastFailure.dataset_id || "")} · ${esc(lastFailure.failure_classification || "unclassified")} · ${esc(lastFailure.at || fmtTimeShort(lastFailure.updated_at))}</small><p class="panel-note">Hana chỉ thử lại tối đa một lần cho lỗi HTTP 429/503. Lỗi nội bộ chưa được retry tự động; cần phân loại và xác minh checkpoint trước khi khởi động lại.</p></section>` : "";
    const trainingJobs = Array.isArray(train.status?.jobs) ? train.status.jobs : [];
    const trainingJobRows = trainingJobs.slice(0, 8).map((job) => ({cells:cells([
      {html:`<strong>${esc(job.dataset_id || "Dataset")}</strong><small class="muted mono">${esc(job.request_id || "")}</small>`},
      {html:`<span class="tag ${job.status === "succeeded" ? "tag-good" : job.status === "failed" ? "tag-warn" : "tag-accent"}">${esc(job.status || "unknown")}</span>`},
      esc(job.stage || "—"), fmtInt(job.attempt_count), fmtInt(job.retry_count),
      esc(job.failure_classification || "—"), fmtTimeShort(job.updated_at),
    ])}));
    const trainingHistoryPanel = `<section class="panel"><div class="panel-head"><h3>Lịch sử job huấn luyện</h3><span class="meta">${fmtInt(trainingJobs.length)} bản ghi gần nhất</span></div>${trainingJobRows.length ? table([{label:"Dataset"},{label:"Trạng thái"},{label:"Giai đoạn"},{label:"Lần chạy",num:true},{label:"Retry",num:true},{label:"Phân loại lỗi"},{label:"Cập nhật"}],trainingJobRows) : emptyState("Chưa có job được lưu","Job tabular mới sẽ ghi trạng thái bền vững vào workspace.")}<p class="panel-note">${train.status?.recovery_policy?.automatic_retry ? "Retry tự động được bật theo policy." : "Không tự retry lỗi training chưa phân loại. Retry count hiện tại bằng 0; checkpoint resume chưa được hỗ trợ bởi trainer tabular."}</p></section>`;
    return `<section class="monitor-shell"><div class="section-intro"><span class="smart-input-kicker">HANA · MODEL OPERATIONS</span><h2>Hana tự xử lý · bạn chỉ cần theo dõi</h2><p>Theo dõi tập trung tài nguyên, tác vụ, worker và kết quả. Auto Tune chọn cấu hình theo phần cứng và dữ liệu; checkpoint đang phục vụ không bị thay thế tự động.</p></div>${hardwareDetail}${nodePanel}${failurePanel}
      <section class="panel monitor-active"><div class="panel-head"><h3>Trạng thái xử lý</h3><span class="tag ${active.length ? "tag-warn" : "tag-good"}">${active.length ? `${active.length} tác vụ đang chạy` : "Không có tác vụ chạy"}</span></div><div class="monitor-job-grid">${jobCard("Tabular ML", !!train.status?.running, train.status?.message || "Huấn luyện dữ liệu bảng")}${jobCard("Image Classifier & VAE", !!image.job?.running, "Xử lý ảnh theo pipeline hiện có")}${jobCard("Language / Transformer", !!(language.bigram_training || language.transformer_training || language.instruction_training), "Huấn luyện ngôn ngữ theo corpus đã chuẩn bị")}</div></section>
      ${trainingHistoryPanel}
      <section class="panel"><div class="panel-head"><h3>Kết quả gần nhất đã ghi nhận</h3><span class="meta">Không suy diễn khi thiếu báo cáo</span></div><div class="monitor-job-grid"><article class="monitor-job"><strong>Image Classifier</strong><p>${classifier ? `Val accuracy ${fmtPct(classifier.best_val_accuracy)} · best epoch ${dash(classifier.best_epoch)}` : "Chưa có checkpoint classifier."}</p><small>${esc(image.classifier?.auto_config?.workload ? "Có Auto Tune report" : "Chưa có Auto Tune report")}</small></article><article class="monitor-job"><strong>Image VAE</strong><p>${vae ? `Val reconstruction MSE ${fmtFloat(vae.final_val_mse, 5)} · epochs ${dash(vae.epochs_run)}` : "Chưa có checkpoint VAE."}</p><small>${esc(image.vae?.auto_config?.workload ? "Có Auto Tune report" : "Chưa có Auto Tune report")}</small></article><article class="monitor-job"><strong>Tabular ML</strong><p>${latestTabular ? `Validation accuracy ${fmtPct(latestTabular.val_accuracy)} · best epoch ${dash(latestTabular.best_epoch)}` : "Chưa có báo cáo train tabular."}</p></article><article class="monitor-job"><strong>Transformer</strong><p>${latestTransformer ? `Checkpoint: ${dash(latestTransformer.model_id || latestTransformer.checkpoint || "đã có")}` : "Chưa có checkpoint Transformer."}</p></article></div></section>
      ${assetQueuePanel}<section class="panel"><div class="panel-head"><h3>Phạm vi tự động hóa</h3><span class="tag tag-good">Hardware-aware Auto Tune</span></div><div class="monitor-chip-list">${autoWorkloads || "Auto Tune đang tải cấu hình."}</div><div class="monitor-job-grid">${previewDetail || "<p class='panel-note'>Chưa có bản xem trước thông số.</p>"}</div><p class="panel-note">Auto Tune hiện là heuristic có giới hạn, không phải tối ưu toàn cục. Định dạng chưa có adapter sẽ được lưu chờ xử lý, không tạo metrics giả hoặc tự train sai mô hình.</p></section></section>`;
  }

  function renderCurrent(data) {
    switch (state.view) {
      case "overview": return renderOverview(data);
      case "input": return renderInputData(data);
      case "builder": return renderBuilder(data);
      case "monitor": return renderTrainingMonitor(data);
      case "datasets": return renderDatasets(data);
      case "corpus": return renderCorpus(data);
      case "knowledge": return renderKnowledge(data);
      case "models": return renderModels(data);
      case "training": return renderTraining(data);
      case "language": return renderLanguageLab(data);
      case "images": return renderImageLab(data);
      case "evaluation": return renderEvaluation(data);
      case "experiments": return renderExperiments(data, state.experimentDetail);
      case "inference": return renderInference(data);
      case "workflow": return renderWorkflow(data);
      case "chat": return renderChat(data);
      default: return "";
    }
  }

  function syncAutoParameterVisibility(root = mainEl) {
    root.querySelectorAll("form").forEach((form) => {
      const auto = form.querySelector('input[name="auto"]');
      if (!auto) return;
      form.querySelectorAll("[data-auto-params]").forEach((group) => {
        group.hidden = auto.checked;
      });
    });
  }

  async function loadView(view, { silent = false } = {}) {
    const seq = ++state.loadSeq;
    revokeImageBlobUrls();
    if (!silent) {
      mainEl.innerHTML = skeleton();
      showBanner("");
    }
    setBusy(true);
    try {
      const data = await fetchView(view);
      if (seq !== state.loadSeq) return;
      state.lastData = data;
      if (view === "chat" && !state.trainingResult) {
        const trainReport = data.training && data.training.train;
        const testReport = data.evaluation && data.evaluation.test;
        if (trainReport || testReport) {
          state.trainingResult = {
            report: trainReport || null,
            checkpoint: trainReport && trainReport.checkpoint || null,
            evaluation: testReport ? { report: testReport, macro_f1: null } : null,
          };
          writeSessionJson("hana.trainingResult", state.trainingResult);
        }
      }
      mainEl.innerHTML = renderCurrent(data);
      syncAutoParameterVisibility(mainEl);
      if (view === "language" || view === "chat") refreshInstructionConversations();
      if (view === "images") hydrateImagePreviews();
      showBanner("");
      const now = new Date();
      updatedEl.textContent = `Updated ${now.toLocaleTimeString()}`;
    } catch (err) {
      if (seq !== state.loadSeq) return;
      if (err.status === 401) {
        showBanner("<span><strong>Authentication required.</strong> Enter the API key to load dashboard data.</span>");
        renderAuthState(err.message);
        keyInput.focus();
      } else {
        showBanner(`<span><strong>Request failed.</strong> ${esc(err.message)}</span><button class="btn btn-small" type="button" data-action="retry">Retry</button>`);
        renderErrorState(err.message);
      }
      updatedEl.textContent = `Last attempt ${new Date().toLocaleTimeString()}`;
    } finally {
      if (seq === state.loadSeq) setBusy(false);
    }
  }

  function switchView(view) {
    if (!PRIMARY_VIEWS.has(view)) view = "input";
    if (!VIEW_META[view]) return;
    state.view = view;
    const meta = VIEW_META[view];
    titleEl.textContent = meta.title;
    crumbEl.textContent = meta.crumb;
    document.title = `${meta.title} · Hana Model Studio`;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      const active = btn.dataset.view === view;
      btn.classList.toggle("is-active", active);
      if (active) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    if (location.hash !== `#${view}`) history.replaceState(null, "", `#${view}`);
    clearInterval(state.monitorPollTimer);
    state.monitorPollTimer = null;
    if (view === "monitor") {
      state.monitorPollTimer = setInterval(() => {
        if (!document.hidden && !refreshBtn.disabled) loadView("monitor", { silent: true });
      }, MONITOR_REFRESH_MS);
    }
    loadView(view);
    mainEl.focus({ preventScroll: true });
  }

  function toast(message, isError = false) {
    clearTimeout(state.toastTimer);
    toastEl.textContent = message;
    toastEl.classList.toggle("is-error", isError);
    toastEl.classList.add("is-visible");
    state.toastTimer = setTimeout(() => toastEl.classList.remove("is-visible"), 3600);
  }

  async function refreshInstructionConversations() {
    const host = $("#instruction-chat-conversations");
    if (!host) return;
    try {
      const result = await api("/api/language/conversations");
      state.chatConversations = result.conversations || [];
      host.innerHTML = state.chatConversations.length ? state.chatConversations.map((item) =>
        `<button type="button" class="hana-conversation-item ${item.conversation_id === state.activeConversationId ? "is-active" : ""}" data-action="open-instruction-conversation" data-conversation-id="${esc(item.conversation_id)}"><strong>${esc(item.title || "Cuộc trò chuyện")}</strong><small>${fmtTimeShort(item.updated_at)}</small></button>`
      ).join("") : `<p class="muted">Chưa có cuộc trò chuyện nào.</p>`;
      if (state.activeConversationId) {
        const active = state.chatConversations.some((item) => item.conversation_id === state.activeConversationId);
        if (active && $("#instruction-chat-log")) {
          const conversation = await api(`/api/language/conversations/${encodeURIComponent(state.activeConversationId)}`);
          const feed = $("#instruction-chat-log");
          feed.innerHTML = "";
          for (const item of conversation.messages || []) appendInstructionChatMessage(item.role, item.content || "", item.citations || []);
          if (!(conversation.messages || []).length) feed.innerHTML = `<div class="chat-empty">Hãy bắt đầu cuộc trò chuyện.</div>`;
        } else if (!active) {
          state.activeConversationId = null;
        }
      }
    } catch (err) {
      host.innerHTML = `<p class="muted">Không tải được lịch sử: ${esc(err.message)}</p>`;
    }
  }

  async function openInstructionConversation(conversationId) {
    state.activeConversationId = conversationId;
    await refreshInstructionConversations();
  }

  async function createInstructionConversation() {
    const result = await api("/api/language/conversations", { method: "POST", body: { title: "Cuộc trò chuyện mới" } });
    await openInstructionConversation(result.conversation_id);
    $("#instruction-chat-message")?.focus();
  }

  async function streamInstructionMessage(conversationId, message) {
    const headers = { "content-type": "application/json", "accept": "text/event-stream" };
    if (state.apiKey) headers["x-api-key"] = state.apiKey;
    const response = await fetch(`/api/language/conversations/${encodeURIComponent(conversationId)}/messages`, {
      method: "POST", headers, cache: "no-store",
      body: JSON.stringify({ message, max_new_tokens: 128, temperature: 0.7 }),
    });
    if (!response.ok) {
      let detail = `Lỗi API (${response.status})`;
      try { const data = await response.json(); detail = data.detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    const feed = $("#instruction-chat-log");
    feed?.querySelector(".chat-empty")?.remove();
    const paragraph = appendInstructionChatMessage("assistant", "");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let final = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, boundary); buffer = buffer.slice(boundary + 2);
        const eventName = (block.match(/^event:\s*(.+)$/m) || [])[1] || "message";
        const dataLine = (block.match(/^data:\s*(.+)$/m) || [])[1];
        if (!dataLine) continue;
        let data; try { data = JSON.parse(dataLine); } catch (_) { continue; }
        if (eventName === "token" && paragraph) {
          paragraph.textContent += data.delta || "";
          if (feed) feed.scrollTop = feed.scrollHeight;
        } else if (eventName === "done") {
          final = data;
          if (paragraph && !paragraph.textContent) paragraph.textContent = data.assistant_response || "Hana chưa tạo được câu trả lời.";
          if (paragraph && Array.isArray(data.citations) && data.citations.length) {
            const sources = document.createElement("div");
            sources.className = "chat-citations";
            const label = document.createElement("strong"); label.textContent = "Nguồn tham chiếu"; sources.append(label);
            for (const citation of data.citations) {
              const link = document.createElement("a"); link.href = citation.source_url || "#"; link.target = "_blank"; link.rel = "noopener noreferrer";
              link.textContent = `[${citation.citation_id || "nguồn"}] ${citation.title || "Tài liệu"}`; sources.append(link);
            }
            paragraph.parentElement?.append(sources);
          }
        } else if (eventName === "error") {
          throw new Error(data.message || "Không thể sinh câu trả lời.");
        }
      }
    }
    await refreshInstructionConversations();
    return final;
  }

  // ------------------------------------------------------------------
  // Interactions
  // ------------------------------------------------------------------
  async function mutate(path, body, successText) {
    try {
      const result = await api(path, { method: "POST", body });
      toast(typeof successText === "function" ? successText(result) : successText);
      await loadView(state.view, { silent: true });
    } catch (err) {
      if (err.status === 401) {
        showBanner("<span><strong>Authentication required.</strong> Enter the API key to manage models.</span>");
        toast("API key required", true);
      } else {
        toast(err.message, true);
      }
    }
  }

  document.addEventListener("click", async (event) => {
    const navBtn = event.target.closest("[data-view]");
    if (navBtn) {
      switchView(navBtn.dataset.view);
      return;
    }

    const actionEl = event.target.closest("[data-action]");
    if (!actionEl) return;
    const action = actionEl.dataset.action;

    if (action === "comfyui-refresh-job") {
      const promptId = actionEl.dataset.promptId;
      if (!promptId) return;
      actionEl.disabled = true;
      try {
        state.comfyuiJob = await api(`/api/images/comfyui/jobs/${encodeURIComponent(promptId)}`);
        renderImageView();
        toast(state.comfyuiJob.completed ? `ComfyUI hoàn tất; đã lưu ${state.comfyuiJob.saved_outputs?.length || 0} ảnh vào Hana.` : "ComfyUI vẫn đang xử lý hoặc chưa có history.");
      } catch (err) {
        actionEl.disabled = false;
        toast(err.message || "Không thể kiểm tra ComfyUI job.", true);
      }
      return;
    } else if (action === "image-predict") {
      const image = actionEl.dataset.imagePath;
      if (!image) return;
      actionEl.disabled = true;
      try {
        state.imageProbeFile = null;
        state.imagePrediction = await api("/api/images/classifier/predict", { method: "POST", body: { image, top_k: 8 } });
        renderImageView();
        document.querySelector(".image-prediction")?.scrollIntoView({ behavior: "smooth", block: "center" });
      } catch (err) {
        toast(err.message || "Không thể dự đoán ảnh.", true);
        actionEl.disabled = false;
      }
      return;
    } else if (action === "open-corpus") {
      try {
        state.corpusDetail = await api(`/api/language/corpus/${encodeURIComponent(actionEl.dataset.corpusId)}`);
        state.corpusQuality = await api(`/api/language/corpus/${encodeURIComponent(actionEl.dataset.corpusId)}/quality`);
        state.corpusReviewTarget = null;
        mainEl.innerHTML = renderCorpus(state.lastData || {});
      } catch (err) { toast(err.message || "Không thể mở corpus.", true); }
    } else if (action === "reset-corpus-filters") {
      state.corpusFilters = { query: "", status: "all", domain: "all" };
      mainEl.innerHTML = renderCorpus(state.lastData || {});
    } else if (action === "review-corpus-record") {
      if (!state.corpusDetail || !actionEl.dataset.sampleId) return;
      state.corpusReviewTarget = { sampleId: actionEl.dataset.sampleId, status: actionEl.dataset.status || "approved" };
      mainEl.innerHTML = renderCorpus(state.lastData || {});
      $("#corpus-review-heading")?.scrollIntoView({behavior:"smooth",block:"center"});
    } else if (action === "close-corpus-review") {
      state.corpusReviewTarget = null;
      mainEl.innerHTML = renderCorpus(state.lastData || {});
    } else if (action === "export-corpus") {
      if (!state.corpusDetail) return;
      try {
        const result = await api(`/api/language/corpus/${encodeURIComponent(state.corpusDetail.corpus_id)}/export`, {method:"POST",body:{seed:42}});
        state.corpusExport = result.export;
        mainEl.innerHTML = renderCorpus(state.lastData || {});
        toast(`Đã export SFT ${fmtInt(result.export.total_examples)} mẫu và pretraining ${fmtInt(result.export.pretraining_total_documents)} tài liệu.`, false);
      } catch (err) { toast(err.message || "Không thể export corpus.", true); }
    } else if (action === "derive-sft-candidates") {
      if (!state.corpusDetail) return;
      const button = actionEl;
      button.disabled = true;
      button.textContent = "Đang tạo SFT candidate…";
      try {
        const result = await api(`/api/language/corpus/${encodeURIComponent(state.corpusDetail.corpus_id)}/derive-sft`, {method:"POST",body:{}});
        state.lastData = await api("/api/language/corpus");
        state.corpusDetail = await api(`/api/language/corpus/${encodeURIComponent(result.corpus_id)}`);
        state.corpusExport = null;
        mainEl.innerHTML = renderCorpus(state.lastData);
        toast(`Đã tạo ${fmtInt(result.record_count)} SFT candidate từ corpus đã duyệt. Tất cả đang pending_review để kiểm tra thủ công.`);
      } catch (err) { toast(err.message || "Không thể tạo SFT candidate.", true); }
      finally { button.disabled = false; button.textContent = "Tạo SFT candidate từ văn bản đã duyệt"; }
    } else if (action === "train-pretraining-export") {
      if (!state.corpusExport || !state.corpusExport.export_id) return;
      const button = actionEl;
      button.disabled = true;
      button.textContent = "Đang huấn luyện Transformer…";
      try {
        const result = await api("/api/language/transformer/train", {method:"POST",body:{
          export_id: state.corpusExport.export_id, auto: true
        }});
        state.corpusExport.pretrained_model_id = result.model_id;
        const test = result.test_evaluation;
        toast(`Đã pretrain ${result.model_id}. Test loss: ${fmtFloat(test && test.loss, 4)} · perplexity: ${fmtFloat(test && test.perplexity, 3)}. ${autoConfigSummary(result.auto_config)}`, false);
        mainEl.innerHTML = renderCorpus(state.lastData || {});
      } catch (err) { toast(err.message || "Không thể huấn luyện từ corpus export.", true); }
      finally { button.disabled = false; button.textContent = "Huấn luyện Transformer từ đầu"; }
    } else if (action === "train-sft-export") {
      if (!state.corpusExport || !state.corpusExport.export_id) return;
      const button = actionEl;
      button.disabled = true;
      button.textContent = "Đang instruction fine-tuning…";
      try {
        const body = {export_id:state.corpusExport.export_id,auto:true};
        if (state.corpusExport.pretrained_model_id) body.base_model_id = state.corpusExport.pretrained_model_id;
        const result = await api("/api/language/transformer/chat/train-from-export", {method:"POST",body});
        const test = result.test_evaluation;
        toast(`Đã tạo candidate ${result.model_id}; chưa được đưa vào Chat. Test loss: ${fmtFloat(test && test.loss, 4)} · perplexity: ${fmtFloat(test && test.perplexity, 3)}. ${autoConfigSummary(result.auto_config)} Kiểm tra lịch sử SFT để duyệt thủ công.`, false);
      } catch (err) { toast(err.message || "Không thể instruction fine-tuning từ SFT export.", true); }
      finally { button.disabled = false; button.textContent = "Instruction fine-tuning từ checkpoint"; }
    } else if (action === "promote-instruction-candidate") {
      const modelId = actionEl.dataset.modelId;
      if (!modelId) return;
      const reviewer = window.prompt("Tên người kiểm duyệt candidate (bạn phải tự xem test loss/perplexity, provenance và benchmark):");
      if (!reviewer || !reviewer.trim()) return;
      const benchmarkRunId = window.prompt("Nhập ID của benchmark test run đã chạy đủ 6 nhóm và đã chấm tất cả câu:");
      if (!benchmarkRunId || !benchmarkRunId.trim()) return;
      if (!window.confirm(`Xác nhận đã xem held-out test, provenance và toàn bộ 6 nhóm benchmark (${benchmarkRunId.trim()}) cho checkpoint ${modelId}, đồng ý đưa candidate vào Hana Chat production?`)) return;
      actionEl.disabled = true;
      try {
        const result = await api(`/api/language/transformer/chat/candidates/${encodeURIComponent(modelId)}/promote`, {
          method:"POST", body:{approve:true,reviewer:reviewer.trim(),benchmark_run_id:benchmarkRunId.trim(),notes:"Đã xác nhận xem held-out test evaluation, provenance và benchmark hội thoại đủ sáu nhóm trên Language Model Lab."}
        });
        toast(`Đã duyệt ${result.model_id}; checkpoint hiện là Hana Chat production.`);
        await loadView("language");
      } catch (err) {
        toast(err.message || "Không thể duyệt candidate.", true);
        actionEl.disabled = false;
      }
    } else if (action === "review-knowledge") {
      const documentId = actionEl.dataset.documentId;
      if (!documentId) return;
      const reviewer = window.prompt("Tên người kiểm duyệt tài liệu:");
      if (!reviewer || !reviewer.trim()) return;
      const notes = window.prompt("Ghi chú kiểm duyệt:") || "";
      try {
        await api(`/api/language/knowledge/${encodeURIComponent(documentId)}/review`, {method:"POST",body:{approved:true,reviewer:reviewer.trim(),notes}});
        toast("Đã duyệt tài liệu. Tài liệu có thể xuất hiện trong kết quả BM25.");
        await loadView("knowledge");
      } catch (err) { toast(err.message || "Không thể duyệt tài liệu.", true); }
    } else if (action === "new-instruction-conversation") {
      try { await createInstructionConversation(); } catch (err) { toast(err.message, true); }
    } else if (action === "open-instruction-conversation") {
      try { await openInstructionConversation(actionEl.dataset.conversationId); } catch (err) { toast(err.message, true); }
    } else if (action === "retry") {
      loadView(state.view);
    } else if (action === "refresh") {
      loadView(state.view);
    } else if (action === "toggle-experiment-compare") {
      const name = actionEl.dataset.name;
      if (!name) return;
      if (state.selectedExperiments.includes(name)) {
        state.selectedExperiments = state.selectedExperiments.filter((item) => item !== name);
      } else if (state.selectedExperiments.length < 4) {
        state.selectedExperiments = [...state.selectedExperiments, name];
      } else {
        toast("Chỉ có thể so sánh tối đa 4 thí nghiệm cùng lúc.", true);
      }
      mainEl.innerHTML = renderExperiments(state.lastData, state.experimentDetail);
    } else if (action === "compare-experiments") {
      if (state.selectedExperiments.length < 2) return;
      mainEl.innerHTML = renderExperiments(state.lastData, state.experimentDetail);
    } else if (action === "inspect-experiment") {
      const name = actionEl.dataset.name;
      state.selectedExperiment = name;
      state.experimentDetail = null;
      if (state.view !== "experiments") {
        switchView("experiments");
      } else {
        try {
          state.experimentDetail = await api(`/api/experiments/${encodeURIComponent(name)}`);
          mainEl.innerHTML = renderExperiments(state.lastData, state.experimentDetail);
        } catch (err) {
          toast(err.message, true);
        }
      }
    } else if (action === "preview-instruction-dataset") {
      const datasetId = actionEl.dataset.datasetId;
      if (!datasetId) return;
      try {
        state.instructionDatasetDetail = await api(`/api/language/datasets/${encodeURIComponent(datasetId)}?limit=50`);
        mainEl.innerHTML = renderLanguageLab(state.lastData || {});
      } catch (err) {
        toast(err.message || "Không thể đọc dataset.", true);
      }
    } else if (action === "compare-language-experiments") {
      const runIds = Array.from(document.querySelectorAll(".language-experiment-choice:checked")).map((node) => node.value);
      if (!runIds.length || runIds.length > 10) { toast("Chọn từ 1 đến 10 experiment để so sánh.", true); return; }
      try {
        state.experimentComparison = await api(`/api/language/experiments/compare?run_ids=${encodeURIComponent(runIds.join(","))}`);
        mainEl.innerHTML = renderLanguageLab(state.lastData || {});
      } catch (err) { toast(err.message || "Không thể so sánh experiment.", true); }
    } else if (action === "run-language-evaluation" || action === "run-language-grounded-evaluation") {
      const evaluationSetId = actionEl.dataset.evaluationSetId;
      if (!evaluationSetId) return;
      actionEl.disabled = true;
      try {
        const useRag = action === "run-language-grounded-evaluation";
        const result = await api(`/api/language/evaluation-sets/${encodeURIComponent(evaluationSetId)}/run`, {method:"POST",body:{use_rag:useRag}});
        const grounding = result.grounding_pass_rate == null ? "không có case grounding" : `grounding pass ${(result.grounding_pass_rate*100).toFixed(1)}%`;
        toast(`Đã đánh giá ${fmtInt(result.case_count)} câu bằng ${result.model_id}. ${grounding}. Cần đọc citation và duyệt nội dung thực tế.`);
        await loadView("language");
      } catch (err) { toast(err.message || "Không thể chạy đánh giá.", true); }
      finally { actionEl.disabled = false; }
    } else if (action === "train-dataset") {
      const datasetId = actionEl.dataset.datasetId;
      const selected = (state.lastData && state.lastData.uploaded_datasets || [])
        .find((dataset) => dataset.dataset_id === datasetId);
      if (!selected) {
        toast("Không tìm thấy dataset đã chọn. Hãy tải lại trang Datasets.", true);
        return;
      }
      state.uploadedDataset = selected;
      writeSessionJson("hana.uploadedDataset", selected);
      switchView("training");
    } else if (action === "activate") {
      const name = actionEl.dataset.name;
      const version = Number(actionEl.dataset.version);
      if (!name || !Number.isFinite(version)) return;
      actionEl.disabled = true;
      await mutate(`/models/${encodeURIComponent(name)}/activate`, { version }, (res) =>
        `Serving ${name} v${res && res.served ? res.served.version : version}`);
    } else if (action === "rollback") {
      const name = actionEl.dataset.name;
      if (!name) return;
      actionEl.disabled = true;
      await mutate(`/models/${encodeURIComponent(name)}/rollback`, undefined, (res) =>
        `Rolled back ${name} to v${res && res.served ? res.served.version : "?"}`);
    }
  });

  // Smart input: detect file/content type locally before choosing the supported intake route.
  function smartModality(file) {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (["csv"].includes(ext)) return "csv";
    if (["png","jpg","jpeg","webp","bmp","gif","tif","tiff"].includes(ext)) return "image";
    if (["txt","md","json","jsonl"].includes(ext)) return "text";
    if (["wav","mp3","flac","ogg","m4a"].includes(ext)) return "audio";
    if (["mp4","mov","mkv","webm","avi"].includes(ext)) return "video";
    return "unknown";
  }

  // RFC-4180-style parser: supports quoted commas, escaped quotes and newlines.
  // This is a preflight check; the Rust csv crate remains the authoritative reader.
  function smartParseCsv(content) {
    const source = String(content || "").replace(/^\uFEFF/, "");
    const records = [];
    let record = [], field = "", quoted = false, afterQuote = false;
    for (let i = 0; i < source.length; i += 1) {
      const ch = source[i];
      if (quoted) {
        if (ch === '"') {
          if (source[i + 1] === '"') { field += '"'; i += 1; }
          else { quoted = false; afterQuote = true; }
        } else field += ch;
        continue;
      }
      if (afterQuote && ch !== "," && ch !== "\r" && ch !== "\n" && !/\s/.test(ch)) {
        throw new Error("CSV có ký tự không hợp lệ sau dấu ngoặc kép đóng.");
      }
      if (ch === '"') {
        if (field.trim()) throw new Error("CSV có dấu ngoặc kép không đúng vị trí.");
        field = ""; quoted = true; afterQuote = false;
      } else if (ch === ",") {
        record.push(field.trim()); field = ""; afterQuote = false;
      } else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && source[i + 1] === "\n") i += 1;
        record.push(field.trim());
        if (record.some((cell) => cell !== "")) records.push(record);
        record = []; field = ""; afterQuote = false;
      } else {
        if (afterQuote && /\s/.test(ch)) continue;
        field += ch;
      }
    }
    if (quoted) throw new Error("CSV chưa đóng dấu ngoặc kép.");
    if (field.length || record.length || afterQuote) {
      record.push(field.trim());
      if (record.some((cell) => cell !== "")) records.push(record);
    }
    return records;
  }

  function smartLooksLikeTrainingCsv(content) {
    try {
      const header = smartParseCsv(content)[0] || [];
      return header.includes("target") && header.some((name) => /^f\d+$/.test(name));
    } catch (_) { return false; }
  }

  function smartCsvInfo(content) {
    let records;
    try { records = smartParseCsv(content); }
    catch (error) { return { valid: false, reason: error.message }; }
    if (records.length < 2) return { valid: false, reason: "CSV cần có hàng tiêu đề và ít nhất một dòng dữ liệu." };
    const header = records[0].map((value) => value.trim());
    if (new Set(header).size !== header.length) return { valid: false, reason: "CSV có tên cột bị trùng." };
    const featureNames = header.filter((name) => /^f\d+$/.test(name));
    const featureIndexes = featureNames.map((name) => Number(name.slice(1))).sort((a, b) => a - b);
    if (!header.includes("target") || !featureNames.length) return { valid: false, reason: "CSV huấn luyện cần các cột f0, f1, … và cột target." };
    if (featureIndexes.some((value, index) => value !== index)) return { valid: false, reason: "Các cột đặc trưng phải liên tục từ f0 (f0, f1, …)." };
    const nFeatures = featureNames.length;
    if (header.length !== nFeatures + 1) return { valid: false, reason: "CSV chỉ được chứa các cột f0..fN và target; hãy bỏ các cột không dùng." };
    const targetIndex = header.indexOf("target");
    const labels = new Set();
    const classCounts = new Map();
    for (let rowIndex = 1; rowIndex < records.length; rowIndex += 1) {
      const cols = records[rowIndex];
      if (cols.length !== header.length) return { valid: false, reason: `Dòng ${rowIndex + 1} có ${cols.length} cột, trong khi tiêu đề có ${header.length} cột.` };
      for (let col = 0; col < nFeatures; col += 1) {
        const raw = cols[header.indexOf(`f${col}`)].trim();
        if (!raw || ["na", "nan", "null"].includes(raw.toLowerCase())) {
          return { valid: false, reason: `Dòng ${rowIndex + 1}, cột f${col} đang thiếu giá trị. Cấu hình hiện tại yêu cầu điền đủ dữ liệu trước khi tải lên.` };
        }
        if (!Number.isFinite(Number(raw))) {
          return { valid: false, reason: `Dòng ${rowIndex + 1}, cột f${col} phải là số hữu hạn.` };
        }
      }
      const rawLabel = cols[targetIndex].trim();
      const label = Number(rawLabel);
      if (!rawLabel || !Number.isSafeInteger(label) || label < 0) return { valid: false, reason: `Dòng ${rowIndex + 1}: target phải là số nguyên không âm.` };
      labels.add(label);
      classCounts.set(label, (classCounts.get(label) || 0) + 1);
    }
    const maxLabel = Math.max(...labels);
    if (labels.size < 2 || maxLabel > 99) return { valid: false, reason: "Cần ít nhất 2 lớp, nhãn liên tục từ 0 và tối đa 100 lớp." };
    if (labels.size !== maxLabel + 1) return { valid: false, reason: "Nhãn target phải liên tục từ 0 (ví dụ 0, 1, 2)." };
    const smallClass = [...classCounts.entries()].find(([, count]) => count < 3);
    if (smallClass) return { valid: false, reason: `Lớp ${smallClass[0]} chỉ có ${smallClass[1]} mẫu; cần ít nhất 3 mẫu/lớp cho chia train/validation/test mặc định.` };
    return { valid: true, n_features: nFeatures, n_classes: labels.size, rows: records.length - 1 };
  }

  function smartSetStatus(message, ready = false, isError = false) {
    const status = $("#smart-detection");
    const submit = $("#smart-submit");
    if (!status || !submit) return;
    status.textContent = message;
    status.classList.toggle("is-error", isError);
    submit.disabled = !ready;
  }

  function smartRefreshPreview() {
    const fileInput = $("#smart-input-files");
    const textInput = $("#smart-input-text");
    if (!fileInput || !textInput) return;
    const files = Array.from(fileInput.files || []);
    const content = textInput.value.trim();
    if (files.length && content) return smartSetStatus("Chỉ chọn tệp hoặc dán nội dung trong một lần tiếp nhận.", false, true);
    if (files.length) {
      if (files.some((file) => !file.size || file.size > 100 * 1024 * 1024)) return smartSetStatus("Có tệp rỗng hoặc vượt giới hạn 100 MiB.", false, true);
      const types = files.map(smartModality);
      if (types.includes("unknown") || new Set(types).size > 1) return smartSetStatus("Định dạng không được hỗ trợ hoặc đang trộn nhiều loại dữ liệu.", false, true);
      if (types[0] === "csv" && files.length !== 1) return smartSetStatus("Mỗi lần chỉ tiếp nhận một tệp CSV để kiểm tra cấu trúc.", false, true);
      if (types[0] === "csv") {
        const selected = files[0];
        smartSetStatus("CSV · Hana đang đọc tiêu đề, nhãn và số dòng…", false);
        selected.text().then((content) => {
          if (!$("#smart-input-files")?.files?.length || $("#smart-input-files").files[0] !== selected) return;
          const info = smartCsvInfo(content);
          smartSetStatus(info.valid ? `CSV hợp lệ · ${info.rows} dòng · ${info.n_features} đặc trưng · ${info.n_classes} lớp` : info.reason, info.valid, !info.valid);
        }).catch(() => smartSetStatus("Không thể đọc nội dung CSV này.", false, true));
        return;
      }
      smartSetStatus(`${files.length} tệp · ${types[0] === "csv" ? "CSV — đang kiểm tra cấu trúc" : `đã nhận diện nhóm ${types[0]}`} · ${(files.reduce((n, f) => n + f.size, 0) / 1024 / 1024).toFixed(2)} MiB`, true);
      return;
    }
    if (content) {
      const looksCsv = smartLooksLikeTrainingCsv(content);
      if (looksCsv) {
        const info = smartCsvInfo(content);
        smartSetStatus(info.valid ? `CSV nhận diện được · ${info.rows} dòng · ${info.n_features} đặc trưng · ${info.n_classes} lớp` : info.reason, info.valid, !info.valid);
      } else {
        smartSetStatus(`Văn bản · ${content.length.toLocaleString()} ký tự · sẽ lưu thành dữ liệu thô, chưa đưa vào huấn luyện.`, true);
      }
      return;
    }
    smartSetStatus("Chưa có dữ liệu · Hana đang chờ đầu vào", false);
  }

  document.addEventListener("change", (event) => {
    if (event.target.matches('input[name="auto"]')) {
      const form = event.target.closest("form");
      if (form) syncAutoParameterVisibility(form);
    }
    if (event.target.matches("#smart-input-files")) {
      if (event.target.files.length) $("#smart-input-text").value = "";
      smartRefreshPreview();
    }
  });
  document.addEventListener("input", (event) => {
    if (event.target.matches("#smart-input-text")) {
      if (event.target.value.trim()) $("#smart-input-files").value = "";
      smartRefreshPreview();
    }
  });
  document.addEventListener("click", (event) => {
    if (event.target.closest("#smart-browse") || event.target.closest("#smart-dropzone")) $("#smart-input-files")?.click();
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.matches("#smart-dropzone") && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault(); $("#smart-input-files")?.click();
    }
  });
  ["dragenter", "dragover"].forEach((name) => document.addEventListener(name, (event) => {
    const zone = event.target.closest && event.target.closest("#smart-dropzone");
    if (zone) { event.preventDefault(); zone.classList.add("is-dragover"); }
  }));
  ["dragleave", "drop"].forEach((name) => document.addEventListener(name, (event) => {
    const zone = event.target.closest && event.target.closest("#smart-dropzone");
    if (!zone) return;
    event.preventDefault(); zone.classList.remove("is-dragover");
    if (name === "drop") {
      const input = $("#smart-input-files");
      if (event.dataTransfer && event.dataTransfer.files.length) {
        input.files = event.dataTransfer.files; $("#smart-input-text").value = ""; smartRefreshPreview();
      }
    }
  }));

  document.addEventListener("submit", async (event) => {
    const imageDatasetForm = event.target.closest("#image-dataset-form");
    if (imageDatasetForm) {
      event.preventDefault();
      const values = new FormData(imageDatasetForm);
      const body = {
        auto: true,
        classes: String(values.get("classes") || "").split(",").map((item) => item.trim()).filter(Boolean),
      };
      await runImageAction(imageDatasetForm, "Đang tạo dataset…", async () => {
        const result = await api("/api/images/dataset", { method: "POST", body });
        state.imagePrediction = null;
        await refreshImageLab();
        toast(`Đã tạo ${fmtInt(result.total_images)} ảnh PNG tổng hợp trong ${result.path}.`);
      });
      return;
    }

    const imageClassifierForm = event.target.closest("#image-classifier-form");
    if (imageClassifierForm) {
      event.preventDefault();
      const body = { auto: true };
      await runImageAction(imageClassifierForm, "Đang huấn luyện classifier…", async () => {
        const result = await api("/api/images/classifier/train", { method: "POST", body });
        state.imagePrediction = null;
        await refreshImageLab();
        const meta = result.metadata || {};
        toast(`Classifier đã huấn luyện ${meta.epochs_run || "?"} epoch · val accuracy ${fmtPct(meta.best_val_accuracy)} · val loss ${fmtFloat(meta.best_val_loss, 4)}.`);
      });
      return;
    }

    const imageVaeForm = event.target.closest("#image-vae-form");
    if (imageVaeForm) {
      event.preventDefault();
      const body = { auto: true };
      await runImageAction(imageVaeForm, "Đang huấn luyện VAE…", async () => {
        const result = await api("/api/images/vae/train", { method: "POST", body });
        await refreshImageLab();
        const meta = result.metadata || {};
        toast(`VAE đã huấn luyện ${meta.epochs_run || "?"} epoch · val reconstruction MSE ${fmtFloat(meta.final_val_mse, 5)} · val KL ${fmtFloat(meta.final_val_kl, 4)}.`);
      });
      return;
    }

    const imageGenerateForm = event.target.closest("#image-generate-form");
    if (imageGenerateForm) {
      event.preventDefault();
      const values = new FormData(imageGenerateForm);
      const body = { auto: true };
      const classes = String(values.get("classes") || "").split(",").map((item) => item.trim()).filter(Boolean);
      if (classes.length) body.classes = classes;
      await runImageAction(imageGenerateForm, "Đang sinh ảnh…", async () => {
        const manifest = await api("/api/images/vae/generate", { method: "POST", body });
        await refreshImageLab();
        toast(`Đã sinh ${fmtInt((manifest.items || []).length)} ảnh PNG (${manifest.width}×${manifest.height}, seed ${manifest.seed}).`);
      });
      return;
    }

    const imageUploadForm = event.target.closest("#image-upload-form");
    if (imageUploadForm) {
      event.preventDefault();
      const values = new FormData(imageUploadForm);
      const className = String(values.get("class") || "").trim();
      if (!/^[a-z0-9_-]{1,32}$/.test(className)) {
        toast("Class phải gồm chữ thường, chữ số, dấu _ hoặc - (1–32 ký tự).", true);
        return;
      }
      const files = values.getAll("files").filter((item) => item instanceof File && item.size > 0);
      if (!files.length) { toast("Chọn ít nhất một ảnh PNG/JPEG/BMP.", true); return; }
      const tooBig = files.find((file) => file.size > 16 * 1024 * 1024);
      if (tooBig) { toast(`${tooBig.name}: ảnh vượt quá giới hạn 16 MiB.`, true); return; }
      await runImageAction(imageUploadForm, "Đang tải ảnh…", async () => {
        let ok = 0;
        const errors = [];
        for (const file of files) {
          try {
            const query = `class=${encodeURIComponent(className)}&filename=${encodeURIComponent(file.name || "image.png")}`;
            await uploadImageFile(`/api/images/dataset/upload?${query}`, file);
            ok += 1;
          } catch (err) {
            errors.push(`${file.name || "image"}: ${err.message}`);
          }
        }
        state.imageUploadClass = className;
        await refreshImageLab();
        if (errors.length) {
          toast(`Đã thêm ${ok}/${files.length} ảnh vào class ${className}. Lỗi: ${errors.slice(0, 3).join("; ")}`, true);
        } else {
          toast(`Đã thêm ${ok} ảnh vào class ${className}. Huấn luyện lại classifier/VAE để dùng ảnh mới.`);
        }
      });
      return;
    }

    const imagePredictUploadForm = event.target.closest("#image-predict-upload-form");
    if (imagePredictUploadForm) {
      event.preventDefault();
      const values = new FormData(imagePredictUploadForm);
      const file = values.get("file");
      if (!(file instanceof File) || !file.size) { toast("Chọn một ảnh PNG/JPEG/BMP để dự đoán.", true); return; }
      if (file.size > 16 * 1024 * 1024) { toast("Ảnh vượt quá giới hạn 16 MiB.", true); return; }
      await runImageAction(imagePredictUploadForm, "Đang dự đoán ảnh…", async () => {
        const query = `filename=${encodeURIComponent(file.name || "image.png")}&top_k=8`;
        const result = await uploadImageFile(`/api/images/classifier/predict-upload?${query}`, file);
        state.imageProbeFile = file;
        state.imagePrediction = result;
        renderImageView();
        document.querySelector(".image-prediction")?.scrollIntoView({ behavior: "smooth", block: "center" });
        toast(`Dự đoán: ${result.predicted_class} (${fmtPct(result.confidence)} tin cậy).`);
      });
      return;
    }

    const imageInboxForm = event.target.closest("#image-inbox-form");
    if (imageInboxForm) {
      event.preventDefault();
      const values = new FormData(imageInboxForm);
      const files = values.getAll("files").filter((item) => item instanceof File && item.size > 0);
      if (!files.length) { toast("Chọn ít nhất một ảnh PNG/JPEG/BMP.", true); return; }
      const invalid = files.find((file) => file.size > 16 * 1024 * 1024);
      if (invalid) { toast(`${invalid.name}: vượt giới hạn 16 MiB.`, true); return; }
      await runImageAction(imageInboxForm, "Đang đưa ảnh vào kho…", async () => {
        let ok = 0;
        const errors = [];
        for (const file of files) {
          try {
            await uploadImageFile(`/api/images/inbox/upload?filename=${encodeURIComponent(file.name || "image.png")}`, file);
            ok += 1;
          } catch (err) { errors.push(`${file.name}: ${err.message}`); }
        }
        await refreshImageLab();
        toast(errors.length ? `Đã lưu ${ok}/${files.length} ảnh. Lỗi: ${errors.slice(0, 2).join("; ")}` : `Đã lưu ${ok} ảnh vào kho chưa gán nhãn.` , errors.length > 0);
      });
      return;
    }

    const imageClusterForm = event.target.closest("#image-cluster-form");
    if (imageClusterForm) {
      event.preventDefault();
      const clusters = Number(new FormData(imageClusterForm).get("clusters"));
      if (!Number.isInteger(clusters) || clusters < 2 || clusters > 64) { toast("Số nhóm phải từ 2 đến 64.", true); return; }
      await runImageAction(imageClusterForm, "Đang trích xuất đặc trưng và gom nhóm…", async () => {
        const result = await api("/api/images/cluster", { method: "POST", body: JSON.stringify({ clusters, feature_size: 16 }) });
        state.lastData = await api("/api/images");
        renderImageView();
        toast(`Đã gom ${fmtInt(result.report?.image_count)} ảnh thành ${fmtInt(result.report?.clusters?.length)} nhóm.`);
      });
      return;
    }

    const imageBatchPredictForm = event.target.closest("#image-batch-predict-form");
    if (imageBatchPredictForm) {
      event.preventDefault();
      const topK = Number(new FormData(imageBatchPredictForm).get("top_k"));
      if (!Number.isInteger(topK) || topK < 1 || topK > 64) { toast("top_k phải từ 1 đến 64.", true); return; }
      await runImageAction(imageBatchPredictForm, "Đang phân loại từng ảnh trong kho…", async () => {
        state.imageBatchPrediction = await api("/api/images/classifier/predict-batch", { method: "POST", body: { top_k: topK } });
        renderImageView();
        const report = state.imageBatchPrediction.report;
        toast(`Smart Auto Labeler: ${report.auto_labeled_count || 0} ảnh đã tự gán nhãn, ${report.quarantined_count || 0} ảnh cách ly, ${report.duplicate_count || 0} ảnh trùng.`);
      });
      return;
    }

    const mobileclipForm = event.target.closest("#mobileclip-cluster-form");
    if (mobileclipForm) {
      event.preventDefault();
      const clusters = Number(new FormData(mobileclipForm).get("clusters"));
      if (!Number.isInteger(clusters) || clusters < 2 || clusters > 64) { toast("Số nhóm ngữ nghĩa phải từ 2 đến 64.", true); return; }
      await runImageAction(mobileclipForm, "Đang trích xuất embedding MobileCLIP-S0…", async () => {
        state.mobileclipReport = await api("/api/images/mobileclip/cluster", { method: "POST", body: { clusters } });
        renderImageView();
        const report = state.mobileclipReport.report;
        toast(`MobileCLIP-S0 đã nhóm ${fmtInt(report.image_count)} ảnh thành ${fmtInt(report.clusters?.length)} nhóm ngữ nghĩa; ${fmtInt(report.failed_count || 0)} ảnh lỗi.`);
      });
      return;
    }

    const promptForm = event.target.closest("#image-prompt-form");
    if (promptForm) {
      event.preventDefault();
      const values = new FormData(promptForm);
      const body = Object.fromEntries(["description", "style", "composition", "lighting", "aspect_ratio", "detail_level", "negative_prompt"].map((key) => [key, String(values.get(key) || "").trim()]));
      await runImageAction(promptForm, "Hana đang phân tích mô tả và soạn prompt…", async () => {
        const result = await api("/api/images/prompt/compose", { method: "POST", body });
        const promptInput = document.querySelector('#comfyui-generate-form [name="prompt"]');
        if (promptInput) promptInput.value = result.prompt;
        const negativeInput = document.querySelector('#comfyui-generate-form [name="negative_prompt"]');
        if (negativeInput) negativeInput.value = result.negative_prompt;
        const preview = document.getElementById("image-prompt-preview");
        if (preview) preview.textContent = `${result.prompt}\n\nNegative: ${result.negative_prompt}\n${result.note}`;
        toast("Đã soạn prompt và điền vào ComfyUI. Hãy kiểm tra workflow có positive/negative prompt node phù hợp.");
      });
      return;
    }

    const imageMemorySearchForm = event.target.closest("#image-memory-search-form");
    if (imageMemorySearchForm) {
      event.preventDefault();
      const queryPath = String(new FormData(imageMemorySearchForm).get("query_path") || "").trim();
      await runImageAction(imageMemorySearchForm, "Đang tìm ảnh tham chiếu bằng MobileCLIP…", async () => {
        const result = await api("/api/images/memory/search", { method: "POST", body: { query_path: queryPath, limit: 12 } });
        const target = document.getElementById("image-memory-results");
        if (target) target.innerHTML = result.matches.length ? `<p class="panel-note">${result.matches.length} ảnh tương tự nhất:</p><ul>${result.matches.map((item) => `<li><code>${esc(item.path)}</code> · cosine similarity ${fmtFloat(item.similarity, 4)} · nhóm ${esc(item.cluster_id ?? "—")}</li>`).join("")}</ul>` : `<p class="panel-note">Kho ảnh chưa có embedding phù hợp. Hãy chạy phân nhóm MobileCLIP trước.</p>`;
      });
      return;
    }

    const imageTextMatchForm = event.target.closest("#image-text-match-form");
    if (imageTextMatchForm) {
      event.preventDefault();
      const values = new FormData(imageTextMatchForm);
      const queryPath = String(values.get("query_path") || "").trim();
      const candidates = String(values.get("candidates") || "").split(/\r?\n/).map((value) => value.trim()).filter(Boolean);
      if (!candidates.length || candidates.length > 64) { toast("Nhập từ 1 đến 64 mô tả, mỗi dòng một mô tả.", true); return; }
      await runImageAction(imageTextMatchForm, "MobileCLIP đang so sánh ảnh với mô tả văn bản…", async () => {
        const result = await api("/api/images/mobileclip/match-text", { method: "POST", body: { query_path: queryPath, candidates, limit: 20 } });
        const target = document.getElementById("image-text-match-results");
        if (target) target.innerHTML = `<p class="panel-note">Xếp hạng ứng viên · similarity cao nhất ${fmtFloat(result.top_similarity, 4)} · khoảng cách top-1/top-2 ${fmtFloat(result.top_margin, 4)}</p><ol>${result.ranked_candidates.map((item) => `<li>${esc(item.candidate)} — <strong>${fmtFloat(item.similarity, 4)}</strong></li>`).join("")}</ol>`;
      });
      return;
    }

    const mobileclipBatchForm = event.target.closest("#mobileclip-batch-form");
    if (mobileclipBatchForm) {
      event.preventDefault();
      const candidates = String(new FormData(mobileclipBatchForm).get("candidates") || "").split(/\r?\n/).map((value) => value.trim()).filter(Boolean);
      if (!candidates.length || candidates.length > 64 || candidates.some((value) => value.length > 500)) { toast("Nhập từ 1 đến 64 mô tả; mỗi mô tả tối đa 500 ký tự.", true); return; }
      await runImageAction(mobileclipBatchForm, "Hana đang phân tích toàn bộ kho ảnh…", async () => {
        const result = await api("/api/images/mobileclip/classify-batch", { method: "POST", body: { candidates } });
        const report = result.report;
        const target = document.getElementById("mobileclip-batch-results");
        if (target) target.innerHTML = `<p class="panel-note">Đã xử lý ${fmtInt(report.classified_count)} / ${fmtInt(report.source_image_count)} ảnh · nhóm được xếp hạng: ${fmtInt(report.unambiguous_count)} · chưa rõ: ${fmtInt(report.ambiguous_count)} · lỗi: ${fmtInt(report.failed_count)} · báo cáo <code>${esc(result.report_path)}</code>.</p><div class="image-cluster-grid">${report.groups.map((group) => `<article class="panel"><strong>${esc(group.candidate)}</strong><span class="meta">${fmtInt(group.image_count)} ảnh</span><small>${(group.images || []).slice(0, 8).map((path) => esc(path.split(/[\\/]/).pop())).join(" · ")}${group.image_count > 8 ? " · …" : ""}</small></article>`).join("")}</div>${report.ambiguous_images?.length ? `<h4>Ảnh chưa rõ nhãn (${fmtInt(report.ambiguous_images.length)})</h4><ul>${report.ambiguous_images.slice(0, 20).map((item) => `<li><code>${esc(item.path)}</code> · gần nhất: ${esc(item.top_candidate || "—")} · margin ${fmtFloat(item.top_margin, 4)}</li>`).join("")}</ul>` : ""}<p class="panel-note">${esc(report.ambiguity_rule || "")} · ${esc(report.limitation)}</p>`;
        toast(`MobileCLIP đã xếp hạng ${fmtInt(report.classified_count)} ảnh; ${fmtInt(report.ambiguous_count)} ảnh được cách ly khỏi nhóm nhãn.`);
      });
      return;
    }

    const comfyuiForm = event.target.closest("#comfyui-generate-form");
    if (comfyuiForm) {
      event.preventDefault();
      const values = new FormData(comfyuiForm);
      let workflow;
      try { workflow = JSON.parse(String(values.get("workflow") || "")); }
      catch (_) { toast("Workflow phải là JSON hợp lệ được export ở chế độ API của ComfyUI.", true); return; }
      if (!workflow || typeof workflow !== "object" || Array.isArray(workflow)) { toast("Workflow phải là JSON object dạng API graph.", true); return; }
      const prompt = String(values.get("prompt") || "").trim();
      const promptNodeId = String(values.get("prompt_node_id") || "").trim();
      const seedRaw = String(values.get("seed") || "").trim();
      const seed = seedRaw ? Number(seedRaw) : null;
      if (seedRaw && (!Number.isSafeInteger(seed) || seed < 0)) { toast("Seed phải là số nguyên không âm.", true); return; }
      const reference = values.get("reference");
      if (reference instanceof File && reference.size > 16 * 1024 * 1024) { toast("Ảnh tham chiếu vượt giới hạn 16 MiB.", true); return; }
      const referenceQuery = String(values.get("reference_query") || "").trim();
      const referenceLimit = Number(values.get("reference_limit") || 3);
      const referenceNodeIds = String(values.get("reference_node_ids") || "").split(",").map((value) => value.trim()).filter(Boolean);
      if (referenceQuery && (!Number.isInteger(referenceLimit) || referenceLimit < 1 || referenceLimit > 8 || referenceNodeIds.length < referenceLimit)) { toast("Cần nhập số ảnh từ 1–8 và đủ LoadImage node ID tương ứng, phân cách bằng dấu phẩy.", true); return; }
      const adapterNodeIds = String(values.get("adapter_node_ids") || "").split(",").map((value) => value.trim()).filter(Boolean);
      const samplerNodeId = String(values.get("sampler_node_id") || "").trim();
      const hasAdapterConfig = adapterNodeIds.length > 0 || samplerNodeId.length > 0;
      if (hasAdapterConfig && (!referenceQuery || adapterNodeIds.length !== referenceLimit || !samplerNodeId)) { toast("Để nối IP-Adapter, cần reference query, đủ IP-Adapter node IDs theo số ảnh và KSampler node ID.", true); return; }
      const modelOutputIndex = Number(values.get("adapter_model_output") || 0);
      if (!Number.isInteger(modelOutputIndex) || modelOutputIndex < 0 || modelOutputIndex > 16) { toast("Model output index phải từ 0 đến 16.", true); return; }
      const referenceRoles = String(values.get("reference_roles") || "").split(",").map((value) => value.trim().toLowerCase()).filter(Boolean);
      const allowedRoles = new Set(["subject", "identity", "style", "composition", "color", "detail", "general"]);
      if (referenceRoles.length && (referenceRoles.length !== referenceLimit || referenceRoles.some((role) => !allowedRoles.has(role)))) { toast("Vai trò ảnh phải đủ số lượng và chỉ dùng subject/style/composition/color/detail/general.", true); return; }
      const adapterWeightsRaw = String(values.get("adapter_weights") || "").trim();
      const adapterWeights = adapterWeightsRaw ? adapterWeightsRaw.split(",").map((value) => Number(value.trim())) : [];
      if (adapterWeightsRaw && (adapterWeights.length !== referenceLimit || adapterWeights.some((weight) => !Number.isFinite(weight) || weight < 0 || weight > 2))) { toast("Trọng số phải đủ số lượng, mỗi giá trị từ 0 đến 2.", true); return; }
      await runImageAction(comfyuiForm, "Đang gửi workflow local…", async () => {
        let referencePath = null;
        if (reference instanceof File && reference.size) {
          const uploaded = await uploadImageFile(`/api/images/inbox/upload?filename=${encodeURIComponent(reference.name || "reference.png")}`, reference);
          referencePath = uploaded.path;
        }
        const body = {
          workflow,
          ...(prompt ? { prompt, prompt_node_id: promptNodeId, prompt_input: String(values.get("prompt_input") || "text").trim() || "text" } : {}),
          ...(String(values.get("negative_prompt") || "").trim() ? { negative_prompt: String(values.get("negative_prompt")).trim(), negative_prompt_node_id: String(values.get("negative_prompt_node_id") || "").trim(), negative_prompt_input: String(values.get("negative_prompt_input") || "text").trim() || "text" } : {}),
          ...(seed !== null ? { seed, seed_node_id: String(values.get("seed_node_id") || "").trim(), seed_input: String(values.get("seed_input") || "seed").trim() || "seed" } : {}),
          ...(referencePath ? { reference_path: referencePath, image_node_id: String(values.get("image_node_id") || "").trim(), image_input: String(values.get("image_input") || "image").trim() || "image" } : {}),
          ...(referenceQuery ? { reference_query: referenceQuery, reference_limit: referenceLimit, reference_node_ids: referenceNodeIds } : {}),
          ...(hasAdapterConfig ? { multi_reference_graph: { adapter_node_ids: adapterNodeIds, sampler_node_id: samplerNodeId, model_input_key: String(values.get("adapter_model_input") || "model").trim() || "model", image_input_key: String(values.get("adapter_image_input") || "image").trim() || "image", model_output_index: modelOutputIndex, ...(referenceRoles.length ? { reference_roles: referenceRoles } : {}), ...(adapterWeights.length ? { adapter_weights: adapterWeights } : {}), weight_input_key: String(values.get("adapter_weight_input") || "weight").trim() } } : {}),
        };
        state.comfyuiJob = await api("/api/images/comfyui/generate", { method: "POST", body });
        await refreshImageLab();
        renderImageView();
        toast(`Đã đưa workflow vào hàng đợi ComfyUI local · ${state.comfyuiJob.prompt_id}.`);
      });
      return;
    }

    const corpusReviewForm = event.target.closest("#corpus-review-form");
    if (corpusReviewForm) {
      event.preventDefault();
      if (!state.corpusDetail) return;
      const values = new FormData(corpusReviewForm);
      const status = String(values.get("status") || "needs_revision");
      const reviewer = String(values.get("reviewer") || "").trim();
      const reviewerToken = String(values.get("reviewer_token") || "").trim() || state.reviewerToken;
      const notes = String(values.get("notes") || "").trim();
      const checks = {
        source_license_verified: values.get("source_license_verified") === "on",
        license_evidence_url: String(values.get("license_evidence_url") || "").trim(),
        privacy_checked: values.get("privacy_checked") === "on",
        factuality_checked: values.get("factuality_checked") === "on",
        safety_checked: values.get("safety_checked") === "on",
      };
      if (reviewerToken.length < 32) { toast("Token reviewer phải có ít nhất 32 ký tự.", true); return; }
      if (status === "approved") {
        if (!checks.source_license_verified || !checks.license_evidence_url || !checks.privacy_checked || !checks.factuality_checked || !checks.safety_checked) {
          toast("Chưa đủ điều kiện: cần xác minh license, URL bằng chứng, privacy, factuality và safety. Bản ghi chưa được duyệt.", true);
          return;
        }
        try { new URL(checks.license_evidence_url); } catch (_) { toast("URL bằng chứng license không hợp lệ.", true); return; }
        if (!/^https?:$/i.test(new URL(checks.license_evidence_url).protocol)) { toast("Bằng chứng license phải dùng HTTP hoặc HTTPS.", true); return; }
      }
      const submit = corpusReviewForm.querySelector("button[type=submit]");
      submit.disabled = true; submit.textContent = "Đang lưu quyết định…";
      try {
        state.reviewerToken = reviewerToken;
        sessionStorage.setItem("hana.reviewerToken", reviewerToken);
        await api(`/api/language/corpus/${encodeURIComponent(state.corpusDetail.corpus_id)}/review`, {method:"POST",body:{sample_id:corpusReviewForm.dataset.sampleId,status,reviewer,notes,...checks}});
        state.corpusDetail = await api(`/api/language/corpus/${encodeURIComponent(state.corpusDetail.corpus_id)}`);
        state.corpusQuality = await api(`/api/language/corpus/${encodeURIComponent(state.corpusDetail.corpus_id)}/quality`);
        state.lastData = await api("/api/language/corpus");
        state.corpusReviewTarget = null;
        mainEl.innerHTML = renderCorpus(state.lastData);
        toast("Đã lưu trạng thái kiểm duyệt và lịch sử quyết định.");
      } catch (err) {
        toast(err.message || "Không thể lưu kiểm duyệt.", true);
        submit.disabled = false; submit.textContent = "Lưu quyết định kiểm duyệt";
      }
      return;
    }

    const corpusFilterForm = event.target.closest("#corpus-filter-form");
    if (corpusFilterForm) {
      event.preventDefault();
      const values = new FormData(corpusFilterForm);
      state.corpusFilters = {
        query: String(values.get("query") || "").trim(),
        status: String(values.get("status") || "all"),
        domain: String(values.get("domain") || "all"),
      };
      mainEl.innerHTML = renderCorpus(state.lastData || {});
      return;
    }

    const knowledgeUploadForm = event.target.closest("#knowledge-upload-form");
    if (knowledgeUploadForm) {
      event.preventDefault();
      const values = new FormData(knowledgeUploadForm);
      const body = Object.fromEntries(["title","publisher","source_url","license","license_url","content"].map((key) => [key, String(values.get(key) || "")]));
      if (new TextEncoder().encode(body.content).length > 5 * 1024 * 1024) { toast("Nội dung vượt giới hạn 5 MiB.", true); return; }
      const button = knowledgeUploadForm.querySelector("button[type=submit]"); button.disabled = true;
      try {
        const result = await api("/api/language/knowledge", {method:"POST",body});
        toast(`Đã lưu ${result.document_id}; tài liệu đang chờ kiểm duyệt.`);
        await loadView("knowledge");
      } catch (err) { toast(err.message || "Không thể nhập tài liệu.", true); }
      finally { button.disabled = false; }
      return;
    }

    const knowledgeSearchForm = event.target.closest("#knowledge-search-form");
    if (knowledgeSearchForm) {
      event.preventDefault();
      const query = String(new FormData(knowledgeSearchForm).get("query") || "").trim();
      if (!query) return;
      const button = knowledgeSearchForm.querySelector("button[type=submit]"); button.disabled = true;
      try {
        state.knowledgeResults = await api("/api/language/knowledge/search", {method:"POST",body:{query,top_k:5}});
        mainEl.innerHTML = renderKnowledge(state.lastData || {});
      } catch (err) { toast(err.message || "Không thể tìm tài liệu.", true); }
      finally { button.disabled = false; }
      return;
    }

    const corpusUploadForm = event.target.closest("#corpus-upload-form");
    if (corpusUploadForm) {
      event.preventDefault();
      const file = $("#corpus-upload-file")?.files?.[0];
      if (!file) { toast("Hãy chọn tệp JSONL corpus.", true); return; }
      if (file.size > 5 * 1024 * 1024) { toast("Tệp vượt giới hạn 5 MiB.", true); return; }
      const button = corpusUploadForm.querySelector("button[type=submit]");
      button.disabled = true; button.textContent = "Đang xác thực schema và provenance…";
      try {
        const params = new URLSearchParams({filename:file.name});
        const headers = {"content-type":"application/x-ndjson"};
        if (state.apiKey) headers["x-api-key"] = state.apiKey;
        const response = await fetch(`/api/language/corpus?${params}`, {method:"POST",headers,body:file,cache:"no-store"});
        const raw = await response.text(); let result = null;
        try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
        if (!response.ok) throw new Error(result?.error || result?.detail || `Corpus upload failed (${response.status})`);
        state.corpusDetail = null;
        toast(`Đã nhập ${result.corpus_id}: ${fmtInt(result.record_count)} mẫu · đang chờ kiểm duyệt.`);
        await loadView("corpus");
      } catch (err) { toast(err.message || "Không thể nhập corpus.", true); }
      finally { button.disabled = false; button.textContent = "Kiểm tra và nhập corpus"; }
      return;
    }

    const evaluationRatingForm = event.target.closest(".evaluation-rating-form");
    if (evaluationRatingForm) {
      event.preventDefault();
      const values = new FormData(evaluationRatingForm);
      const runId = evaluationRatingForm.dataset.runId;
      const caseIndex = Number(evaluationRatingForm.dataset.caseIndex);
      try {
        await api(`/api/language/evaluation-runs/${encodeURIComponent(runId)}/ratings`, {method:"POST",body:{case_index:caseIndex,human_rating:Number(values.get("human_rating")),review_note:String(values.get("review_note") || "")}});
        toast("Đã lưu đánh giá thủ công.");
        await loadView("language");
      } catch (err) { toast(err.message || "Không thể lưu đánh giá.", true); }
      return;
    }

    const recordEditorForm = event.target.closest(".instruction-record-editor-form");
    if (recordEditorForm) {
      event.preventDefault();
      const datasetId = state.instructionDatasetDetail && state.instructionDatasetDetail.dataset && state.instructionDatasetDetail.dataset.dataset_id;
      if (!datasetId) { toast("Không xác định được dataset đang sửa.", true); return; }
      const values = new FormData(recordEditorForm);
      const index = Number(recordEditorForm.dataset.recordIndex);
      const record = {instruction:String(values.get("instruction") || ""),input:String(values.get("input") || ""),response:String(values.get("response") || "")};
      try {
        const result = await api(`/api/language/datasets/${encodeURIComponent(datasetId)}/records/${index}`, {method:"POST",body:{record,approved:values.has("approved")}});
        state.instructionDatasetDetail = null; state.instructionSplitManifest = null;
        toast(`Đã tạo phiên bản ${result.dataset.dataset_id}; bản gốc ${datasetId} được giữ nguyên.`);
        await loadView("language");
      } catch (err) { toast(err.message || "Không thể lưu phiên bản mới.", true); }
      return;
    }

    const instructionSplitForm = event.target.closest("#instruction-split-form");
    if (instructionSplitForm) {
      event.preventDefault();
      const datasetId = state.instructionDatasetDetail && state.instructionDatasetDetail.dataset && state.instructionDatasetDetail.dataset.dataset_id;
      if (!datasetId) { toast("Hãy mở một dataset trước khi tạo split.", true); return; }
      const values = new FormData(instructionSplitForm);
      try {
        state.instructionSplitManifest = await api(`/api/language/datasets/${encodeURIComponent(datasetId)}/splits`, {method:"POST",body:{seed:Number(values.get("seed")),validation_fraction:Number(values.get("validation_fraction"))}});
        mainEl.innerHTML = renderLanguageLab(state.lastData || {});
        toast(`Đã lưu split ${state.instructionSplitManifest.split_id}.`);
      } catch (err) { toast(err.message || "Không thể tạo split.", true); }
      return;
    }

    const evaluationSetForm = event.target.closest("#language-evaluation-set-form");
    if (evaluationSetForm) {
      event.preventDefault();
      const values = new FormData(evaluationSetForm);
      let cases;
      try { cases = JSON.parse(String(values.get("cases") || "")); }
      catch (_) { toast("Test cases phải là một mảng JSON hợp lệ.", true); return; }
      if (!Array.isArray(cases)) { toast("Test cases phải là một mảng JSON.", true); return; }
      try {
        const created = await api("/api/language/evaluation-sets", {method:"POST",body:{name:String(values.get("name") || ""),partition:String(values.get("partition") || "validation"),cases}});
        toast(`Đã tạo bộ kiểm thử ${created.evaluation_set_id} với ${fmtInt(created.case_count)} câu. Bộ này được cách ly khỏi training.`);
        await loadView("language");
      } catch (err) { toast(err.message || "Không thể tạo evaluation set.", true); }
      return;
    }

    const instructionDatasetSearchForm = event.target.closest("#instruction-dataset-search-form");
    if (instructionDatasetSearchForm) {
      event.preventDefault();
      if (!state.instructionDatasetDetail || !state.instructionDatasetDetail.dataset) return;
      const datasetId = state.instructionDatasetDetail.dataset.dataset_id;
      const query = new URLSearchParams({ q: $("#instruction-dataset-search").value.trim(), limit: "50" });
      try {
        state.instructionDatasetDetail = await api(`/api/language/datasets/${encodeURIComponent(datasetId)}?${query}`);
        mainEl.innerHTML = renderLanguageLab(state.lastData || {});
      } catch (err) {
        toast(err.message || "Không thể tìm trong dataset.", true);
      }
      return;
    }

    const languageTrainForm = event.target.closest("#language-train-form");
    if (languageTrainForm) {
      event.preventDefault();
      const corpus = $("#language-corpus").value.trim();
      if (!corpus) { toast("Hãy nhập corpus văn bản trước khi huấn luyện.", true); return; }
      const values = new FormData(languageTrainForm);
      const auto = values.get("auto") === "on";
      const documents = corpus.split(/\n\s*\n/).map((text) => text.trim()).filter(Boolean);
      if (documents.length < 2) { toast("Cần ít nhất 2 tài liệu; hãy ngăn cách chúng bằng một dòng trống để Hana giữ riêng validation.", true); return; }
      const button = languageTrainForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Đang khởi tạo trọng số và học…";
      try {
        const result = await api("/api/language/train", { method: "POST", body: {
          documents,
          auto,
          ...(!auto ? {
            epochs: Number(values.get("epochs")),
            learning_rate: Number(values.get("learning_rate")),
            hidden_size: Number(values.get("hidden_size")),
            max_vocab: Number(values.get("max_vocab")),
            seed: Number(values.get("seed")),
          } : {}),
        } });
        const first = result.report.history[0]?.mean_loss;
        const last = result.report.history[result.report.history.length - 1]?.mean_loss;
        const validation = result.report.history[result.report.history.length - 1]?.validation_loss;
        toast(`Đã huấn luyện ${result.model_id}. Train loss ${fmtFloat(first, 4)} → ${fmtFloat(last, 4)} · validation loss ${fmtFloat(validation, 4)}. ${autoConfigSummary(result.auto_config)}`);
        await loadView("language");
      } catch (err) {
        toast(err.message || "Language model training failed", true);
      } finally {
        button.disabled = false;
        button.querySelector("span").textContent = "Khởi tạo trọng số và huấn luyện";
      }
      return;
    }

    const transformerTrainForm = event.target.closest("#transformer-train-form");
    if (transformerTrainForm) {
      event.preventDefault();
      const corpus = $("#language-corpus")?.value.trim() || "";
      if (!corpus) { toast("Hãy nhập corpus ở mục 1 trước khi huấn luyện Transformer.", true); return; }
      const documents = corpus.split(/\n\s*\n/).map((text) => text.trim()).filter(Boolean);
      if (documents.length < 2) { toast("Cần ít nhất 2 tài liệu; hãy ngăn cách chúng bằng một dòng trống.", true); return; }
      const values = new FormData(transformerTrainForm);
      const auto = values.get("auto") === "on";
      const body = auto ? {auto:true} : Object.fromEntries(["epochs", "learning_rate", "d_model", "n_heads", "n_layers", "max_seq_len", "ff_hidden_size", "max_vocab", "seed"].map((key) => [key, Number(values.get(key))]));
      if (!auto && body.d_model % body.n_heads !== 0) { toast("d_model phải chia hết cho số attention heads.", true); return; }
      const button = transformerTrainForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Đang train Transformer · backprop + AdamW…";
      try {
        const result = await api("/api/language/transformer/train", { method: "POST", body: { ...body, documents } });
        const last = result.report.history[result.report.history.length - 1];
        toast(`Đã train Transformer ${result.model_id}. Validation loss: ${fmtFloat(last?.validation_loss, 4)} · ${fmtInt(result.report.parameter_count)} tham số. ${autoConfigSummary(result.auto_config)}`);
        await loadView("language");
      } catch (err) {
        toast(err.message || "Transformer training failed", true);
      } finally {
        button.disabled = false;
        button.querySelector("span").textContent = "Khởi tạo Transformer và huấn luyện";
      }
      return;
    }

    const instructionDatasetUploadForm = event.target.closest("#instruction-dataset-upload-form");
    if (instructionDatasetUploadForm) {
      event.preventDefault();
      const file = $("#instruction-dataset-file").files[0];
      if (!file) { toast("Hãy chọn tệp JSONL.", true); return; }
      if (file.size > 5 * 1024 * 1024) { toast("Tệp JSONL vượt giới hạn 5 MiB.", true); return; }
      const button = instructionDatasetUploadForm.querySelector("button[type=submit]");
      button.disabled = true; button.textContent = "Đang kiểm tra JSONL…";
      try {
        const params = new URLSearchParams({ filename: file.name });
        const headers = { "content-type": "application/x-ndjson" };
        if (state.apiKey) headers["x-api-key"] = state.apiKey;
        const response = await fetch(`/api/language/datasets/upload?${params}`, { method: "POST", headers, body: file, cache: "no-store" });
        const raw = await response.text(); let result = null;
        try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
        if (!response.ok) throw new Error(result && result.detail || `JSONL upload failed (${response.status})`);
        toast(`Đã nhập ${result.dataset_id}: ${fmtInt(result.record_count)} bản ghi hợp lệ, bỏ ${fmtInt(result.duplicate_count)} bản ghi trùng.`);
        await loadView("language");
      } catch (err) { toast(err.message || "Không thể nhập dataset.", true); }
      finally { button.disabled = false; button.textContent = "Kiểm tra và nhập dataset"; }
      return;
    }

    const instructionTrainForm = event.target.closest("#instruction-train-form");
    if (instructionTrainForm) {
      event.preventDefault();
      const datasetId = $("#instruction-dataset-select").value;
      const raw = $("#instruction-jsonl").value.trim();
      let records = null;
      if (!datasetId) {
        if (!raw) { toast("Chọn dataset đã nhập hoặc dán JSONL trước khi huấn luyện.", true); return; }
        records = [];
        for (const [index, line] of raw.split(/\r?\n/).entries()) {
          if (!line.trim()) continue;
          try { records.push(JSON.parse(line)); }
          catch (_) { toast(`JSONL dòng ${index + 1} không hợp lệ. Mỗi dòng phải là một JSON object.`, true); return; }
        }
        if (records.length < 2) { toast("Cần ít nhất 2 bản ghi instruction/response để tách validation.", true); return; }
        const invalid = records.findIndex((record) => !record || typeof record !== "object" || Array.isArray(record) || typeof record.instruction !== "string" || !record.instruction.trim() || typeof record.response !== "string" || !record.response.trim() || (record.input !== undefined && typeof record.input !== "string"));
        if (invalid >= 0) { toast(`Bản ghi ${invalid + 1} cần instruction và response dạng chuỗi; input là tùy chọn.`, true); return; }
      }
      const values = new FormData(instructionTrainForm);
      const auto = values.get("auto") === "on";
      const body = auto ? {auto:true} : Object.fromEntries(["epochs", "learning_rate", "d_model", "n_heads", "n_layers", "max_seq_len", "ff_hidden_size", "max_vocab", "seed"].map((key) => [key, Number(values.get(key))]));
      if (!auto && body.d_model % body.n_heads !== 0) { toast("d_model phải chia hết cho số attention heads.", true); return; }
      const splitId = $("#instruction-split-select").value || null;
      if (splitId) {
        const selectedSplit = availableSplits.find((split) => split.split_id === splitId) || state.instructionSplitManifest;
        if (!datasetId || !selectedSplit || selectedSplit.dataset_id !== datasetId) { toast("Split manifest phải thuộc đúng dataset đang chọn.", true); return; }
      }
      const button = instructionTrainForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Đang học câu trả lời của Hana…";
      try {
        const result = await api("/api/language/transformer/chat/train", { method: "POST", body: { ...body, ...(datasetId ? { dataset_id: datasetId, ...(splitId ? {split_id:splitId} : {}) } : { records }) } });
        const last = result.report.history[result.report.history.length - 1];
        toast(`Đã tạo instruction model ${result.model_id}. Assistant targets: ${fmtInt(result.report.training_examples)} · validation loss: ${fmtFloat(last?.validation_loss, 4)}. ${autoConfigSummary(result.auto_config)}`);
        await loadView("language");
      } catch (err) {
        toast(err.message || "Instruction training failed", true);
      } finally {
        button.disabled = false;
        button.querySelector("span").textContent = "Chạy SFT thử nghiệm (không promote)";
      }
      return;
    }

    const instructionChatForm = event.target.closest("#instruction-chat-form");
    if (instructionChatForm) {
      event.preventDefault();
      const message = $("#instruction-chat-message").value.trim();
      if (!message) return;
      const button = instructionChatForm.querySelector("button[type=submit]");
      const input = $("#instruction-chat-message");
      if (!state.activeConversationId) {
        try { await createInstructionConversation(); } catch (err) { toast(err.message, true); return; }
      }
      button.disabled = true;
      input.disabled = true;
      appendInstructionChatMessage("user", message);
      input.value = "";
      try {
        await streamInstructionMessage(state.activeConversationId, message);
      } catch (err) {
        appendInstructionChatMessage("assistant", `Không thể tạo câu trả lời: ${err.message || "Lỗi API"}`);
      } finally {
        button.disabled = false;
        input.disabled = false;
        input.focus();
      }
      return;
    }

    const memoryForm = event.target.closest("#hana-memory-form");
    if (memoryForm) {
      event.preventDefault();
      const values = new FormData(memoryForm);
      try {
        await api("/api/language/memories", { method: "POST", body: { content: String(values.get("content") || ""), category: String(values.get("category") || "general") } });
        memoryForm.reset();
        toast("Đã lưu bộ nhớ dài hạn. Hana sẽ truy xuất khi nội dung liên quan.");
      } catch (err) { toast(err.message || "Không thể lưu bộ nhớ.", true); }
      return;
    }

    const transformerGenerateForm = event.target.closest("#transformer-generate-form");
    if (transformerGenerateForm) {
      event.preventDefault();
      const prompt = $("#transformer-prompt").value.trim();
      if (!prompt) return;
      const button = transformerGenerateForm.querySelector("button[type=submit]");
      const output = $("#transformer-generated");
      button.disabled = true;
      button.textContent = "Transformer đang sinh…";
      try {
        const result = await api("/api/language/transformer/generate", { method: "POST", body: { prompt, max_new_tokens: 48, temperature: 0.8 } });
        output.hidden = false;
        output.textContent = `Model: ${result.model_id}\nArchitecture: ${result.n_layers || 1}-block causal Transformer\n\n${result.generated_text}`;
      } catch (err) {
        toast(err.message || "Transformer generation failed", true);
      } finally {
        button.disabled = false;
        button.textContent = "Chat với Transformer";
      }
      return;
    }

    const languageGenerateForm = event.target.closest("#language-generate-form");
    if (languageGenerateForm) {
      event.preventDefault();
      const prompt = $("#language-prompt").value.trim();
      if (!prompt) return;
      const button = languageGenerateForm.querySelector("button[type=submit]");
      const output = $("#language-generated");
      button.disabled = true;
      button.textContent = "Generating…";
      try {
        const result = await api("/api/language/generate", { method: "POST", body: { prompt, max_new_tokens: 32, temperature: 0.8 } });
        output.hidden = false;
        output.textContent = `Model: ${result.model_id}\n\n${result.generated_text}`;
      } catch (err) {
        toast(err.message || "Generation failed", true);
      } finally {
        button.disabled = false;
        button.textContent = "Generate";
      }
      return;
    }

    const workflowForm = event.target.closest("#workflow-form");
    if (workflowForm) {
      event.preventDefault();
      if (state.workflowBusy) return;
      const values = new FormData(workflowForm);
      const datasetId = String(values.get("dataset_id") || "");
      const workflowRequestId = `ui-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      const dataset = (state.lastData && state.lastData.uploaded_datasets || []).find((item) => item.dataset_id === datasetId);
      if (!dataset) { toast("Dataset không còn tồn tại. Hãy tải lại danh sách.", true); return; }
      const button = $("#workflow-run-btn");
      state.workflowBusy = true;
      button.disabled = true;
      setWorkflowProgress(1, "running", `Đang xác nhận dataset ${dataset.source_filename || dataset.dataset_id} và cấu hình model.`);
      startTrainingStatusPolling();
      let workflowStep = 2;
      try {
        setWorkflowProgress(2, "running", "Đang huấn luyện trên CPU. Không đóng trang hoặc tắt máy chủ trong khi yêu cầu đang chạy.");
        button.textContent = "Bước 2/4 · Đang huấn luyện…";
        const trained = await api("/api/training/run", {
          method: "POST",
          body: {
            dataset_id: datasetId,
            request_id: workflowRequestId,
            model_kind: String(values.get("model_kind")),
            model_name: String(values.get("model_name") || "").trim() || null,
            auto: values.get("auto") === "on",
            ...(values.get("auto") === "on" ? {} : {
              epochs: Number(values.get("epochs")),
              learning_rate: Number(values.get("learning_rate")),
              batch_size: Number(values.get("batch_size")),
              seed: Number(values.get("seed")),
            }),
          },
        });
        state.trainingResult = trained;
        writeSessionJson("hana.trainingResult", trained);
        workflowStep = 3;
        setWorkflowProgress(3, "running", "Đã lưu checkpoint riêng. Đang đánh giá trên tập test độc lập.");
        button.textContent = "Bước 3/4 · Đang đánh giá…";
        const evaluated = await api("/api/evaluation/run", { method: "POST", body: { dataset_id: datasetId, experiment_id: trained.experiment_id } });
        state.trainingResult = { ...trained, evaluation: evaluated };
        writeSessionJson("hana.trainingResult", state.trainingResult);
        setWorkflowProgress(4, "done", `Hoàn thành train và test. Checkpoint: ${trained.checkpoint || "đã lưu trong workspace"}. Báo cáo đã được lưu trong khu vực Training và Evaluation.`);
        toast("Workflow hoàn tất: train + test evaluation.");
      } catch (err) {
        setWorkflowProgress(workflowStep, "error", `Quy trình dừng ở bước ${workflowStep}: ${err.message || "Lỗi không xác định"}. Nếu train đã hoàn tất, kết quả validation vẫn được giữ trong phiên.`);
        toast(err.message || "Workflow failed", true);
      } finally {
        stopTrainingStatusPolling();
        state.workflowBusy = false;
        button.disabled = false;
        button.innerHTML = 'Chạy toàn bộ workflow <span aria-hidden="true">→</span>';
      }
      return;
    }

    const smartForm = event.target.closest("#smart-input-form");
    if (smartForm) {
      event.preventDefault();
      const fileInput = $("#smart-input-files");
      const textInput = $("#smart-input-text");
      const files = Array.from(fileInput.files || []);
      const pasted = textInput.value.trim();
      const button = $("#smart-submit");
      button.disabled = true; button.textContent = "Hana đang kiểm tra…";
      const uploadAsset = async (file, modality) => {
        const params = new URLSearchParams({ filename: file.name, modality });
        const headers = { "content-type": "application/octet-stream" };
        if (state.apiKey) headers["x-api-key"] = state.apiKey;
        const response = await fetch(`/api/data/assets?${params}`, { method: "POST", headers, body: file, cache: "no-store" });
        const raw = await response.text(); let result = null;
        try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
        if (!response.ok) throw new Error(result && result.detail || `Tiếp nhận thất bại (${response.status})`);
        return result;
      };
      try {
        if (files.length) {
          const kind = smartModality(files[0]);
          if (kind === "csv") {
            const file = files[0];
            const trainingRequestId = `ui-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
            if (file.size > 10 * 1024 * 1024) throw new Error("CSV vượt giới hạn 10 MiB.");
            const info = smartCsvInfo(await file.text());
            if (!info.valid) throw new Error(info.reason);
            const params = new URLSearchParams({ filename: file.name, n_features: String(info.n_features), n_classes: String(info.n_classes), val_size: "0.2", test_size: "0.2" });
            const headers = { "content-type": "text/csv" }; if (state.apiKey) headers["x-api-key"] = state.apiKey;
            const response = await fetch(`/api/datasets/upload?${params}`, { method: "POST", headers, body: file, cache: "no-store" });
            const raw = await response.text(); let result = null; try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
            if (!response.ok) throw new Error(result && result.detail || `CSV upload failed (${response.status})`);
            state.uploadedDataset = result; state.trainingResult = null;
            writeSessionJson("hana.uploadedDataset", result); removeSessionValue("hana.trainingResult");
            $("#smart-input-result").hidden = false;
            $("#smart-input-result").innerHTML = `<strong>Dữ liệu đã được chuẩn bị · Hana bắt đầu huấn luyện tự động.</strong><p>${fmtInt(info.rows)} dòng · ${info.n_features} đặc trưng · ${info.n_classes} lớp. Dataset: <code>${esc(result.version || result.dataset_id)}</code>.</p><p>Cấu hình được chọn theo phần cứng; checkpoint đang phục vụ không bị ghi đè.</p>${qualityAssessmentSummary(result.quality_assessment)}${dataRepairSummary(result.data_repair)}`;
            switchView("monitor");
            try {
              let trained;
              for (let attempt = 0; attempt < 2; attempt += 1) {
                try {
                  trained = await api("/api/training/run", { method: "POST", body: { dataset_id: result.dataset_id, request_id: trainingRequestId, auto: true } });
                  break;
                } catch (trainError) {
                  if (attempt === 0 && [429, 503].includes(trainError.status)) {
                    toast("Máy chủ đang bận tạm thời. Hana sẽ thử lại một lần sau 2 giây.");
                    await new Promise((resolve) => setTimeout(resolve, 2000));
                    continue;
                  }
                  throw trainError;
                }
              }
              state.lastAutomationError = null;
              removeSessionValue("hana.lastAutomationError");
              state.trainingResult = { report: trained.report || null, checkpoint: trained.checkpoint || trained.report?.checkpoint || null, evaluation: null };
              writeSessionJson("hana.trainingResult", state.trainingResult);
              toast(`Hana đã hoàn tất huấn luyện dataset ${result.dataset_id}.`);
            } catch (trainError) {
              state.lastAutomationError = { stage: "training_failed", dataset_id: result.dataset_id, message: trainError.message || "Không thể hoàn tất training.", at: new Date().toLocaleString() };
              writeSessionJson("hana.lastAutomationError", state.lastAutomationError);
              toast(`Huấn luyện chưa hoàn tất: ${trainError.message}. Xem nguyên nhân tại trang theo dõi.`, true);
            }
            await loadView("monitor", { silent: true });
          } else {
            for (const file of files) await uploadAsset(file, kind);
            $("#smart-input-result").hidden = false;
            $("#smart-input-result").innerHTML = `<strong>Đã tiếp nhận ${files.length} tệp ${esc(kind)}.</strong><p>Tệp được lưu cục bộ ở trạng thái dữ liệu thô, chưa giải mã/huấn luyện. Có thể xem trong mục Datasets.</p>`;
          }
        } else if (pasted) {
          const isCsv = smartLooksLikeTrainingCsv(pasted);
          if (isCsv) {
            const info = smartCsvInfo(pasted); if (!info.valid) throw new Error(info.reason);
            const file = new File([pasted], "pasted-dataset.csv", { type: "text/csv" });
            const trainingRequestId = `ui-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
            const params = new URLSearchParams({ filename: file.name, n_features: String(info.n_features), n_classes: String(info.n_classes), val_size: "0.2", test_size: "0.2" });
            const headers = { "content-type": "text/csv" }; if (state.apiKey) headers["x-api-key"] = state.apiKey;
            const response = await fetch(`/api/datasets/upload?${params}`, { method: "POST", headers, body: file, cache: "no-store" });
            const raw = await response.text(); let result = null; try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
            if (!response.ok) throw new Error(result && result.detail || `CSV upload failed (${response.status})`);
            state.uploadedDataset = result; writeSessionJson("hana.uploadedDataset", result); removeSessionValue("hana.trainingResult");
            $("#smart-input-result").hidden = false;
            $("#smart-input-result").innerHTML = `<strong>Nội dung CSV đã được chuẩn bị thành công.</strong><p>${info.rows} dòng · ${info.n_features} đặc trưng · ${info.n_classes} lớp.</p>${qualityAssessmentSummary(result.quality_assessment)}${dataRepairSummary(result.data_repair)}`;
            switchView("monitor");
            try {
              let trained;
              for (let attempt = 0; attempt < 2; attempt += 1) {
                try {
                  trained = await api("/api/training/run", { method: "POST", body: { dataset_id: result.dataset_id, request_id: trainingRequestId, auto: true } });
                  break;
                } catch (trainError) {
                  if (attempt === 0 && [429, 503].includes(trainError.status)) {
                    toast("Máy chủ đang bận tạm thời. Hana sẽ thử lại một lần sau 2 giây.");
                    await new Promise((resolve) => setTimeout(resolve, 2000));
                    continue;
                  }
                  throw trainError;
                }
              }
              state.lastAutomationError = null;
              removeSessionValue("hana.lastAutomationError");
              state.trainingResult = { report: trained.report || null, checkpoint: trained.checkpoint || trained.report?.checkpoint || null, evaluation: null };
              writeSessionJson("hana.trainingResult", state.trainingResult);
              toast(`Hana đã hoàn tất huấn luyện dataset ${result.dataset_id}.`);
            } catch (trainError) {
              state.lastAutomationError = { stage: "training_failed", dataset_id: result.dataset_id, message: trainError.message || "Không thể hoàn tất training.", at: new Date().toLocaleString() };
              writeSessionJson("hana.lastAutomationError", state.lastAutomationError);
              toast(`Huấn luyện chưa hoàn tất: ${trainError.message}. Xem nguyên nhân tại trang theo dõi.`, true);
            }
            await loadView("monitor", { silent: true });
          } else {
            const extension = /^\s*[\[{]/.test(pasted) ? "json" : "txt";
            await uploadAsset(new File([pasted], `pasted-content.${extension}`, { type: "text/plain" }), "text");
            $("#smart-input-result").hidden = false;
            $("#smart-input-result").innerHTML = `<strong>Đã tiếp nhận nội dung văn bản.</strong><p>Nội dung được lưu thành dữ liệu thô, chưa được đưa vào huấn luyện.</p>`;
          }
        }
        fileInput.value = ""; textInput.value = ""; smartRefreshPreview();
        toast("Hana đã hoàn tất tiếp nhận dữ liệu.");
      } catch (err) { toast(err.message || "Không thể tiếp nhận dữ liệu.", true); smartSetStatus(err.message || "Có lỗi khi tiếp nhận dữ liệu.", false, true); }
      finally { button.innerHTML = 'Phân tích và tiếp nhận dữ liệu <span aria-hidden="true">→</span>'; smartRefreshPreview(); }
      return;
    }

    const assetForm = event.target.closest("#asset-upload-form");
    if (assetForm) {
      event.preventDefault();
      const modality = assetForm.querySelector('[name="modality"]').value;
      const files = Array.from(assetForm.querySelector('[name="files"]').files || []);
      if (!files.length) { toast("Choose at least one file.", true); return; }
      const button = assetForm.querySelector("button[type=submit]");
      button.disabled = true;
      let stored = 0;
      try {
        for (const file of files) {
          if (!file.size || file.size > 100 * 1024 * 1024) throw new Error(`${file.name}: empty or larger than 100 MiB`);
          const params = new URLSearchParams({ filename: file.name, modality });
          const headers = { "content-type": "application/octet-stream" };
          if (state.apiKey) headers["x-api-key"] = state.apiKey;
          const response = await fetch(`/api/data/assets?${params}`, { method: "POST", headers, body: file, cache: "no-store" });
          const raw = await response.text();
          let result = null; try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
          if (!response.ok) throw new Error(result && result.detail || `${file.name}: upload failed (${response.status})`);
          stored += 1;
        }
        toast(`${stored} raw file(s) stored. They are not training-ready yet.`);
        await loadView("input", { silent: true });
      } catch (err) { toast(err.message || "Asset upload failed", true); }
      finally { button.disabled = false; }
      return;
    }

    const builderForm = event.target.closest("#model-builder-form");
    if (builderForm) {
      event.preventDefault();
      const f = new FormData(builderForm);
      const body = Object.fromEntries(["name","model_kind","n_features","n_classes","epochs","learning_rate","batch_size","seed"].map((key) => [key, key === "name" || key === "model_kind" ? f.get(key) : Number(f.get(key))]));
      const button = builderForm.querySelector("button[type=submit]"); button.disabled = true;
      try {
        const result = await api("/api/model-specs", { method: "POST", body });
        toast(`Saved configuration ${result.spec.name}. Existing models were not changed.`);
        await loadView("builder", { silent: true });
      } catch (err) { toast(err.message || "Could not save model configuration", true); }
      finally { button.disabled = false; }
      return;
    }

    const inferenceForm = event.target.closest("#inference-form");
    if (inferenceForm) {
      event.preventDefault();
      const values = inferenceForm.querySelector('[name="features"]').value.split(",").map((v) => Number(v.trim()));
      if (!values.length || values.some((v) => !Number.isFinite(v))) { toast("Enter finite numeric features separated by commas.", true); return; }
      const button = inferenceForm.querySelector("button[type=submit]"); button.disabled = true;
      try {
        const result = await api("/predict", { method: "POST", body: { features: [values] } });
        const output = $("#inference-result"); output.hidden = false; output.textContent = JSON.stringify(result, null, 2);
      } catch (err) { toast(err.message || "Prediction failed", true); }
      finally { button.disabled = false; }
      return;
    }

    const uploadForm = event.target.closest("#dataset-upload-form");
    if (uploadForm) {
      event.preventDefault();
      const file = uploadForm.querySelector("#dataset-file").files[0];
      if (!file) { toast("Choose a CSV file first.", true); return; }
      if (file.size > 10 * 1024 * 1024) { toast("CSV exceeds the 10 MB upload limit.", true); return; }
      const values = new FormData(uploadForm);
      const params = new URLSearchParams({
        filename: file.name,
        n_features: values.get("n_features"),
        n_classes: values.get("n_classes"),
        val_size: values.get("val_size"),
        test_size: values.get("test_size"),
      });
      const button = uploadForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Uploading & preparing…";
      try {
        const headers = { "content-type": "text/csv" };
        if (state.apiKey) headers["x-api-key"] = state.apiKey;
        const response = await fetch(`/api/datasets/upload?${params.toString()}`, {
          method: "POST", headers, body: file, cache: "no-store",
        });
        const responseText = await response.text();
        let result = null;
        try { result = responseText ? JSON.parse(responseText) : null; } catch (_) { result = null; }
        if (!response.ok) throw new Error(result && result.detail ? result.detail : `Upload failed (${response.status})`);
        state.uploadedDataset = result;
        state.trainingResult = null;
        writeSessionJson("hana.uploadedDataset", result);
        removeSessionValue("hana.trainingResult");
        toast("Dataset uploaded, validated and prepared.");
        await loadView("input", { silent: true });
      } catch (err) {
        toast(err.message || "Dataset upload failed.", true);
      } finally {
        button.disabled = false;
        button.querySelector("span").textContent = "Upload & prepare dataset";
      }
      return;
    }

    const trainForm = event.target.closest("#dataset-train-form");
    if (trainForm) {
      event.preventDefault();
      if (!state.uploadedDataset || !state.uploadedDataset.dataset_id) {
        toast("Upload and prepare a dataset first.", true);
        return;
      }
      const button = trainForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Training…";
      state.trainingBusy = true;
      startTrainingStatusPolling();
      try {
        const auto = trainForm.querySelector('input[name="auto"]').checked;
        const result = await api("/api/training/run", {
          method: "POST",
          body: {
            dataset_id: state.uploadedDataset.dataset_id,
            model_kind: trainForm.querySelector("#dataset-model").value,
            model_name: trainForm.querySelector("#dataset-model-name").value.trim() || null,
            auto,
            ...(!auto ? {
              epochs: Number(trainForm.querySelector('[name="epochs"]').value),
              learning_rate: Number(trainForm.querySelector('[name="learning_rate"]').value),
              batch_size: Number(trainForm.querySelector('[name="batch_size"]').value),
              seed: Number(trainForm.querySelector('[name="seed"]').value),
            } : {}),
          },
        });
        state.trainingResult = result;
        writeSessionJson("hana.trainingResult", result);
        toast("Training completed. Review the validation metrics below.");
        await loadView("training", { silent: true });
      } catch (err) {
        toast(err.message || "Training failed.", true);
      } finally {
        state.trainingBusy = false;
        stopTrainingStatusPolling();
        button.disabled = false;
        button.querySelector("span").textContent = "Start training";
      }
      return;
    }

    const form = event.target.closest("#register-form");
    if (!form) return;
    event.preventDefault();
    const nameInput = form.querySelector("#register-name");
    const datasetInput = form.querySelector("#register-dataset");
    const name = (nameInput.value || "").trim();
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(name)) {
      toast("Model name must be 1–64 letters, digits, '-' or '_'.", true);
      nameInput.focus();
      return;
    }
    const t = datasetInput.value.trim();
    const btn = form.querySelector("button[type=submit]");
    btn.disabled = true;
    const body = { name, serve: true };
    if (t) body.dataset_version = t;
    await mutate("/models", body, (res) =>
      `Registered ${name} v${res && res.registered ? res.registered.version : "?"} · now serving`);
    btn.disabled = false;
    form.reset();
  });

  refreshBtn.addEventListener("click", () => loadView(state.view));

  keyInput.addEventListener("change", () => {
    const value = keyInput.value.trim();
    state.apiKey = value;
    if (value) sessionStorage.setItem("hana.apiKey", value);
    else sessionStorage.removeItem("hana.apiKey");
    loadView(state.view);
  });

  window.addEventListener("hashchange", () => {
    const view = location.hash.replace(/^#/, "");
    if (VIEW_META[view] && view !== state.view) switchView(view);
  });

  // Boot
  keyInput.value = state.apiKey;
  const initial = location.hash.replace(/^#/, "");
  const startView = PRIMARY_VIEWS.has(initial) ? initial : "input";
  if (location.hash !== `#${startView}`) history.replaceState(null, "", `#${startView}`);
  state.view = startView;
  const meta = VIEW_META[startView];
  titleEl.textContent = meta.title;
  crumbEl.textContent = meta.crumb;
  document.title = `${meta.title} · Hana Model Studio`;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    const active = btn.dataset.view === startView;
    btn.classList.toggle("is-active", active);
    if (active) btn.setAttribute("aria-current", "page");
  });
  if (startView === "monitor") {
    state.monitorPollTimer = setInterval(() => {
      if (!document.hidden && !refreshBtn.disabled) loadView("monitor", { silent: true });
    }, MONITOR_REFRESH_MS);
  }
  loadView(startView);
})();
