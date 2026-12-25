/* Hana Model Studio — vanilla JS dashboard for the local Axum API. */
(() => {
  "use strict";

  const VIEW_META = {
    overview: { title: "Overview", crumb: "hana / overview", hint: "Serving state, dataset health and the latest run at a glance." },
    input: { title: "Data Input", crumb: "hana / data input", hint: "Import supported local data and prepare labelled tabular datasets for training." },
    builder: { title: "Model Builder", crumb: "hana / model builder", hint: "Reuse an existing model family or save a new training configuration." },
    datasets: { title: "Datasets", crumb: "hana / datasets", hint: "Processed splits, quality report and version history." },
    models: { title: "Models", crumb: "hana / models", hint: "Served checkpoint and versioned models in the registry." },
    training: { title: "Training", crumb: "hana / training", hint: "Validation history, early stopping and tuning trials." },
    language: { title: "Language Model Lab", crumb: "hana / model lab / language model", hint: "Huấn luyện mô hình ngôn ngữ do Hana tự khởi tạo trọng số, không nạp model bên ngoài." },
    evaluation: { title: "Evaluation", crumb: "hana / evaluation", hint: "Held-out test metrics, confusion matrix and comparisons." },
    experiments: { title: "Experiments", crumb: "hana / experiments", hint: "Every JSON report under reports/metrics." },
    inference: { title: "Local Inference", crumb: "hana / local inference", hint: "Run predictions locally with a saved checkpoint; no AI provider API key is used." },
    workflow: { title: "Automation Workflow", crumb: "hana / model lab / automation", hint: "Run data-to-model steps in one guided workflow." },
    chat: { title: "Hana Results Chat", crumb: "hana / model ops / results chat", hint: "Tra cứu báo cáo ML; mô hình ngôn ngữ tự huấn luyện đang được xây dựng riêng." },
  };
  const SERIES_COLORS = ["#b8412a", "#2a6c66", "#996d14", "#38607d", "#6d4a7a"];
  const REFRESH_MS = 15000;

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
    view: "overview",
    apiKey: sessionStorage.getItem("hana.apiKey") || "",
    autoRefresh: false,
    selectedExperiment: null,
    selectedExperiments: [],
    experimentDetail: null,
    uploadedDataset: readSessionJson("hana.uploadedDataset"),
    trainingResult: readSessionJson("hana.trainingResult"),
    chatMessages: readSessionJson("hana.chatMessages") || [],
    workflowBusy: false,
    trainingBusy: false,
    trainingPollTimer: null,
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

  // ------------------------------------------------------------------
  // API client
  // ------------------------------------------------------------------
  async function api(path, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    if (state.apiKey) headers["x-api-key"] = state.apiKey;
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
      const detail = data && (data.detail || data.message) ? (data.detail || data.message) : `Request failed with status ${res.status}`;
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

  function appendChatMessage(role, content, kind = "text", data = null) {
    const message = { id: `${Date.now()}-${Math.random().toString(16).slice(2)}`, role, content, kind, data, created_at: new Date().toISOString() };
    state.chatMessages = [...state.chatMessages, message].slice(-80);
    writeSessionJson("hana.chatMessages", state.chatMessages);
    if (state.view === "chat") {
      const feed = $("#chat-feed");
      if (feed) {
        feed.insertAdjacentHTML("beforeend", renderChatMessage(message));
        feed.scrollTop = feed.scrollHeight;
      }
    }
    return message;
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

  function renderChatMessage(message) {
    const role = message.role === "user" ? "user" : "assistant";
    let extra = "";
    if (message.kind === "training" && message.data) {
      const report = message.data.report || {};
      extra = `<div class="chat-metrics"><div><span>Model</span><strong>${esc(modelName(report.model_type))}</strong></div><div><span>Best epoch</span><strong>${esc(report.best_epoch ?? "—")} / ${esc(report.epochs_run ?? "—")}</strong></div><div><span>Validation loss</span><strong>${fmtLoss(report.val_loss)}</strong></div><div><span>Validation accuracy</span><strong>${fmtPct(report.val_accuracy)}</strong></div></div><p class="chat-detail">Checkpoint: <code>${esc(message.data.checkpoint || "—")}</code></p>${message.data.registered ? `<p class="chat-detail">Registry: ${esc(message.data.registered.name)} v${esc(message.data.registered.version)}</p>` : ""}`;
    } else if (message.kind === "evaluation" && message.data) {
      const report = message.data.report || {};
      extra = `<div class="chat-metrics"><div><span>Test accuracy</span><strong>${fmtPct(report.accuracy)}</strong></div><div><span>Macro F1</span><strong>${fmtPct(message.data.macro_f1)}</strong></div><div><span>ROC-AUC</span><strong>${fmtFloat(report.roc_auc_macro, 4)}</strong></div><div><span>Test samples</span><strong>${fmtInt(report.n_samples)}</strong></div></div><p class="chat-detail">Confusion matrix · actual × predicted</p>${confusionMatrixHtml(report.confusion_matrix || [], Object.keys(report.per_class || {}).sort((a,b)=>Number(a)-Number(b)))}`;
    } else if (message.kind === "error") {
      extra = `<p class="chat-error-detail">${esc(message.data || "")}</p>`;
    }
    const assistantName = "Hana · Results Assistant";
    return `<article class="chat-message is-${role}"><div class="chat-avatar">${role === "user" ? "Bạn" : "H"}</div><div class="chat-bubble"><div class="chat-message-head"><strong>${role === "user" ? "Bạn" : assistantName}</strong><time>${esc(new Date(message.created_at).toLocaleTimeString())}</time></div><p>${esc(message.content)}</p>${extra}</div></article>`;
  }

  function renderChat(data) {
    const messages = state.chatMessages.length ? state.chatMessages : [{ id: "welcome", role: "assistant", content: "Xin chào! Đây là khu vực tra cứu báo cáo huấn luyện và đánh giá ML hiện có. Bộ não ngôn ngữ tự xây dựng của Hana chưa hoàn thành; không có mô hình bên ngoài đứng sau câu trả lời tại đây.", created_at: new Date().toISOString() }];
    return `<section class="chat-shell">
      <div class="chat-topline"><div><span class="smart-input-kicker">HANA · MODEL REPORTS</span><h2>Trao đổi với kết quả mô hình</h2><p>Tra cứu các báo cáo huấn luyện/đánh giá đã lưu. Đây chưa phải chatbot LLM; Hana đang phát triển mô hình ngôn ngữ riêng từ trọng số khởi tạo mới.</p></div><div class="chat-top-actions"><span class="tag tag-warn">No external LLM</span><button class="btn btn-small btn-ghost" type="button" data-action="clear-chat">Xóa hội thoại</button></div></div>
      <div class="chat-feed" id="chat-feed" role="log" aria-live="polite">${messages.map(renderChatMessage).join("")}</div>
      <div class="chat-suggestions"><button type="button" class="chat-chip" data-chat-prompt="Tóm tắt lần huấn luyện gần nhất">Tóm tắt lần train gần nhất</button><button type="button" class="chat-chip" data-chat-prompt="Đánh giá chất lượng trên tập test">Đánh giá trên tập test</button><button type="button" class="chat-chip" data-chat-prompt="Giải thích các chỉ số và confusion matrix">Giải thích các chỉ số</button><button type="button" class="chat-chip" data-chat-prompt="Kiểm tra dấu hiệu overfitting từ lịch sử loss">Kiểm tra overfitting</button></div>
      <form class="chat-composer" id="results-chat-form"><textarea id="results-chat-input" rows="2" maxlength="1000" placeholder="Hỏi về accuracy, loss, F1, checkpoint, dataset…"></textarea><button class="btn btn-primary" type="submit">Gửi <span aria-hidden="true">↑</span></button></form>
      <p class="chat-footnote">Các câu trả lời ở đây được tạo bằng quy tắc tra cứu báo cáo, không phải mô hình ngôn ngữ. Muốn hội thoại tự do cần huấn luyện và tích hợp model ngôn ngữ riêng của Hana.</p>
    </section>`;
  }

  function answerFromLatestReports(question) {
    const training = state.trainingResult && state.trainingResult.report;
    const evaluation = state.trainingResult && state.trainingResult.evaluation && state.trainingResult.evaluation.report;
    const q = question.toLowerCase();
    if (!training && !evaluation) return "Hiện chưa có kết quả huấn luyện trong phiên làm việc này. Hãy chọn dataset và chạy Automation Workflow để Hana có dữ liệu trả lời.";
    if (/checkpoint|lưu|đường dẫn/.test(q)) return `Checkpoint gần nhất: ${state.trainingResult.checkpoint || "chưa có đường dẫn trong phiên"}. Model chưa tự động được kích hoạt để serving; checkpoint mặc định được giữ nguyên.`;
    if (/overfit|quá khớp|generaliz/.test(q)) {
      const history = Array.isArray(training && training.history) ? training.history : [];
      if (history.length < 2) return "Chưa đủ ít nhất hai mốc loss train/validation để nhận xét xu hướng overfitting. Hãy xem thêm lịch sử epoch trong Training Studio.";
      const first = history[0], last = history[history.length - 1];
      const trainDelta = Number(last.train_loss) - Number(first.train_loss);
      const valDelta = Number(last.val_loss) - Number(first.val_loss);
      if (![trainDelta, valDelta].every(Number.isFinite)) return "Lịch sử train hiện thiếu giá trị loss hợp lệ để phân tích.";
      if (trainDelta < 0 && valDelta > 0) return `Có dấu hiệu cần kiểm tra overfitting: train loss giảm (${fmtLoss(first.train_loss)} → ${fmtLoss(last.train_loss)}) trong khi validation loss tăng (${fmtLoss(first.val_loss)} → ${fmtLoss(last.val_loss)}). Đây là cảnh báo xu hướng, không phải kết luận chỉ từ hai điểm đầu-cuối.`;
      return `Chưa thấy mẫu hình train loss giảm đồng thời validation loss tăng khi so sánh đầu/cuối lịch sử (train: ${fmtLoss(first.train_loss)} → ${fmtLoss(last.train_loss)}; validation: ${fmtLoss(first.val_loss)} → ${fmtLoss(last.val_loss)}). Nên xem toàn bộ đường cong để kết luận chắc hơn.`;
    }
    if (/test|đánh giá|f1|auc|confusion|ma trận|precision|recall/.test(q)) {
      if (!evaluation) return "Chưa có báo cáo test cho lần chạy này. Hãy chạy bước Evaluation trong Automation Workflow.";
      const r = evaluation.report;
      return `Kết quả tập test: accuracy ${fmtPct(r.accuracy)}, macro-F1 ${fmtPct(evaluation.macro_f1)}, ROC-AUC ${fmtFloat(r.roc_auc_macro,4)}, PR-AUC ${fmtFloat(r.pr_auc_macro,4)} trên ${fmtInt(r.n_samples)} mẫu. Đây là kết quả test, tách biệt với validation.`;
    }
    if (/loss|accuracy|epoch|huấn luyện|train|tóm tắt|kết quả/.test(q)) {
      if (!training) return "Chưa có báo cáo train trong phiên này.";
      return `Lần huấn luyện gần nhất dùng ${modelName(training.model_type)}, đạt validation accuracy ${fmtPct(training.val_accuracy)} và validation loss ${fmtLoss(training.val_loss)} tại epoch tốt nhất ${training.best_epoch}/${training.epochs_run}. ${training.early_stopped ? "Huấn luyện dừng sớm theo cấu hình." : "Huấn luyện hoàn tất theo lịch chạy."}`;
    }
    return "Tôi có thể tra cứu tóm tắt train, validation loss/accuracy, kết quả test (accuracy, macro-F1, ROC-AUC, PR-AUC), confusion matrix và đường dẫn checkpoint. Hãy hỏi một trong các nội dung đó.";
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
    return `<section class="language-lab">
      <div class="section-intro"><span class="smart-input-kicker">HANA · TRAIN FROM RANDOM INITIALIZATION</span><h2>Mô hình ngôn ngữ tự xây dựng</h2><p>Huấn luyện trọng số mới trực tiếp bằng Rust. Không tải Qwen, GPT hay mô hình có sẵn.</p></div>
      <div class="notice notice-warn"><strong>Phân biệt rõ hai mô hình:</strong> Bigram là baseline, chỉ nhìn token ngay trước. Transformer bên dưới là decoder một block, có causal multi-head self-attention, embedding vị trí, LayerNorm và FFN; trọng số khởi tạo ngẫu nhiên và được cập nhật bằng backprop + AdamW. Cả hai đều dùng validation theo tài liệu. Transformer hiện vẫn là mô hình thử nghiệm nhỏ, tokenizer còn tách theo khoảng trắng, chưa phải LLM quy mô lớn và chưa có năng lực suy luận tổng quát như ChatGPT.</div>
      <div class="grid grid-2 language-grid">
        <section class="panel"><div class="panel-head"><h3>1. Dữ liệu huấn luyện</h3><span class="tag tag-neutral">UTF-8 text</span></div>
          <form id="language-train-form" class="stack-form">
            <label class="field"><span>Corpus văn bản tiếng Việt / tiếng Anh</span><textarea id="language-corpus" rows="12" maxlength="1500000" placeholder="Dán nội dung tài liệu ở đây. Ngăn cách các tài liệu bằng một dòng trống. Ví dụ: Hana là hệ thống học máy..." required></textarea><small>Cần ít nhất 2 tài liệu không rỗng. Mỗi đoạn cách nhau bằng một dòng trống; Hana giữ riêng một phần tài liệu để validation.</small></label>
            <div class="form-grid form-grid-2">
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
          <div class="form-grid form-grid-2">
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
        ${latestTransformer && latestTransformer.available ? `<div class="section-label" style="margin-top:18px">Transformer checkpoint mới nhất</div><dl class="def-grid"><div><dt>Model ID</dt><dd>${esc(latestTransformer.model_id)}</dd></div><div><dt>Parameters</dt><dd>${fmtInt(transformerReport && transformerReport.parameter_count)}</dd></div><div><dt>d_model / heads / blocks</dt><dd>${esc(transformerReport && transformerReport.d_model)} / ${esc(transformerReport && transformerReport.n_heads)} / ${esc(transformerReport && (transformerReport.n_layers ?? 1))}</dd></div><div><dt>Context length</dt><dd>${fmtInt(transformerReport && transformerReport.max_seq_len)}</dd></div><div><dt>Train examples</dt><dd>${fmtInt(transformerReport && transformerReport.training_examples)}</dd></div><div><dt>Validation examples</dt><dd>${fmtInt(transformerReport && transformerReport.validation_examples)}</dd></div><div><dt>Final train loss</dt><dd>${fmtFloat(transformerHistory.length ? transformerHistory[transformerHistory.length - 1].train_loss : null, 5)}</dd></div><div><dt>Final validation loss</dt><dd>${fmtFloat(transformerHistory.length ? transformerHistory[transformerHistory.length - 1].validation_loss : null, 5)}</dd></div><div><dt>Validation perplexity</dt><dd>${fmtFloat(transformerHistory.length ? transformerHistory[transformerHistory.length - 1].validation_perplexity : null, 3)}</dd></div></dl><p class="chat-detail">Checkpoint: <code>${esc(latestTransformer.checkpoint)}</code></p>${table([{label:"Epoch"},{label:"Train loss",num:true},{label:"Validation loss",num:true},{label:"Validation ppl",num:true}], transformerHistoryRows)}` : emptyState("Chưa có Transformer checkpoint", "Sau khi huấn luyện, model và trạng thái AdamW được lưu tách riêng trong models/language/transformer/.")}
      </section>
      <section class="panel language-generate" style="margin-top:18px"><div class="panel-head"><h3>5. Chat thử với Transformer riêng của Hana</h3><span class="tag ${latestTransformer && latestTransformer.available ? "tag-good" : "tag-warn"}">${latestTransformer && latestTransformer.available ? "Checkpoint sẵn sàng" : "Chưa train Transformer"}</span></div>
        <form id="transformer-generate-form" class="chat-composer"><textarea id="transformer-prompt" rows="2" maxlength="4000" placeholder="Nhập prompt để Transformer tự sinh phần tiếp theo…" required></textarea><button class="btn btn-primary" type="submit" ${latestTransformer && latestTransformer.available ? "" : "disabled"}>Chat với Transformer</button></form>
        <pre id="transformer-generated" class="json-view" hidden></pre>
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
      <div class="smart-input-heading"><span class="smart-input-kicker">HANA · SMART DATA INTAKE</span><h2 id="smart-input-title">Đưa dữ liệu của bạn vào Hana</h2><p>Một nơi tiếp nhận cho tệp dữ liệu hoặc nội dung bạn dán trực tiếp. Hana tự kiểm tra định dạng và gợi ý cách tiếp nhận.</p></div>
      <form id="smart-input-form" class="smart-input-card" autocomplete="off">
        <input id="smart-input-files" name="files" type="file" multiple hidden accept=".csv,.png,.jpg,.jpeg,.webp,.bmp,.gif,.tif,.tiff,.txt,.md,.json,.jsonl,.wav,.mp3,.flac,.ogg,.m4a,.mp4,.mov,.mkv,.webm,.avi">
        <div class="smart-dropzone" id="smart-dropzone" role="button" tabindex="0" aria-label="Chọn hoặc kéo thả dữ liệu vào đây">
          <div class="smart-drop-icon" aria-hidden="true">＋</div><strong>Kéo thả dữ liệu vào đây</strong><span>hoặc <button class="smart-browse" type="button" id="smart-browse">chọn tệp từ thiết bị</button></span>
          <small>CSV · hình ảnh · văn bản · âm thanh · video · tối đa 100 MiB mỗi tệp</small>
        </div>
        <div class="smart-divider"><span>HOẶC DÁN NỘI DUNG</span></div>
        <label class="smart-paste-label" for="smart-input-text">Dán văn bản hoặc dữ liệu CSV</label>
        <textarea id="smart-input-text" name="content" rows="6" placeholder="Dán nội dung văn bản, JSON hoặc dữ liệu CSV tại đây…"></textarea>
        <div class="smart-input-footer"><div id="smart-detection" class="smart-detection" aria-live="polite">Chưa có dữ liệu · Hana đang chờ đầu vào</div><button class="btn btn-primary smart-submit" type="submit" id="smart-submit" disabled>Phân tích và tiếp nhận dữ liệu <span aria-hidden="true">→</span></button></div>
        <p class="smart-privacy-note">Dữ liệu được gửi đến máy chủ Hana đang chạy trên máy của bạn. Tệp đa phương thức hiện được lưu ở trạng thái chờ xử lý; chỉ CSV có nhãn đúng cấu trúc mới đi vào luồng chuẩn bị dữ liệu huấn luyện.</p>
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
        <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100000" value="100"></label>
        <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.000001" max="10" step="any" value="0.2"></label>
        <label class="field"><span>Batch size</span><input name="batch_size" type="number" min="1" max="1000000" value="64"></label>
        <label class="field"><span>Random seed</span><input name="seed" type="number" min="0" value="42"></label>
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
          <label class="field"><span>Epochs</span><input name="epochs" type="number" min="1" max="100000" value="100" required></label>
          <label class="field"><span>Learning rate</span><input name="learning_rate" type="number" min="0.000001" max="10" step="any" value="0.2" required></label>
          <label class="field"><span>Batch size</span><input name="batch_size" type="number" min="1" max="1000000" value="64" required></label>
          <label class="field"><span>Random seed</span><input name="seed" type="number" min="0" value="42" required></label>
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
      case "datasets":
        return Promise.all([api("/api/datasets"), api("/api/data/assets")]).then(([datasets, assets]) => ({...datasets, assets}));
      case "models":
        return api("/api/models");
      case "training":
        return api("/api/training");
      case "language":
        return api("/api/language");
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
        const [training, evaluation, experiments] = await Promise.all([
          api("/api/training"), api("/api/evaluation"), api("/api/experiments"),
        ]);
        return { training, evaluation, experiments };
      }
      default:
        throw new Error(`Unknown view: ${view}`);
    }
  }

  function setBusy(busy) {
    refreshBtn.classList.toggle("is-busy", busy);
    refreshBtn.disabled = busy;
    const label = refreshBtn.querySelector("span");
    if (label) label.textContent = busy ? "Refreshing…" : "Refresh";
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

  function renderCurrent(data) {
    switch (state.view) {
      case "overview": return renderOverview(data);
      case "input": return renderInputData(data);
      case "builder": return renderBuilder(data);
      case "datasets": return renderDatasets(data);
      case "models": return renderModels(data);
      case "training": return renderTraining(data);
      case "language": return renderLanguageLab(data);
      case "evaluation": return renderEvaluation(data);
      case "experiments": return renderExperiments(data, state.experimentDetail);
      case "inference": return renderInference(data);
      case "workflow": return renderWorkflow(data);
      case "chat": return renderChat(data);
      default: return "";
    }
  }

  async function loadView(view, { silent = false } = {}) {
    const seq = ++state.loadSeq;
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

    const promptButton = event.target.closest("[data-chat-prompt]");
    if (promptButton) {
      const input = $("#results-chat-input");
      if (input) {
        input.value = promptButton.dataset.chatPrompt;
        $("#results-chat-form")?.requestSubmit();
      }
      return;
    }

    const actionEl = event.target.closest("[data-action]");
    if (!actionEl) return;
    const action = actionEl.dataset.action;

    if (action === "retry") {
      loadView(state.view);
    } else if (action === "refresh") {
      loadView(state.view);
    } else if (action === "clear-chat") {
      state.chatMessages = [];
      removeSessionValue("hana.chatMessages");
      mainEl.innerHTML = renderChat(state.lastData || {});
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
    const languageTrainForm = event.target.closest("#language-train-form");
    if (languageTrainForm) {
      event.preventDefault();
      const corpus = $("#language-corpus").value.trim();
      if (!corpus) { toast("Hãy nhập corpus văn bản trước khi huấn luyện.", true); return; }
      const values = new FormData(languageTrainForm);
      const documents = corpus.split(/\n\s*\n/).map((text) => text.trim()).filter(Boolean);
      if (documents.length < 2) { toast("Cần ít nhất 2 tài liệu; hãy ngăn cách chúng bằng một dòng trống để Hana giữ riêng validation.", true); return; }
      const button = languageTrainForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Đang khởi tạo trọng số và học…";
      try {
        const result = await api("/api/language/train", { method: "POST", body: {
          documents,
          epochs: Number(values.get("epochs")),
          learning_rate: Number(values.get("learning_rate")),
          hidden_size: Number(values.get("hidden_size")),
          max_vocab: Number(values.get("max_vocab")),
          seed: Number(values.get("seed")),
        } });
        const first = result.report.history[0]?.mean_loss;
        const last = result.report.history[result.report.history.length - 1]?.mean_loss;
        const validation = result.report.history[result.report.history.length - 1]?.validation_loss;
        toast(`Đã huấn luyện ${result.model_id}. Train loss ${fmtFloat(first, 4)} → ${fmtFloat(last, 4)} · validation loss ${fmtFloat(validation, 4)}.`);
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
      const body = Object.fromEntries(["epochs", "learning_rate", "d_model", "n_heads", "n_layers", "max_seq_len", "ff_hidden_size", "max_vocab", "seed"].map((key) => [key, Number(values.get(key))]));
      if (body.d_model % body.n_heads !== 0) { toast("d_model phải chia hết cho số attention heads.", true); return; }
      const button = transformerTrainForm.querySelector("button[type=submit]");
      button.disabled = true;
      button.querySelector("span").textContent = "Đang train Transformer · backprop + AdamW…";
      try {
        const result = await api("/api/language/transformer/train", { method: "POST", body: { ...body, documents } });
        const last = result.report.history[result.report.history.length - 1];
        toast(`Đã train Transformer ${result.model_id}. Validation loss: ${fmtFloat(last?.validation_loss, 4)} · ${fmtInt(result.report.parameter_count)} tham số.`);
        await loadView("language");
      } catch (err) {
        toast(err.message || "Transformer training failed", true);
      } finally {
        button.disabled = false;
        button.querySelector("span").textContent = "Khởi tạo Transformer và huấn luyện";
      }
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

    const chatForm = event.target.closest("#results-chat-form");
    if (chatForm) {
      event.preventDefault();
      const input = $("#results-chat-input");
      const question = input.value.trim();
      if (!question) return;
      appendChatMessage("user", question);
      input.value = "";
      appendChatMessage("assistant", answerFromLatestReports(question));
      return;
    }

    const workflowForm = event.target.closest("#workflow-form");
    if (workflowForm) {
      event.preventDefault();
      if (state.workflowBusy) return;
      const values = new FormData(workflowForm);
      const datasetId = String(values.get("dataset_id") || "");
      const dataset = (state.lastData && state.lastData.uploaded_datasets || []).find((item) => item.dataset_id === datasetId);
      if (!dataset) { toast("Dataset không còn tồn tại. Hãy tải lại danh sách.", true); return; }
      const button = $("#workflow-run-btn");
      state.workflowBusy = true;
      button.disabled = true;
      setWorkflowProgress(1, "running", `Đang xác nhận dataset ${dataset.source_filename || dataset.dataset_id} và cấu hình model.`);
      startTrainingStatusPolling();
      appendChatMessage("user", `Chạy workflow cho ${dataset.source_filename || dataset.dataset_id} với ${values.get("model_kind")}.`);
      appendChatMessage("assistant", `Đã xác nhận dataset ${dataset.dataset_id} · ${dataset.n_rows_used} dòng · ${dataset.n_features} đặc trưng · ${dataset.n_classes} lớp. Hana bắt đầu huấn luyện cục bộ. API hiện trả kết quả khi hoàn tất, chưa stream tiến độ từng epoch.`);
      let workflowStep = 2;
      try {
        setWorkflowProgress(2, "running", "Đang huấn luyện trên CPU. Không đóng trang hoặc tắt máy chủ trong khi yêu cầu đang chạy.");
        button.textContent = "Bước 2/4 · Đang huấn luyện…";
        const trained = await api("/api/training/run", {
          method: "POST",
          body: {
            dataset_id: datasetId,
            model_kind: String(values.get("model_kind")),
            model_name: String(values.get("model_name") || "").trim() || null,
            epochs: Number(values.get("epochs")),
            learning_rate: Number(values.get("learning_rate")),
            batch_size: Number(values.get("batch_size")),
            seed: Number(values.get("seed")),
          },
        });
        state.trainingResult = trained;
        writeSessionJson("hana.trainingResult", trained);
        appendChatMessage("assistant", "Huấn luyện đã hoàn tất. Đây là các chỉ số validation và checkpoint vừa tạo.", "training", trained);
        workflowStep = 3;
        setWorkflowProgress(3, "running", "Đã lưu checkpoint riêng. Đang đánh giá trên tập test độc lập.");
        button.textContent = "Bước 3/4 · Đang đánh giá…";
        const evaluated = await api("/api/evaluation/run", { method: "POST", body: { dataset_id: datasetId, experiment_id: trained.experiment_id } });
        state.trainingResult = { ...trained, evaluation: evaluated };
        writeSessionJson("hana.trainingResult", state.trainingResult);
        appendChatMessage("assistant", "Đánh giá trên tập test đã hoàn tất. Các chỉ số dưới đây đến từ split test được giữ riêng, không phải validation.", "evaluation", evaluated);
        appendChatMessage("assistant", "Workflow hoàn tất. Mở Hana Results Chat để hỏi về accuracy, macro-F1, ROC-AUC, confusion matrix hoặc checkpoint.");
        setWorkflowProgress(4, "done", `Hoàn thành train và test. Checkpoint: ${trained.checkpoint || "đã lưu trong workspace"}. Báo cáo đã được chuyển vào Hana Results Chat.`);
        toast("Workflow hoàn tất: train + test evaluation.");
        switchView("chat");
      } catch (err) {
        setWorkflowProgress(workflowStep, "error", `Quy trình dừng ở bước ${workflowStep}: ${err.message || "Lỗi không xác định"}. Nếu train đã hoàn tất, kết quả validation vẫn được giữ trong phiên.`);
        appendChatMessage("assistant", `Workflow dừng do lỗi: ${err.message || "Không xác định"}`, "error", err.message || "");
        toast(err.message || "Workflow failed", true);
        switchView("chat");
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
            $("#smart-input-result").innerHTML = `<strong>CSV đã được kiểm tra và chuẩn bị thành công.</strong><p>${fmtInt(info.rows)} dòng · ${info.n_features} đặc trưng · ${info.n_classes} lớp. Dataset mới: <code>${esc(result.version || result.dataset_id)}</code>.</p><p>Mở mục Datasets để xem chi tiết. Tệp gốc và checkpoint cũ không bị ghi đè.</p>`;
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
            const params = new URLSearchParams({ filename: file.name, n_features: String(info.n_features), n_classes: String(info.n_classes), val_size: "0.2", test_size: "0.2" });
            const headers = { "content-type": "text/csv" }; if (state.apiKey) headers["x-api-key"] = state.apiKey;
            const response = await fetch(`/api/datasets/upload?${params}`, { method: "POST", headers, body: file, cache: "no-store" });
            const raw = await response.text(); let result = null; try { result = raw ? JSON.parse(raw) : null; } catch (_) {}
            if (!response.ok) throw new Error(result && result.detail || `CSV upload failed (${response.status})`);
            state.uploadedDataset = result; writeSessionJson("hana.uploadedDataset", result); removeSessionValue("hana.trainingResult");
            $("#smart-input-result").hidden = false;
            $("#smart-input-result").innerHTML = `<strong>Nội dung CSV đã được chuẩn bị thành công.</strong><p>${info.rows} dòng · ${info.n_features} đặc trưng · ${info.n_classes} lớp. Mở mục Datasets để xem chi tiết.</p>`;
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
        const result = await api("/api/training/run", {
          method: "POST",
          body: {
            dataset_id: state.uploadedDataset.dataset_id,
            model_kind: trainForm.querySelector("#dataset-model").value,
            model_name: trainForm.querySelector("#dataset-model-name").value.trim() || null,
            epochs: Number(trainForm.querySelector('[name="epochs"]').value),
            learning_rate: Number(trainForm.querySelector('[name="learning_rate"]').value),
            batch_size: Number(trainForm.querySelector('[name="batch_size"]').value),
            seed: Number(trainForm.querySelector('[name="seed"]').value),
          },
        });
        state.trainingResult = result;
        writeSessionJson("hana.trainingResult", result);
        appendChatMessage("assistant", "Huấn luyện hoàn tất từ Training Studio. Đây là kết quả validation.", "training", result);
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

  autoInput.addEventListener("change", () => {
    state.autoRefresh = autoInput.checked;
    clearInterval(state.timer);
    state.timer = null;
    if (state.autoRefresh) {
      state.timer = setInterval(() => {
        if (!document.hidden) loadView(state.view, { silent: true });
      }, REFRESH_MS);
    }
  });

  window.addEventListener("hashchange", () => {
    const view = location.hash.replace(/^#/, "");
    if (VIEW_META[view] && view !== state.view) switchView(view);
  });

  // Boot
  keyInput.value = state.apiKey;
  const initial = location.hash.replace(/^#/, "");
  const startView = VIEW_META[initial] ? initial : "overview";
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
  loadView(startView);
})();
