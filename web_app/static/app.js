const form = document.querySelector("#ask-form");
const questionInput = document.querySelector("#question");
const domainSelect = document.querySelector("#domain");
const submitButton = document.querySelector("#submit");
const clearButton = document.querySelector("#clear");
const progress = document.querySelector("#progress");
const health = document.querySelector("#health");
const healthLabel = document.querySelector("#health-label");
const history = document.querySelector("#history");
const emptyState = document.querySelector("#empty-state");
const historyKey = "btp2026-evaluation-history";

function textElement(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = value ?? "";
  return element;
}

function setHealth(payload) {
  health.classList.toggle("ready", payload.runtime_status === "ready");
  health.classList.toggle("failed", payload.runtime_status === "failed");
  const errors = Object.entries(payload.component_errors || {});
  if (payload.runtime_status === "ready") {
    const counts = Object.entries(payload.collections || {})
      .map(([domain, value]) => `${domain}: ${value.document_count}`)
      .join(" · ");
    healthLabel.textContent = `Ready · ${counts}`;
    health.title = `Initialization counts: ${JSON.stringify(payload.initialization_counts || {})}`;
  } else if (errors.length) {
    healthLabel.textContent = `Initialization failed · ${errors.map(([key]) => key).join(", ")}`;
    health.title = errors.map(([key, value]) => `${key}: ${value}`).join("\n");
  } else {
    healthLabel.textContent = "Backend is starting";
  }
}

async function refreshHealth() {
  try {
    const response = await fetch("/api/health");
    const payload = await response.json();
    setHealth(payload);
    if (payload.runtime_status === "ready") return;
  } catch (error) {
    health.classList.add("failed");
    healthLabel.textContent = "Backend unavailable";
    health.title = error.message;
  }
  window.setTimeout(refreshHealth, 10000);
}

function renderSource(source) {
  const item = textElement("li", "source");
  const title = source.source || source.act || source.paper_title || "Source";
  const page = source.page ?? source.pages ?? "Unknown";
  const info = [
    `Page: ${page}`,
    source.section && `Section: ${source.section}`,
    source.chunk_index && `Chunk: ${source.chunk_index}`,
    source.distance !== null && source.distance !== undefined && `Distance: ${Number(source.distance).toFixed(4)}`,
  ].filter(Boolean).join(" · ");
  item.append(textElement("div", "source-title", title));
  item.append(textElement("div", "", info));
  const metadata = source.metadata;
  if (metadata && Object.keys(metadata).length) {
    const meta = document.createElement("details");
    meta.append(textElement("summary", "", "Metadata"));
    meta.append(textElement("pre", "source-text", JSON.stringify(metadata, null, 2)));
    item.append(meta);
  }
  if (source.text) item.append(textElement("p", "source-text", source.text));
  return item;
}

function renderResult(data, persist = true, evaluation = null) {
  if (!evaluation) {
    emptyState?.remove();
    evaluation = textElement("article", "evaluation");
    const heading = textElement("div", "evaluation-header");
    const titleArea = document.createElement("div");
    titleArea.append(textElement("h2", "", `${data.domain} evaluation`));
    titleArea.append(textElement("p", "evaluation-meta", data.question));
    heading.append(titleArea, textElement("span", "total-time", ""));
    evaluation.append(heading, textElement("div", "model-grid", ""));
    history.prepend(evaluation);
  }

  evaluation.querySelector(".total-time").textContent = data.total_execution_seconds == null
    ? "In progress"
    : `Total: ${Number(data.total_execution_seconds).toFixed(2)} s`;
  const grid = evaluation.querySelector(".model-grid");
  for (const result of (data.results || []).slice(grid.childElementCount)) {
    const card = textElement("section", "model-card");
    card.append(textElement("h3", "", result.model_name));
    if (result.status === "Success") card.append(textElement("p", "model-answer", result.answer));
    else card.append(textElement("p", "model-error", `${result.status}: ${result.error || "No answer returned."}`));

    const meta = textElement("div", "model-meta");
    meta.append(textElement("span", "pill", `${Number(result.execution_seconds).toFixed(2)} s`));
    if (result.retrieval_count !== null && result.retrieval_count !== undefined) {
      meta.append(textElement("span", "pill", `${result.retrieval_count} chunks retrieved`));
    }
    if (result.candidate_count !== null && result.candidate_count !== undefined && result.candidate_count !== result.retrieval_count) {
      meta.append(textElement("span", "pill", `${result.candidate_count} candidates`));
    }
    if (result.context_count !== null && result.context_count !== undefined) {
      meta.append(textElement("span", "pill", `${result.context_count} chunks sent to model`));
    }
    if (result.verification_score !== null && result.verification_score !== undefined) {
      meta.append(textElement("span", "pill", `Support score: ${Number(result.verification_score).toFixed(2)}`));
    }
    if (result.abstained !== null && result.abstained !== undefined) {
      meta.append(textElement("span", `pill${result.abstained ? " abstained" : ""}`, `Abstained: ${result.abstained ? "Yes" : "No"}`));
    }
    if (result.status !== "Success") meta.append(textElement("span", "pill failed", result.status));
    card.append(meta);

    if (result.sources?.length) {
      const details = document.createElement("details");
      details.append(textElement("summary", "", `Retrieved sources (${result.sources.length})`));
      const list = textElement("ul", "source-list");
      for (const source of result.sources) list.append(renderSource(source));
      details.append(list);
      card.append(details);
    }
    if (result.verification) {
      const details = textElement("details", "verification");
      details.append(textElement("summary", "", "Verification details"));
      details.append(textElement("pre", "", JSON.stringify(result.verification, null, 2)));
      card.append(details);
    }
    grid.append(card);
  }
  if (persist) {
    try {
      const saved = JSON.parse(sessionStorage.getItem(historyKey) || "[]");
      saved.push(data);
      sessionStorage.setItem(historyKey, JSON.stringify(saved));
    } catch (error) {
      console.warn("Could not save this evaluation in session history.", error);
    }
  }
  return evaluation;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitButton.disabled) return;
  const question = questionInput.value.trim();
  if (!question) {
    questionInput.focus();
    return;
  }
  submitButton.disabled = true;
  clearButton.disabled = true;
  domainSelect.disabled = true;
  const evaluationData = { domain: domainSelect.value, question, results: [] };
  let evaluation = null;
  progress.textContent = "Running model 1 of 5…";
  try {
    const response = await fetch("/api/ask?stream=true", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ domain: evaluationData.domain, question }),
    });
    if (!response.ok) {
      const payload = await response.json();
      const detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail, null, 2);
      throw new Error(detail || `Request failed with status ${response.status}`);
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += value;
        const lines = pending.split("\n");
        pending = lines.pop();
        for (const line of lines) {
          const update = JSON.parse(line);
          if (update.result) {
            evaluationData.results.push(update.result);
            evaluation = renderResult(evaluationData, false, evaluation);
            const finished = evaluationData.results.length;
            progress.textContent = `${finished} of 5 models finished.`;
          } else {
            evaluationData.total_execution_seconds = update.total_execution_seconds;
          }
        }
      }
    } finally {
      await reader.cancel();
    }
    if (pending || evaluationData.results.length !== 5 || evaluationData.total_execution_seconds == null) {
      throw new Error("Connection ended before all five models finished.");
    }
    renderResult(evaluationData, true, evaluation);
    progress.textContent = "Evaluation complete.";
  } catch (error) {
    if (evaluation) evaluation.querySelector(".total-time").textContent = "Interrupted";
    progress.textContent = `Request failed: ${error.message}`;
  } finally {
    submitButton.disabled = false;
    clearButton.disabled = false;
    domainSelect.disabled = false;
  }
});

clearButton.addEventListener("click", () => {
  questionInput.value = "";
  questionInput.focus();
});

refreshHealth();
try {
  const saved = JSON.parse(sessionStorage.getItem(historyKey) || "[]");
  for (const result of saved) renderResult(result, false);
} catch (error) {
  console.warn("Could not restore session evaluation history.", error);
}
