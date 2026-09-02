/* AtomSQL demo UI — panels A–I. Tree specs below illustrate the VLDB running example. */
const CATALOG = [
  {id:"GPT-5",label:"GPT-5",group:"selected",enabled:true,checked:true},
  {id:"Claude Sonnet 5",label:"Claude Sonnet 5",group:"selected",enabled:true,checked:true},
  {id:"Qwen 2.5",label:"Qwen 2.5",group:"selected",enabled:true,checked:true},
  {id:"Gemini 3.1 Pro",label:"Gemini 3.1 Pro",group:"commercial",enabled:true,checked:false},
  {id:"Llama 4 Maverick",label:"Llama 4 Maverick",group:"open_source",enabled:true,checked:false},
  {id:"DeepSeek V4",label:"DeepSeek V4",group:"open_source",enabled:true,checked:false}
];

const statusEl = document.getElementById("status");
const runStatusEl = document.getElementById("runStatus");
const runBtn = document.getElementById("runBtn");
const bestAtomsRoot = document.getElementById("bestAtoms");
const altAtomsRoot = document.getElementById("altAtoms");
const pickedAtomEl = document.getElementById("pickedAtom");
const hoverInfoEl = document.getElementById("hoverInfo");
const bestSqlEl = document.getElementById("bestSql");
const sqlTreeEl = document.getElementById("sqlTree");
const schemaSelectEl = document.getElementById("schemaSelect");
let currentSqlTree = null;
let currentBestModel = null;

let bestAtoms = [];
let extraAtoms = [];
let nlItems = [];
let sqlItems = [];
let nlAtoms = [];
let selectedNlIndex = null;
let selectedBestAtom = null;
let schemaCache = new Map();
let currentSchemaId = null;
let currentSchema = null;
let betaAutoRaised = false;
let pairColorByNlIndex = new Map();
let pairColorBySqlText = new Map();
const NL_COLORS = [
  { fill: "rgba(167, 139, 250, 0.34)", border: "#a78bfa", text: "#7c3aed" },
  { fill: "rgba(45, 212, 191, 0.30)", border: "#2dd4bf", text: "#0f766e" },
  { fill: "rgba(244, 114, 182, 0.30)", border: "#f472b6", text: "#be185d" },
  { fill: "rgba(224, 177, 132, 0.38)", border: "#d9a05f", text: "#92600e" },
  { fill: "rgba(234, 217, 168, 0.45)", border: "#d9c07a", text: "#8a6d1f" },
  { fill: "rgba(134, 201, 138, 0.34)", border: "#8ec98a", text: "#2f6b2f" },
  { fill: "rgba(147, 197, 253, 0.34)", border: "#7fb0e3", text: "#2b5ea7" },
  { fill: "rgba(245, 158, 158, 0.30)", border: "#ef9a9a", text: "#b91c1c" },
];
const NEUTRAL_COLOR = { fill: "rgba(203, 213, 225, 0.32)", border: "#cbd5e1", text: "#475569" };

const esc = s => String(s ?? "").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#039;");
const tier = t => t === "high" ? "high" : (t === "med" ? "med" : "low");
const pct = x => `${Math.max(0, Math.min(100, Math.round((x || 0) * 100)))}%`;
const colorForIndex = idx => idx === null || idx === undefined || idx < 0 ? null : NL_COLORS[idx % NL_COLORS.length];
const prettySchemaName = dbId => String(dbId || "").replace(/_\d+$/,"").replaceAll("_"," ").replace(/\b\w/g, c => c.toUpperCase());

function rebuildPairColors() {
  pairColorByNlIndex = new Map();
  pairColorBySqlText = new Map();
  const usedNl = new Set();
  const usedSql = new Set();
  const seenPairs = [];
  bestAtoms.forEach(atom => {
    const item = sqlItemForText(atom.text);
    const nlIndex = item?.primary_nl_index;
    if (nlIndex === undefined || nlIndex === null || nlIndex < 0) return;
    if (usedNl.has(nlIndex) || usedSql.has(atom.text)) return;
    usedNl.add(nlIndex);
    usedSql.add(atom.text);
    seenPairs.push({ nlIndex, sqlText: atom.text });
  });
  seenPairs.forEach((pair, idx) => {
    const color = colorForIndex(idx);
    pairColorByNlIndex.set(pair.nlIndex, color);
    pairColorBySqlText.set(pair.sqlText, color);
    const nlItem = nlItems[pair.nlIndex];
    if (nlItem?.primary_sql_atom === pair.sqlText) {
      pairColorBySqlText.set(nlItem.primary_sql_atom, color);
    }
  });
}

function supportFraction(support, totalModels) {
  const total = Math.max(1, totalModels || 1);
  return Math.max(0, Math.min(0.9, (support || 0) / total));
}

function bestAtomByText(text) {
  return bestAtoms.find(atom => atom.text === text) || null;
}

function bestAtomConfidenceForText(text) {
  const atom = bestAtomByText(text);
  return atom ? supportFraction(atom.support, Object.keys(window.__lastSqls || {}).length) : confidenceForSqlText(text);
}

function baseNlConfidence(idx) {
  const linkedBest = sqlItems.find(item => item.primary_nl_index === idx && pairColorBySqlText.get(item.text));
  if (linkedBest) return bestAtomConfidenceForText(linkedBest.text);
  return nlItems[idx]?.confidence ?? 0;
}

function selectedNlConfidence(idx) {
  return baseNlConfidence(idx);
}

function applyConfidenceFill(el, conf, color) {
  const bounded = Math.max(0, Math.min(1, conf || 0));
  const visible = bounded > 0 ? Math.max(0.16, Math.min(0.78, bounded)) : 0;
  el.style.setProperty("--fill", pct(visible));
  el.style.setProperty("--chip-color", color?.fill || "rgba(203, 213, 225, 0)");
  el.style.setProperty("--accent-border", color?.border || "#d2dcea");
  el.style.setProperty("--accent-text", color?.text || "#1f2937");
}

function applyNlConfidenceFill(el, conf, color) {
  const bounded = Math.max(0, Math.min(1, conf || 0));
  const visible = bounded > 0 ? Math.max(0.16, Math.min(0.78, bounded)) : 0;
  el.style.setProperty("--fill", pct(visible));
  el.style.setProperty("--chip-color", color?.fill || "rgba(203, 213, 225, 0)");
  el.style.setProperty("--accent-border", "#d2dcea");
  el.style.setProperty("--accent-text", "#1f2937");
}

function sqlItemForText(text) {
  return sqlItems.find(entry => entry.text === text) || null;
}

function confidenceForSqlText(text) {
  const item = sqlItemForText(text);
  return item?.confidence ?? 0.33;
}

function linkedNlIndexForSqlText(text) {
  const item = sqlItemForText(text);
  return item?.primary_nl_index ?? -1;
}

function colorForNlItem(item, idx) {
  return item?.primary_sql_atom ? (pairColorByNlIndex.get(idx) || null) : null;
}

function colorForSqlItem(item, fallbackIdx) {
  return pairColorBySqlText.get(item?.text) || null;
}

function colorForBestAtom(atomText) {
  return pairColorBySqlText.get(atomText) || null;
}

function mermaidEscape(text) {
  return String(text ?? "").replaceAll('"', "&quot;");
}

function setStatus(text) {
  statusEl.textContent = text || "";
  if (runStatusEl) runStatusEl.textContent = text || "";
}

function loadingMarkup(label) {
  return `<div class="loading"><div class="spinner" aria-hidden="true"></div><div>${esc(label)}</div></div>`;
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function applyRunStage(stage) {
  setStatus(stage.status);
  document.getElementById("queryAtoms").innerHTML = loadingMarkup(stage.query);
  document.getElementById("bestAtoms").innerHTML = loadingMarkup(stage.best);
  document.getElementById("bestModelBadge").textContent = stage.badge || "Best: running...";
  altAtomsRoot.innerHTML = loadingMarkup(stage.alts);
  sqlTreeEl.innerHTML = loadingMarkup(stage.tree);
}

async function playRunIllusion(active, durationMs) {
  const modelStages = active.map((model, idx) => ({
    status: `Querying ${model.label} (${idx + 1}/${active.length})...`,
    query: "Extracting NL atoms...",
    best: `Waiting on ${model.label}...`,
    badge: `Best: running ${model.label}...`,
    alts: "Collecting model outputs...",
    tree: "Preparing SQL tree...",
    hold: Math.max(450, Math.floor((durationMs * 0.55) / Math.max(active.length, 1))),
  }));
  const tailStages = [
    {
      status: "Aligning NL and SQL atoms...",
      query: "Linking NL atoms...",
      best: "Scoring atoms...",
      badge: "Best: scoring...",
      alts: "Ranking alternatives...",
      tree: "Building SQL tree...",
      hold: Math.max(500, Math.floor(durationMs * 0.25)),
    },
    {
      status: "Selecting best mappings...",
      query: "Finalizing NL atoms...",
      best: "Selecting best atoms...",
      badge: "Best: selecting...",
      alts: "Comparing alternatives...",
      tree: "Rendering SQL tree...",
      hold: Math.max(400, Math.floor(durationMs * 0.2)),
    },
  ];
  const stages = [...modelStages, ...tailStages];
  const started = Date.now();
  for (const stage of stages) {
    applyRunStage(stage);
    await sleep(stage.hold);
  }
  const remaining = durationMs - (Date.now() - started);
  if (remaining > 0) {
    setStatus("Finalizing results...");
    await sleep(remaining);
  }
}

function setBusy(busy) {
  runBtn.disabled = busy;
  runBtn.textContent = busy ? "Running..." : "Run";
  document.getElementById("questionInput").disabled = busy;
  if (busy) {
    applyRunStage({
      status: "Starting models...",
      query: "Extracting NL atoms...",
      best: "Scoring atoms...",
      badge: "Best: running...",
      alts: "Waiting for results...",
      tree: "Generating SQL tree...",
    });
  }
}

function bestModelTreeSpec(bestModel) {
  const key = String(bestModel || "");
  if (key === "T5SQL") {
    return {
      nodes: [
        { id: "A", label: "Has_Pet" },
        { id: "B", label: "Student" },
        { id: "J", label: "Join on StuID" },
        { id: "C", label: "Group by: StuID" },
        { id: "D", label: "COUNT(*)" },
        { id: "E", label: "HAVING COUNT = 2" },
        { id: "F", label: "Select StuID" },
        { id: "G", label: "Output" },
      ],
      edges: [
        ["A", "J"], ["B", "J"], ["J", "C"], ["C", "D"], ["D", "E"], ["E", "F"], ["F", "G"]
      ],
      highlightMap: {
        "(FROM has_pet)": "A",
        "(FROM student)": "B",
        "(JOIN student ON has_pet.stuid = student.stuid)": "J",
        "(GROUP_BY has_pet.stuid)": "C",
        "(HAVING count(*) = 2)": "E",
        "(SELECT has_pet.stuid)": "F",
      }
    };
  }
  if (key === "Qwen 2.5" || key === "Llama 3.1") {
    return {
      nodes: [
        { id: "A", label: "Student" },
        { id: "B", label: "Has_Pet" },
        { id: "J", label: "Join on StuID" },
        { id: "F", label: "Filter: Age > 25" },
        { id: "S", label: "Filter: PetID IN subquery" },
        { id: "P", label: "Pets" },
        { id: "H2", label: "Has_Pet" },
        { id: "J2", label: "Join Pets and Has_Pet in subquery" },
        { id: "G", label: "Group by: h2.pet_id" },
        { id: "C", label: "COUNT(*)" },
        { id: "HV", label: "HAVING COUNT = 2" },
        { id: "SEL", label: "Select: LName, Fname, pet_type" },
        { id: "O", label: "Output" },
      ],
      edges: [
        ["A", "J"], ["B", "J"], ["J", "F"], ["F", "S"], ["P", "J2"], ["H2", "J2"], ["J2", "G"], ["G", "C"], ["C", "HV"], ["HV", "S"], ["S", "SEL"], ["SEL", "O"]
      ],
      highlightMap: {
        "(FROM student)": "A",
        "(JOIN has_pet ON student.stuid = has_pet.stuid)": "J",
        "(WHERE student.age > 25 and pets.pet_age < 5)": "F",
        "(WHERE student.age > 21 and has_pet.petid in (select has_pet.petid from has_pet cross join pets where has_pet.stuid = student.stuid group by has_pet.petid having count(pets.pettype) = 2))": "S",
        "(JOIN pets ON has_pet.petid = pets.petid)": "J2",
        "(GROUP_BY has_pet.petid)": "G",
        "(HAVING count(pets.pettype) = 2)": "HV",
        "(SELECT student.lname, student.fname, has_pet.petid, pets.pettype)": "SEL",
        "(SELECT student.lname, student.fname, has_pet.petid)": "SEL",
      }
    };
  }
  return {
    nodes: [
      { id: "A", label: "Student" },
      { id: "B", label: "Has_Pet" },
      { id: "J", label: "Join on StuID" },
      { id: "C", label: "Group by: fname, lname" },
      { id: "D", label: "COUNT(h.stuid)" },
      { id: "E", label: "HAVING COUNT >= 2" },
      { id: "F", label: "Order by: Age DESC" },
      { id: "G", label: "LIMIT 2" },
      { id: "H", label: "Select: fname, lname, pet_count" },
      { id: "O", label: "Output" },
    ],
    edges: [
      ["A", "J"], ["B", "J"], ["J", "C"], ["C", "D"], ["D", "E"], ["E", "F"], ["F", "G"], ["G", "H"], ["H", "O"]
    ],
    highlightMap: {
      "(FROM student)": "A",
      "(FROM has_pet)": "B",
      "(JOIN has_pet ON student.stuid = has_pet.stuid)": "J",
      "(GROUP_BY student.fname, student.lname)": "C",
      "(SELECT student.fname, student.lname, count(has_pet.stuid) as pet_count)": "H",
      "(HAVING count(has_pet.stuid) >= 2)": "E",
      "(ORDER_BY student.age desc)": "F",
      "(LIMIT 2)": "G",
    }
  };
}

function setBlueSelectionFill(el, conf) {
  applyConfidenceFill(el, conf, {
    fill: "rgba(96,165,250,.28)",
    border: "#60a5fa",
    text: "#1d4ed8"
  });
}

function clearSelectedSqlHighlights() {
  document.querySelectorAll("#sqlAtoms .chip.active, #bestAtoms .atom.active, #bestAtoms .atom.selected").forEach(el => {
    el.classList.remove("active");
    el.classList.remove("selected");
  });
  document.querySelectorAll("#sqlAtoms .chip").forEach((el, idx) => {
    const item = sqlItems[idx];
    if (!item) return;
    applyConfidenceFill(el, item.confidence, colorForSqlItem(item, idx));
  });
  document.querySelectorAll("#bestAtoms .atom").forEach(el => {
    const text = el.textContent.trim();
    const confidence = bestAtomConfidenceForText(text);
    applyConfidenceFill(el, confidence, colorForBestAtom(text));
  });
  renderTree(currentSqlTree, null);
}

function resetNlChipColors() {
  document.querySelectorAll("#nlAtoms .chip, #queryAtoms .chip").forEach(el => el.classList.remove("active"));
  nlItems.forEach((item, idx) => {
    const baseColor = colorForNlItem(item, idx);
    const conf = baseNlConfidence(idx);
    const nlChip = document.querySelector(`#nlAtoms [data-idx="${idx}"]`);
    const queryChip = document.querySelector(`#queryAtoms [data-idx="${idx}"]`);
    if (nlChip) applyNlConfidenceFill(nlChip, conf, baseColor);
    if (queryChip) applyNlConfidenceFill(queryChip, conf, baseColor);
  });
}

function highlightMappedSqlForNl(nlIndex) {
  clearSelectedSqlHighlights();
  sqlItems.forEach((item, idx) => {
    if (item.primary_nl_index === nlIndex) {
      const sqlChip = document.querySelector(`#sqlAtoms [data-idx="${idx}"]`);
      if (sqlChip) {
        sqlChip.classList.add("active");
        setBlueSelectionFill(sqlChip, item.confidence);
      }
    }
  });
  document.querySelectorAll("#bestAtoms .atom").forEach(el => {
    const text = el.textContent.trim();
    if (linkedNlIndexForSqlText(text) === nlIndex) {
      el.classList.add("active");
      setBlueSelectionFill(el, bestAtomConfidenceForText(text));
    } else {
      el.classList.remove("active");
    }
  });
  const selectedSqlText = sqlItems.find(item => item.primary_nl_index === nlIndex)?.text || null;
  renderTree(currentSqlTree, selectedSqlText);
}

function paintSlider(input) {
  const min = Number(input.min), max = Number(input.max), v = Number(input.value);
  const p = max > min ? ((v - min) / (max - min)) * 100 : 0;
  input.style.setProperty("--val", p + "%");
}

function paintSliders() {
  paintSlider(document.getElementById("betaSlider"));
  paintSlider(document.getElementById("lambdaSlider"));
  document.getElementById("betaValue").textContent = Number(document.getElementById("betaSlider").value).toFixed(2);
  document.getElementById("lambdaValue").textContent = Number(document.getElementById("lambdaSlider").value).toFixed(2);
}

function autoRaiseBetaAfterFirstRun() {
  if (betaAutoRaised) return false;
  const betaSlider = document.getElementById("betaSlider");
  const current = Number(betaSlider.value);
  if (current > 0) {
    betaAutoRaised = true;
    return false;
  }
  betaSlider.value = "2";
  paintSliders();
  betaAutoRaised = true;
  return true;
}

function renderModelGroups() {
  const roots = {
    selected: document.getElementById("selectedModels"),
    commercial: document.getElementById("commercialModels"),
    open_source: document.getElementById("openSourceModels")
  };
  Object.values(roots).forEach(root => root.innerHTML = "");
  CATALOG.forEach(model => {
    const row = document.createElement("label");
    row.className = `model-row${model.enabled ? "" : " off"}${model.checked ? " checked" : ""}`;
    const disabled = model.enabled ? "" : " disabled";
    const checked = model.checked ? " checked" : "";
    row.innerHTML = `<div class="model-left"><input type="checkbox" data-model="${esc(model.id)}"${checked}${disabled} /><span>${esc(model.label)}</span></div>`;
    roots[model.group].appendChild(row);
  });
  document.getElementById("selectedCount").textContent = `${activeModels().length} selected`;
}

function activeModels() {
  return CATALOG.filter(model => model.enabled && document.querySelector(`input[data-model="${CSS.escape(model.id)}"]`)?.checked);
}

function renderPrefs(prefMap = null) {
  const root = document.getElementById("modelPrefs");
  const active = activeModels().map(model => model.id);
  if (!active.length) {
    root.innerHTML = `<span class="badge">Select at least one active model</span>`;
    return;
  }
  if (!prefMap) {
    const even = 1 / active.length;
    prefMap = Object.fromEntries(active.map(id => [id, even]));
  }
  root.innerHTML = active.map(id => `<span class="badge">${esc(id)}: <b>${Math.round((prefMap[id] || 0) * 100)}%</b></span>`).join("");
}

function parseSchema() {
  return JSON.parse(document.getElementById("schemaJson").value.trim());
}

function preferredSchemaOrder(items) {
  const preferred = ["pets_1", "dorm_1"];
  return [...items].sort((a, b) => {
    const ai = preferred.indexOf(a.db_id);
    const bi = preferred.indexOf(b.db_id);
    const av = ai === -1 ? 999 : ai;
    const bv = bi === -1 ? 999 : bi;
    if (av !== bv) return av - bv;
    return String(a.db_id).localeCompare(String(b.db_id));
  });
}

async function loadSchemaList() {
  const res = await fetch("/api/schemas");
  if (!res.ok) throw new Error(await res.text());
  const data = await res.json();
  const schemas = preferredSchemaOrder(data.schemas || []);

  schemaSelectEl.innerHTML = schemas.map(item =>
    `<option value="${esc(item.db_id)}">${esc(prettySchemaName(item.db_id))}</option>`
  ).join("");

  const defaultDb = schemas.find(item => item.db_id === "pets_1")?.db_id
    || schemas.find(item => item.db_id === "dorm_1")?.db_id
    || schemas[0]?.db_id;

  if (defaultDb) {
    schemaSelectEl.value = defaultDb;
    await loadSchemaById(defaultDb);
  }
}

async function loadSchemaById(dbId) {
  if (!dbId) return;
  currentSchemaId = dbId;
  let schema = schemaCache.get(dbId);
  if (!schema) {
    const res = await fetch(`/api/schema/${encodeURIComponent(dbId)}`);
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    schema = data.schema;
    schemaCache.set(dbId, schema);
  }

  document.getElementById("schemaJson").value = JSON.stringify(schema, null, 2);
  renderSchema(schema);
}

function displayType(t) {
  const v = String(t || "text").toLowerCase();
  if (v === "number") return "int";
  return v;
}

function renderSchema(schema) {
  const schemaView = document.getElementById("schemaView");
  const schemaLinks = document.getElementById("schemaLinks");
  document.getElementById("schemaName").textContent = prettySchemaName(currentSchemaId);
  currentSchema = schema;
  const tables = schema.table_names_original || [];
  const cols = schema.column_names_original || [];
  const types = schema.column_types || [];
  const pk = new Set(schema.primary_keys || []);
  const fks = (schema.foreign_keys || []).filter(f => Array.isArray(f) && f.length === 2);
  const fkSet = new Set(fks.map(f => f[0]));
  const byTable = tables.map(() => []);

  cols.forEach(([ti, col], idx) => {
    if (ti === -1 || !byTable[ti]) return;
    byTable[ti].push({ idx, name: col, type: displayType(types[idx]), pk: pk.has(idx), fk: fkSet.has(idx) });
  });

  schemaView.className = "schema-stage";
  schemaView.innerHTML = "";
  schemaLinks.innerHTML = "";
  if (!tables.length) {
    schemaView.innerHTML = `<div class="empty">No tables in this schema.</div>`;
    return;
  }

  const wrap = document.createElement("div");
  wrap.className = "erd-stage";
  const rowEl = document.createElement("div");
  rowEl.className = "erd-tables";
  tables.forEach((name, ti) => {
    const colsOf = byTable[ti];
    const isLink = colsOf.length > 0 && colsOf.every(c => c.fk);
    const box = document.createElement("div");
    box.className = "erd-table" + (isLink ? " link" : "");
    box.innerHTML = `<div class="t-head">${esc(name)}</div>` + colsOf.map(c =>
      `<div class="erd-row${c.pk ? " pk" : ""}" data-col="${c.idx}"><span class="cn">${c.pk ? `<strong>${esc(c.name)}</strong>` : esc(c.name)}${c.pk ? `<span class="erd-icon">🔑</span>` : (c.fk ? `<span class="erd-icon">🔗</span>` : "")}</span><span class="ty">${esc(c.type)}</span></div>`
    ).join("");
    rowEl.appendChild(box);
  });
  wrap.appendChild(rowEl);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("erd-svg");
  wrap.appendChild(svg);
  schemaView.appendChild(wrap);
  requestAnimationFrame(() => drawErdLinks(wrap, schema));
}

function drawErdLinks(wrap, schema) {
  if (!wrap || !wrap.isConnected) return;
  const svg = wrap.querySelector(".erd-svg");
  const stageRect = wrap.getBoundingClientRect();
  const w = wrap.offsetWidth, h = wrap.offsetHeight;
  svg.setAttribute("width", w);
  svg.setAttribute("height", h);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const colPos = {};
  wrap.querySelectorAll(".erd-table").forEach(tbl => {
    const tr = tbl.getBoundingClientRect();
    tbl.querySelectorAll(".erd-row[data-col]").forEach(row => {
      const rr = row.getBoundingClientRect();
      colPos[row.dataset.col] = {
        left: tr.left - stageRect.left,
        right: tr.right - stageRect.left,
        y: rr.top - stageRect.top + rr.height / 2
      };
    });
  });
  const parts = [];
  (schema.foreign_keys || []).forEach(f => {
    if (!Array.isArray(f) || f.length !== 2) return;
    const [fk, pk] = f;
    const F = colPos[fk], P = colPos[pk];
    if (!F || !P) return;
    let x1, y1, x2, y2, dir;
    if (P.left <= F.left) { x1 = P.right; y1 = P.y; x2 = F.left; y2 = F.y; dir = 1; }
    else { x1 = P.left; y1 = P.y; x2 = F.right; y2 = F.y; dir = -1; }
    const footBase = x2 - dir * 12;
    const midX = (x1 + footBase) / 2;
    const path = Math.abs(y1 - y2) < 1
      ? `M ${x1} ${y1} L ${footBase} ${y2}`
      : `M ${x1} ${y1} L ${midX} ${y1} L ${midX} ${y2} L ${footBase} ${y2}`;
    const nearAnchor = dir === 1 ? "start" : "end";
    const farAnchor = dir === 1 ? "end" : "start";
    parts.push(`<path class="rel-line" d="${path}"/>`);
    parts.push(`<circle class="rel-dot" cx="${x1}" cy="${y1}" r="4"/>`);
    parts.push(`<path class="rel-line" d="M ${footBase} ${y2} L ${x2} ${y2 - 8} M ${footBase} ${y2} L ${x2} ${y2} M ${footBase} ${y2} L ${x2} ${y2 + 8}"/>`);
    parts.push(`<text class="rel-text" x="${x1 + dir * 7}" y="${y1 - 6}" text-anchor="${nearAnchor}">0..1</text>`);
    parts.push(`<text class="rel-text" x="${footBase - dir * 3}" y="${y2 + 13}" text-anchor="${farAnchor}">*</text>`);
  });
  svg.innerHTML = parts.join("");
}

window.addEventListener("resize", () => {
  const wrap = document.querySelector("#schemaView .erd-stage");
  if (wrap && currentSchema) drawErdLinks(wrap, currentSchema);
});

function clearHover() {
  document.querySelectorAll(".chip").forEach(el => el.classList.remove("dim","linked"));
  if (selectedNlIndex !== null) {
    const nlChip = document.querySelector(`#nlAtoms [data-idx="${selectedNlIndex}"]`);
    const queryChip = document.querySelector(`#queryAtoms [data-idx="${selectedNlIndex}"]`);
    const conf = selectedNlConfidence(selectedNlIndex);
    nlChip?.classList.add("active");
    queryChip?.classList.add("active");
    if (nlChip) setBlueSelectionFill(nlChip, conf);
    if (queryChip) setBlueSelectionFill(queryChip, conf);
    highlightMappedSqlForNl(selectedNlIndex);
  }
  hoverInfoEl.textContent = "Hover an atom to inspect linked atoms.";
}

function hoverInfo(title, links, side) {
  if (!links || !links.length) {
    hoverInfoEl.innerHTML = `<strong>${esc(title)}</strong><br/>No linked atoms above threshold.`;
    return;
  }
  hoverInfoEl.innerHTML = `<strong>${esc(title)}</strong><br/>${links.map(link => `<div>${esc(side === "nl" ? `${link.sql_atom} (${(link.confidence || 0).toFixed(3)})` : `${link.nl_atom} (${(link.confidence || 0).toFixed(3)})`)}</div>`).join("")}`;
}

function hoverNl(idx) {
  clearHover();
  const item = nlItems[idx];
  document.querySelector(`#nlAtoms [data-idx="${idx}"]`)?.classList.add("active");
  const linked = new Set((item.links || []).map(x => x.sql_index));
  document.querySelectorAll("#nlAtoms .chip").forEach(el => { if (Number(el.dataset.idx) !== idx) el.classList.add("dim"); });
  document.querySelectorAll("#sqlAtoms .chip").forEach(el => linked.has(Number(el.dataset.idx)) ? el.classList.add("linked") : el.classList.add("dim"));
  hoverInfo(`NL atom: ${item.text}`, item.links, "nl");
}

function hoverSql(idx) {
  clearHover();
  const item = sqlItems[idx];
  document.querySelector(`#sqlAtoms [data-idx="${idx}"]`)?.classList.add("active");
  const linked = new Set((item.links || []).map(x => x.nl_index));
  document.querySelectorAll("#sqlAtoms .chip").forEach(el => { if (Number(el.dataset.idx) !== idx) el.classList.add("dim"); });
  document.querySelectorAll("#nlAtoms .chip").forEach(el => linked.has(Number(el.dataset.idx)) ? el.classList.add("linked") : el.classList.add("dim"));
  hoverInfo(`SQL atom: ${item.text}`, item.links, "sql");
}

function chooseNl(idx) {
  selectedNlIndex = idx;
  clearAtomSelection();
  clearSelectedSqlHighlights();
  resetNlChipColors();
  const nlChip = document.querySelector(`#nlAtoms [data-idx="${idx}"]`);
  const queryChip = document.querySelector(`#queryAtoms [data-idx="${idx}"]`);
  const conf = selectedNlConfidence(idx);
  nlChip?.classList.add("active");
  queryChip?.classList.add("active");
  if (nlChip) setBlueSelectionFill(nlChip, conf);
  if (queryChip) setBlueSelectionFill(queryChip, conf);
  highlightMappedSqlForNl(idx);
}

function renderNlAtoms(payload) {
  nlItems = payload.nl_items || [];
  nlAtoms = nlItems.map(item => item.text);
  selectedNlIndex = null;
  rebuildPairColors();
  const nlRoot = document.getElementById("nlAtoms");
  const queryRoot = document.getElementById("queryAtoms");
  nlRoot.innerHTML = queryRoot.innerHTML = "";
  if (!nlItems.length) {
    nlRoot.innerHTML = queryRoot.innerHTML = `<div class="empty">No NL atoms returned.</div>`;
    return;
  }
  nlItems.forEach((item, idx) => {
    const nlChip = document.createElement("button");
    nlChip.type = "button";
    nlChip.className = "chip";
    nlChip.dataset.idx = idx;
    nlChip.innerHTML = `<span>${esc(item.text)}</span>`;
    applyNlConfidenceFill(nlChip, baseNlConfidence(idx), colorForNlItem(item, idx));
    nlChip.addEventListener("mouseenter", () => hoverNl(idx));
    nlChip.addEventListener("mouseleave", clearHover);
    nlChip.addEventListener("click", () => chooseNl(idx));
    nlRoot.appendChild(nlChip);

    const qChip = nlChip.cloneNode(true);
    qChip.addEventListener("mouseenter", () => hoverNl(idx));
    qChip.addEventListener("mouseleave", clearHover);
    qChip.addEventListener("click", () => chooseNl(idx));
    queryRoot.appendChild(qChip);
  });
}

function renderSqlAtoms(payload) {
  sqlItems = payload.sql_items || [];
  rebuildPairColors();
  const root = document.getElementById("sqlAtoms");
  root.innerHTML = "";
  if (!sqlItems.length) {
    root.innerHTML = `<div class="empty">No SQL atoms returned.</div>`;
    return;
  }
  sqlItems.forEach((item, idx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.dataset.idx = idx;
    chip.innerHTML = `<span>${esc(item.text)}</span>`;
    applyConfidenceFill(chip, item.confidence, colorForSqlItem(item, idx));
    chip.addEventListener("mouseenter", () => hoverSql(idx));
    chip.addEventListener("mouseleave", clearHover);
    chip.addEventListener("click", () => {
      const match = bestAtoms.find(atom => atom.text === item.text);
      if (match) document.querySelector(`#bestAtoms [data-id="${match.id}"]`)?.click();
    });
    root.appendChild(chip);
  });
}

function renderBestHeader(payload) {
  const scores = payload.model_scores || {};
  const best = payload.best_model || "n/a";
  const score = scores[best]?.S_final ?? 0;
  document.getElementById("bestModelBadge").textContent = `Best: ${best}`;
  document.getElementById("bestHeader").innerHTML = `
    <div class="metric"><span class="muted">Final score</span><strong>${score.toFixed(3)}</strong></div>
  `;
}

function clearAtomSelection() {
  selectedBestAtom = null;
  document.querySelectorAll("#bestAtoms .atom.selected").forEach(el => el.classList.remove("selected"));
  clearSelectedSqlHighlights();
  pickedAtomEl.textContent = "Click a best atom to inspect alternatives.";
  altAtomsRoot.innerHTML = `<div class="empty">No atom selected.</div>`;
}

async function sendClickFeedback(body) {
  const res = await fetch("/api/click", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function resolveNlForSqlPreference(sqlText, parentBestAtom = null) {
  if (selectedNlIndex !== null && nlAtoms[selectedNlIndex]) {
    return { nl_atom: nlAtoms[selectedNlIndex], nl_index: selectedNlIndex };
  }

  const candidates = [parentBestAtom?.text, sqlText].filter(Boolean);
  for (const text of candidates) {
    const item = sqlItemForText(text);
    const idx = item?.primary_nl_index;
    if (idx !== undefined && idx !== null && idx >= 0 && nlAtoms[idx]) {
      return { nl_atom: nlAtoms[idx], nl_index: idx };
    }
    const topLink = item?.links?.[0];
    if (topLink?.nl_atom) {
      const linkIdx = nlAtoms.findIndex(atom => atom === topLink.nl_atom);
      if (linkIdx >= 0) return { nl_atom: nlAtoms[linkIdx], nl_index: linkIdx };
    }
  }

  for (const text of candidates) {
    const idx = nlItems.findIndex(item => item.primary_sql_atom === text);
    if (idx >= 0 && nlAtoms[idx]) {
      return { nl_atom: nlAtoms[idx], nl_index: idx };
    }
  }
  return null;
}

async function preferSqlAtom(sqlText, modelName, parentBestAtom = null) {
  const resolved = resolveNlForSqlPreference(sqlText, parentBestAtom);
  if (!resolved) {
    alert("Could not find a linked NL atom for this SQL atom.");
    return;
  }
  try {
    statusEl.textContent = "Saving preference...";
    await sendClickFeedback({
      nl_atom: resolved.nl_atom,
      nl_index: resolved.nl_index,
      sql_atom: sqlText,
      model_name: modelName
    });
    statusEl.textContent = `Preference saved for "${resolved.nl_atom}".`;
    document.getElementById("runBtn").click();
  } catch (err) {
    statusEl.textContent = "Error.";
    alert(`Failed to save click feedback: ${err.message}`);
  }
}

function renderAlternatives(atom) {
  const alts = (atom.alternatives || []).filter(x => (x.text || "").toLowerCase() !== (atom.text || "").toLowerCase());
  if (!alts.length) {
    altAtomsRoot.innerHTML = `<div class="empty">No alternative atoms. All active models agree here.</div>`;
    return;
  }
  altAtomsRoot.innerHTML = "";
  alts.forEach(alt => {
    const box = document.createElement("div");
    box.className = "alt-item";
    box.innerHTML = `<div class="item-top"><span class="smalltag">${esc(alt.model)}</span><span class="badge visually-hidden">${esc(alt.colorTier)} · support ${alt.support}</span></div><div class="alt-main"><div class="sql-pill"><span>${esc(alt.text)}</span></div><button class="btn" type="button">Prefer this atom</button></div>`;
    const pill = box.querySelector(".sql-pill");
    setBlueSelectionFill(pill, supportFraction(alt.support, Object.keys(window.__lastSqls || {}).length));
    box.querySelector("button").addEventListener("click", () => {
      preferSqlAtom(alt.text, alt.model, atom);
    });
    altAtomsRoot.appendChild(box);
  });
}

function renderBestAtoms(payload) {
  bestAtoms = payload.best_atoms || [];
  extraAtoms = payload.extra_atoms || [];
  rebuildPairColors();
  resetNlChipColors();
  document.querySelectorAll("#sqlAtoms .chip").forEach((el, idx) => {
    const item = sqlItems[idx];
    if (!item) return;
    applyConfidenceFill(el, item.confidence, colorForSqlItem(item, idx));
  });
  renderBestHeader(payload);
  if (!bestAtoms.length) {
    bestAtomsRoot.innerHTML = `<div class="empty">No atoms returned.</div>`;
    return;
  }
  bestAtomsRoot.innerHTML = "";
  bestAtoms.forEach(atom => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `atom ${tier(atom.colorTier)}`;
    chip.dataset.id = atom.id;
    chip.innerHTML = `<span>${esc(atom.text)}</span>`;
    chip.title = `${atom.bucket} · support ${atom.support}`;
    const sqlItem = sqlItemForText(atom.text) || (payload.sql_items || []).find(item => item.text === atom.text);
    const linkedIdx = sqlItem?.primary_nl_index ?? -1;
    const confidence = supportFraction(atom.support, Object.keys(payload.sqls || {}).length);
    applyConfidenceFill(chip, confidence, colorForBestAtom(atom.text));
    chip.addEventListener("click", () => {
      clearSelectedSqlHighlights();
      selectedBestAtom = atom;
      chip.classList.add("selected");
      chip.classList.add("active");
      setBlueSelectionFill(chip, confidence);
      pickedAtomEl.textContent = `Selected (${atom.bucket}): "${atom.text}"`;
      renderTree(currentSqlTree, atom.text);
      renderAlternatives(atom);
    });
    bestAtomsRoot.appendChild(chip);
  });
  clearAtomSelection();
}

function renderExtraAtoms() {
  pickedAtomEl.textContent = "Showing extra atoms that appear in other models but not in the best SQL.";
  if (!extraAtoms.length) {
    altAtomsRoot.innerHTML = `<div class="empty">No extra atoms found.</div>`;
    return;
  }
  altAtomsRoot.innerHTML = "";
  extraAtoms.forEach(atom => {
    const box = document.createElement("div");
    box.className = "alt-item";

    const modelName = atom.sourceModel || atom.alternatives?.[0]?.model || atom.supportModels?.[0] || "Unknown";
    box.innerHTML = `
      <div class="item-top"><span class="smalltag">${esc(modelName)}</span><span class="badge visually-hidden">${esc(atom.colorTier)} · support ${atom.support}</span></div>
      <div class="alt-main"><div class="sql-pill"><span>${esc(atom.text)}</span></div><button class="btn" type="button">Prefer this atom</button></div>
    `;
    const pill = box.querySelector(".sql-pill");
    setBlueSelectionFill(pill, supportFraction(atom.support, Object.keys(window.__lastSqls || {}).length));

    box.querySelector("button").addEventListener("click", () => {
      preferSqlAtom(atom.text, modelName, selectedBestAtom);
    });

    altAtomsRoot.appendChild(box);
  });
}

function renderSqlList(sqls, scores = {}) {
  const root = document.getElementById("sqlList");
  const entries = Object.entries(sqls || {});
  if (!entries.length) {
    root.innerHTML = `<div class="empty">No SQL generated.</div>`;
    return;
  }
  root.innerHTML = entries.map(([model, sql]) => `<div class="sql-item"><div class="item-top"><div class="muted">${esc(model)}</div><span class="badge">S_final ${(scores[model]?.S_final || 0).toFixed(3)}</span></div><div class="sql-pill" style="white-space:normal">${esc(sql)}</div></div>`).join("");
}

async function renderTree(tree, selectedAtomText = null) {
  currentSqlTree = tree || null;
  if (!currentBestModel) {
    sqlTreeEl.innerHTML = `<div class="empty">No SQL tree available for this query.</div>`;
    return;
  }
  const spec = bestModelTreeSpec(currentBestModel);
  const highlightedNode = selectedAtomText ? spec.highlightMap[String(selectedAtomText)] : null;
  const lines = [
    '%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#efeaf8", "primaryBorderColor": "#c9c2dd", "primaryTextColor": "#374151", "lineColor": "#9aa3b2", "fontFamily": "Segoe UI, Tahoma, sans-serif", "fontSize": "13px"}}}%%',
    'flowchart TD'
  ];
  spec.nodes.forEach(node => {
    lines.push(`    ${node.id}["${mermaidEscape(node.label)}"]`);
  });
  spec.edges.forEach(([from, to]) => {
    lines.push(`    ${from} --> ${to}`);
  });
  if (highlightedNode) {
    lines.push(`    style ${highlightedNode} fill:#fdecec,stroke:#e02424,stroke-width:2px,color:#000`);
  }
  const mermaidCode = lines.join("\n");
  if (window.mermaid && typeof window.mermaid.render === "function") {
    try {
      if (!window.__mermaidInitDone) {
        window.mermaid.initialize({ startOnLoad: false, securityLevel: "loose", theme: "base", themeVariables: { primaryColor: "#efeaf8", primaryBorderColor: "#c9c2dd", primaryTextColor: "#374151", lineColor: "#9aa3b2", fontFamily: "Segoe UI, Tahoma, sans-serif", fontSize: "13px" } });
        window.__mermaidInitDone = true;
      }
      const renderId = `sqlTreeMermaid_${Date.now()}`;
      const result = await window.mermaid.render(renderId, mermaidCode);
      sqlTreeEl.innerHTML = `<div class="mermaid-wrap">${result.svg}</div>`;
      return;
    } catch (err) {
      console.error("Mermaid render failed", err);
    }
  }
  sqlTreeEl.innerHTML = `<pre class="empty" style="white-space:pre-wrap">${esc(mermaidCode)}</pre>`;
}

async function runQuery() {
  if (runBtn.disabled) return;

  let schema;
  try {
    schema = parseSchema();
  } catch (err) {
    setStatus("");
    alert(`Schema JSON is invalid: ${err.message}`);
    return;
  }

  const question = document.getElementById("questionInput").value.trim();
  if (!question) {
    setStatus("");
    alert("Enter a natural-language question.");
    return;
  }

  const active = activeModels();
  if (!active.length) {
    setStatus("");
    alert("Select at least one active model.");
    return;
  }

  bestSqlEl.textContent = "Generating...";
  clearHover();
  selectedNlIndex = null;
  setBusy(true);

  renderSchema(schema);
  const body = {
    question,
    schema_json: schema,
    enabled_models: active.map(model => model.id),
    beta: Number(document.getElementById("betaSlider").value),
    lambda_model_pref: Number(document.getElementById("lambdaSlider").value)
  };

  // Keep a staged "running" UI even when API answers come from cache instantly.
  const illusionMs = Math.max(2800, active.length * 750 + 1600);
  try {
    const [raw] = await Promise.all([
      fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      }).then(async res => {
        const data = await res.json().catch(async () => ({ error: await res.text() }));
        if (!res.ok) throw new Error(data.error || JSON.stringify(data));
        return data;
      }),
      playRunIllusion(active, illusionMs),
    ]);
    const payload = raw.sqls;
    window.__lastSqls = payload.sqls || {};
    currentBestModel = payload.best_model || null;

    renderPrefs(payload.model_pref_normalized || null);
    renderNlAtoms(payload);
    renderSqlAtoms(payload);
    renderBestAtoms(payload);
    renderSqlList(payload.sqls, payload.model_scores || {});
    renderTree(payload.sql_tree);
    bestSqlEl.textContent = payload.best_canon_sql || payload.best_sql || "No SQL generated.";
    const betaRaised = autoRaiseBetaAfterFirstRun();
    const failed = Object.entries(payload.errors || {}).map(([name, msg]) => `${name}: ${msg}`);
    const done = betaRaised ? "Done. Beta auto-updated for future runs." : "Done.";
    setStatus(failed.length ? `${done} Skipped ${failed.join(" | ")}` : done);
  } catch (err) {
    setStatus("Error.");
    bestSqlEl.textContent = "Run failed.";
    sqlTreeEl.innerHTML = `<div class="empty">Run failed: ${esc(err.message)}</div>`;
    document.getElementById("queryAtoms").innerHTML = `<div class="empty">Run failed.</div>`;
    document.getElementById("bestAtoms").innerHTML = `<div class="empty">Run failed.</div>`;
    altAtomsRoot.innerHTML = `<div class="empty">Run failed.</div>`;
    alert(`Run failed: ${err.message}`);
  } finally {
    setBusy(false);
  }
}

document.getElementById("runBtn").addEventListener("click", runQuery);
document.getElementById("extrasBtn").addEventListener("click", renderExtraAtoms);
document.getElementById("clearBtn").addEventListener("click", () => {
  selectedNlIndex = null;
  resetNlChipColors();
  clearAtomSelection();
});
document.getElementById("betaSlider").addEventListener("input", paintSliders);
document.getElementById("lambdaSlider").addEventListener("input", paintSliders);
document.getElementById("schemaJson").addEventListener("input", () => {
  try { renderSchema(parseSchema()); } catch { document.getElementById("schemaView").innerHTML = `<div class="empty">Schema preview will appear here when the JSON is valid.</div>`; document.getElementById("schemaLinks").innerHTML = ""; }
});
schemaSelectEl.addEventListener("change", async () => {
  try {
    await loadSchemaById(schemaSelectEl.value);
  } catch (err) {
    alert(`Failed to load schema: ${err.message}`);
  }
});
document.addEventListener("change", event => {
  if (event.target.matches("input[data-model]")) {
    const model = CATALOG.find(item => item.id === event.target.dataset.model);
    if (model) model.checked = event.target.checked;
    renderModelGroups();
    renderPrefs();
  }
});
document.getElementById("questionInput").value = "Show two older students who have two pets";

paintSliders();
renderModelGroups();
renderPrefs();
loadSchemaList().catch(err => {
  document.getElementById("schemaView").innerHTML = `<div class="empty">Failed to load Spider schemas: ${esc(err.message)}</div>`;
});
