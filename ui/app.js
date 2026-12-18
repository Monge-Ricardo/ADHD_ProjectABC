(() => {
  const form = document.getElementById("screening-form");
  const groupsContainer = document.getElementById("feature-groups");
  const btnSubmitSide = document.getElementById("btn-submit-side");
  const btnSubmitBottom = document.getElementById("btn-submit-bottom");
  const btnReset = document.getElementById("btn-reset");
  const errorBox = document.getElementById("error-box");
  const resultEmpty = document.getElementById("result-empty");
  const resultOutput = document.getElementById("result-output");
  const probValue = document.getElementById("prob-value");
  const gaugeFill = document.getElementById("gauge-fill");
  const gaugeThreshold = document.getElementById("gauge-threshold");
  const gaugeThresholdLabel = document.getElementById("gauge-threshold-label");
  const classificationBox = document.getElementById("classification-box");
  const classificationTitle = document.getElementById("classification-title");

  const FIXED_THRESHOLD = 0.3;
  let schema = null;

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function buildForm(groups) {
    groupsContainer.innerHTML = "";

    groups.forEach((group) => {
      const card = document.createElement("section");
      card.className = "group-card";

      const header = document.createElement("div");
      header.className = "group-header";
      header.innerHTML = `<h2>${group.title}</h2>`;
      card.appendChild(header);

      const grid = document.createElement("div");
      grid.className = "fields-grid";

      group.fields.forEach((field) => {
        const wrapper = document.createElement("div");
        wrapper.className = "field";

        const label = document.createElement("label");
        label.className = "field-label";
        label.setAttribute("for", `field-${field.name}`);
        label.textContent = field.label;
        wrapper.appendChild(label);

        if (field.type === "select") {
          const select = document.createElement("select");
          select.id = `field-${field.name}`;
          select.name = field.name;
          field.options.forEach((opt) => {
            const o = document.createElement("option");
            o.value = opt.value;
            o.textContent = opt.label;
            if (opt.value === field.default) o.selected = true;
            select.appendChild(o);
          });
          wrapper.appendChild(select);
        } else {
          const input = document.createElement("input");
          input.type = "number";
          input.id = `field-${field.name}`;
          input.name = field.name;
          input.step = "any";
          input.required = true;
          input.value = field.median;
          input.addEventListener("input", () => input.classList.remove("invalid"));
          wrapper.appendChild(input);
        }

        grid.appendChild(wrapper);
      });

      card.appendChild(grid);
      groupsContainer.appendChild(card);
    });
  }

  function applyPreset(presetKey) {
    if (!schema || !schema.presets[presetKey]) return;
    const values = schema.presets[presetKey].values;
    Object.entries(values).forEach(([key, val]) => {
      const el = document.getElementById(`field-${key}`);
      if (el) {
        el.value = val;
        el.classList.remove("invalid");
      }
    });
    clearError();
  }

  function collectFeatures() {
    const features = {};
    let firstInvalid = null;

    schema.groups.forEach((group) => {
      group.fields.forEach((field) => {
        const el = document.getElementById(`field-${field.name}`);
        const raw = el.value.trim();
        const num = Number(raw);
        if (raw === "" || Number.isNaN(num)) {
          el.classList.add("invalid");
          if (!firstInvalid) firstInvalid = { el, label: field.label };
        } else {
          el.classList.remove("invalid");
          features[field.name] = num;
        }
      });
    });

    if (firstInvalid) {
      firstInvalid.el.focus();
      throw new Error(`Ingresa un valor numérico válido en "${firstInvalid.label}".`);
    }
    return features;
  }

  function renderResult(data) {
    resultEmpty.classList.add("hidden");
    resultOutput.classList.remove("hidden");

    const pct = data.probability_pct.toFixed(2);
    probValue.textContent = `${pct}%`;

    const clamped = Math.max(0, Math.min(100, data.probability_pct));
    gaugeFill.style.width = `${clamped}%`;
    gaugeFill.classList.toggle("elevated", data.level === "elevated");

    classificationBox.classList.remove("elevated", "low");
    classificationBox.classList.add(data.level);
    classificationTitle.textContent = data.classification;
  }

  async function executePrediction() {
    if (!schema) return;
    clearError();

    let features;
    try {
      features = collectFeatures();
    } catch (err) {
      showError(err.message);
      return;
    }

    btnSubmitSide.disabled = true;
    btnSubmitBottom.disabled = true;
    btnSubmitSide.textContent = "Calculando...";
    btnSubmitBottom.textContent = "Calculando...";

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features, threshold: FIXED_THRESHOLD }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "No se pudo ejecutar la predicción.");
      }
      renderResult(data);
    } catch (err) {
      showError(err.message || "Error de conexión con el servidor local.");
    } finally {
      btnSubmitSide.disabled = false;
      btnSubmitBottom.disabled = false;
      btnSubmitSide.textContent = "Ejecutar predicción";
      btnSubmitBottom.textContent = "Ejecutar predicción";
    }
  }

  async function init() {
    try {
      const res = await fetch("/api/schema");
      if (!res.ok) throw new Error("No se pudo cargar el esquema del modelo.");
      schema = await res.json();

      gaugeThreshold.style.left = `${Math.round(FIXED_THRESHOLD * 100)}%`;
      gaugeThresholdLabel.textContent = `Umbral ${Math.round(FIXED_THRESHOLD * 100)}%`;

      buildForm(schema.groups);
    } catch (err) {
      showError(err.message || "Error inicializando la interfaz.");
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    executePrediction();
  });

  btnSubmitSide.addEventListener("click", executePrediction);
  btnReset.addEventListener("click", () => applyPreset("medianas"));

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.dataset.preset);
      executePrediction();
    });
  });

  init();
})();
