
(function () {
  "use strict";

  var MODEL_URL = "/static/offline/crop_model.json";
  var META_URL = "/static/offline/meta.json";

  var modelPromise = null;
  var serverReachable = true;


  function loadModel() {
    if (!modelPromise) {
      modelPromise = Promise.all([
        fetch(MODEL_URL, { cache: "force-cache" }).then(function (r) {
          if (!r.ok) throw new Error("crop model not available");
          return r.json();
        }),
        fetch(META_URL, { cache: "force-cache" })
          .then(function (r) { return r.ok ? r.json() : {}; })
          .catch(function () { return {}; })
      ]).then(function (both) {
        return { model: both[0], meta: both[1] };
      });
    }
    return modelPromise;
  }




  function preprocess(values, model) {
    var out = [];
    var i, j, k;
    for (i = 0; i < model.numeric.length; i++) {
      var name = model.numeric[i];
      out.push((Number(values[name]) - model.mean[i]) / model.scale[i]);
    }
    for (j = 0; j < model.categorical.length; j++) {
      var cats = model.onehot[j];
      var at = cats.indexOf(values[model.categorical[j]]);
      for (k = 0; k < cats.length; k++) out.push(k === at ? 1 : 0);
    }
    return out;
  }





  function predict(vector, model) {
    var raw;
    var it, c, node, x, tree, j, w, s;

    if (model.kind === "linear") {
      raw = model.intercept.slice();
      for (c = 0; c < raw.length; c++) {
        w = model.coef[c];
        s = 0;
        for (j = 0; j < w.length; j++) s += w[j] * vector[j];
        raw[c] += s;
      }
    } else {
      raw = model.baseline.slice();
      for (it = 0; it < model.trees.length; it++) {
        var perClass = model.trees[it];
        for (c = 0; c < perClass.length; c++) {
          tree = perClass[c];
          node = 0;
          while (!tree.leaf[node]) {
            x = vector[tree.f[node]];
            node = (x <= tree.t[node]) ? tree.l[node] : tree.r[node];
          }
          raw[c] += tree.v[node];
        }
      }
    }

    var max = Math.max.apply(null, raw);
    var sum = 0;
    var probs = raw.map(function (v) { var e = Math.exp(v - max); sum += e; return e; });
    return probs.map(function (e) { return e / sum; });
  }



  function applyTemperature(probs, temperature) {
    if (!temperature || temperature <= 0) return probs;
    var scaled = probs.map(function (p) { return Math.log(Math.max(p, 1e-12)) / temperature; });
    var biggest = Math.max.apply(null, scaled);
    var sum = 0;
    var exp = scaled.map(function (s) { var e = Math.exp(s - biggest); sum += e; return e; });
    return exp.map(function (e) { return e / sum; });
  }



  function evaluateFit(crop, values, suitability) {
    var rule = (suitability && suitability.rules) ? suitability.rules[crop] : null;
    if (!rule) return { fit: "unknown", score: 1.0, reasons: [] };

    var penalties = suitability.penalties || {};
    var score = 1.0;
    var reasons = [];

    function miss(key, reason) {
      score -= (penalties[key] !== undefined ? penalties[key] : 0.1);
      reasons.push(reason);
    }

    if (rule.states.indexOf(values.State) === -1) {
      miss("state", "not normally grown in " + values.State);
    }
    if (rule.seasons.indexOf(values.Season) === -1) {
      miss("season", "usually a " + rule.seasons.join("/") + " crop, not " + values.Season);
    }
    if (rule.soil_types.indexOf(values.Soil_Type) === -1) {
      miss("soil_type", "not a typical soil for it (prefers " + rule.soil_types.join(", ") + ")");
    }
    if (rule.soil_textures.indexOf(values.Soil_Texture) === -1) {
      miss("soil_texture", "unusual soil texture for it (prefers " + rule.soil_textures.join(", ") + ")");
    }

    [["rainfall", "Rainfall_mm", " mm"],
     ["ph", "pH", ""],
     ["temperature", "Temperature_C", " degrees"]].forEach(function (entry) {
      var value = Number(values[entry[1]]);
      if (isNaN(value)) return;
      var band = rule[entry[0]];
      if (value < band[0] || value > band[1]) {
        reasons.push(entry[1] + " of " + value + entry[2] + " is outside its usual range (" +
                     Math.round(band[0]) + " to " + Math.round(band[1]) + entry[2] + ")");
        score -= (penalties[entry[0]] !== undefined ? penalties[entry[0]] : 0.1);
      }
    });

    score = Math.max(0, Math.round(score * 1000) / 1000);
    var good = (suitability.good_fit !== undefined) ? suitability.good_fit : 0.75;
    var fair = (suitability.fair_fit !== undefined) ? suitability.fair_fit : 0.45;
    var fit = score >= good ? "good" : (score >= fair ? "fair" : "poor");
    return { fit: fit, score: score, reasons: reasons };
  }

  function rankWithSuitability(model, probs, values, meta) {
    var suitability = (meta && meta.suitability) || null;
    var weights = (suitability && suitability.fit_weight) || { good: 1, fair: 0.65, poor: 0.3, unknown: 1 };
    var ranked = model.classes.map(function (crop, i) {
      var fit = evaluateFit(crop, values, suitability);
      var weight = (weights[fit.fit] !== undefined) ? weights[fit.fit] : 1;
      return {
        crop: crop,
        confidence: probs[i],
        fit: fit.fit,
        fit_score: fit.score,
        fit_reasons: fit.reasons,
        adjusted: probs[i] * weight
      };
    });
    ranked.sort(function (a, b) {
      if (b.adjusted !== a.adjusted) return b.adjusted - a.adjusted;
      return b.confidence - a.confidence;
    });
    return ranked;
  }


  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  var FIT_LABELS = { good: "Good fit", fair: "Fair fit", poor: "Weak fit", unknown: "Not enough data" };



  var LABELS = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "Temperature_C": "Temperature", "Humidity_%": "Humidity", "pH": "Soil pH",
    "Rainfall_mm": "Rainfall", "Elevation_m": "Elevation"
  };
  var UNITS = {
    "N": " kg/ha", "P": " kg/ha", "K": " kg/ha", "Temperature_C": " \u00b0C",
    "Humidity_%": "%", "pH": "", "Rainfall_mm": " mm", "Elevation_m": " m"
  };
  var METHOD = "Each input was swapped, one at a time, for its typical value " +
    "in the training data. The bar shows how many percentage points that input " +
    "added to (green) or took away from (red) this crop's confidence.";

  function formatValue(column, value) {
    return UNITS.hasOwnProperty(column) ? String(Number(value)) + UNITS[column] : String(value);
  }

  function labelFor(column) {
    return LABELS[column] || column.replace(/_/g, " ");
  }



  function explainCrop(model, values, reference, crop) {
    if (!reference) return null;
    var index = model.classes.indexOf(crop);
    if (index === -1) return null;

    function probsFor(inputs) {
      return applyTemperature(predict(preprocess(inputs, model), model), model.temperature);
    }

    var base = probsFor(values)[index];
    var effects = [];
    model.numeric.concat(model.categorical).forEach(function (column) {
      if (reference[column] === undefined) return;
      var changed = {};
      for (var key in values) if (values.hasOwnProperty(key)) changed[key] = values[key];
      changed[column] = reference[column];
      effects.push({ column: column, effect: base - probsFor(changed)[index] });
    });



    effects = effects.filter(function (e) { return Math.abs(e.effect) >= 0.005; });
    effects.sort(function (a, b) { return Math.abs(b.effect) - Math.abs(a.effect); });
    effects = effects.slice(0, 4);
    if (!effects.length) return null;

    var biggest = Math.max.apply(null, effects.map(function (e) { return Math.abs(e.effect); }));
    var items = effects.map(function (e) {
      return {
        label: labelFor(e.column),
        value: formatValue(e.column, values[e.column]),
        reference: formatValue(e.column, reference[e.column]),
        supports: e.effect > 0,
        impact_abs: Math.round(Math.abs(e.effect) * 1000) / 10,
        bar_pct: biggest ? Math.round(Math.abs(e.effect) / biggest * 1000) / 10 : 0
      };
    });

    var pushing = items.filter(function (i) { return i.supports; })
                       .map(function (i) { return i.label; });
    var against = items.filter(function (i) { return !i.supports; })
                       .map(function (i) { return i.label; });
    var parts = [];
    if (pushing.length) parts.push(pushing.slice(0, 2).join(" and ") + " nudged the answer towards " + crop);
    if (against.length) parts.push(against.slice(0, 2).join(" and ") + " pulled against it");
    return { items: items, summary: parts.length ? parts.join("; ") + "." : "", method: METHOD };
  }

  function renderExplanations(explanation) {
    var section = el("section", "section");
    section.appendChild(el("h2", null, "Why this crop"));
    if (explanation.summary) section.appendChild(el("p", null, explanation.summary));
    explanation.items.forEach(function (item) {
      var row = el("div", "bar-row");
      row.appendChild(el("span", "bar-label", item.label));
      var track = el("span", "bar-track");
      var fill = el("span", "bar-fill " + (item.supports ? "bar-supports" : "bar-against"));
      fill.style.width = item.bar_pct + "%";
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(el("span", "bar-value " + (item.supports ? "positive" : "negative"),
                         (item.supports ? "+" : "-") + item.impact_abs + "%"));
      section.appendChild(row);
      section.appendChild(el("p", "explain-detail",
        "you entered " + item.value + " \u2014 typical value is " + item.reference));
    });
    section.appendChild(el("p", "muted small", explanation.method));
    return section;
  }

  function renderResult(values, ranked, model, reference) {
    var box = document.getElementById("offlineCropResult");
    if (!box) return;
    box.innerHTML = "";

    box.appendChild(el("div", "notice notice-info",
      "Offline mode: the server could not be reached, so this result was worked " +
      "out in your browser using the same model."));

    var best = ranked[0];
    var card = el("div", "card card-highlight");
    var h = el("h2", null, "Recommended crop: " + best.crop);
    h.style.marginBottom = "0.3rem";
    card.appendChild(h);
    card.appendChild(el("p", null,
      "Model confidence: " + (best.confidence * 100).toFixed(1) + "%"));
    card.appendChild(el("p", null,
      "Agronomic fit: " + (FIT_LABELS[best.fit] || best.fit)));
    box.appendChild(card);

    if (best.fit_reasons && best.fit_reasons.length) {
      var note = el("div", "notice notice-warn");
      note.appendChild(el("strong", null, "Agronomic notes for " + best.crop + ":"));
      var ul = el("ul");
      ul.style.margin = "0.4rem 0 0 1.1rem";
      best.fit_reasons.forEach(function (reason) { ul.appendChild(el("li", null, reason)); });
      note.appendChild(ul);
      box.appendChild(note);
    }

    var explained = explainCrop(model, values, reference, best.crop);
    if (explained) box.appendChild(renderExplanations(explained));

    var section = el("section", "section");
    section.appendChild(el("h2", null, "Other options the model considered"));
    var wrap = el("div", "table-wrap");
    var table = el("table");
    var head = el("thead");
    var hr = el("tr");
    hr.appendChild(el("th", null, "Crop"));
    hr.appendChild(el("th", null, "Confidence"));
    hr.appendChild(el("th", null, "Agronomic fit"));
    head.appendChild(hr);
    table.appendChild(head);
    var body = el("tbody");
    ranked.slice(1, 4).forEach(function (item) {
      var tr = el("tr");
      tr.appendChild(el("td", null, item.crop));
      tr.appendChild(el("td", null, (item.confidence * 100).toFixed(1) + "%"));
      tr.appendChild(el("td", null, FIT_LABELS[item.fit] || item.fit));
      body.appendChild(tr);
    });
    table.appendChild(body);
    wrap.appendChild(table);
    section.appendChild(wrap);
    box.appendChild(section);

    box.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function showError(message) {
    var box = document.getElementById("offlineCropResult");
    if (!box) return;
    box.innerHTML = "";
    box.appendChild(el("div", "notice notice-error", message));
  }


  function runOffline(form) {
    var data = new FormData(form);
    var values = {};
    data.forEach(function (value, key) { values[key] = value; });

    loadModel().then(function (bundle) {


      var missing = [];
      bundle.model.numeric.concat(bundle.model.categorical).forEach(function (name) {
        if (!values[name]) missing.push(name);
      });
      if (missing.length) {
        showError("Please fill in every box before asking for a recommendation.");
        return;
      }
      var probs = applyTemperature(predict(preprocess(values, bundle.model), bundle.model),
                                   bundle.model.temperature);
      var ranked = rankWithSuitability(bundle.model, probs, values, bundle.meta);
      renderResult(values, ranked, bundle.model, bundle.meta && bundle.meta.reference);
    }).catch(function () {
      showError("Offline mode is not ready yet (the bundled model could not be " +
                "loaded). Please reconnect and try again.");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var form = document.getElementById("cropForm");
    if (!form) return;


    fetch("/api/session", { method: "GET", cache: "no-store" })
      .catch(function () { serverReachable = false; });

    form.addEventListener("submit", function (event) {


      if (serverReachable) return;
      event.preventDefault();
      runOffline(form);
    });
  });
})();
