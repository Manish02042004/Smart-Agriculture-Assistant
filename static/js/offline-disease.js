
(function () {
  "use strict";

  var MODEL_URL = "/static/offline/disease_mobilenetv2.onnx";
  var META_URL = "/static/offline/disease_meta.json";
  var ORT_MODULE_URL = "/static/vendor/onnxruntime/ort.wasm.min.mjs";
  var ORT_ASSETS_URL = "/static/vendor/onnxruntime/";

  var bundlePromise = null;
  var serverReachable = true;




  function loadBundle() {
    if (!bundlePromise) {
      bundlePromise = Promise.all([
        fetch(META_URL, { cache: "force-cache" }).then(function (r) {
          if (!r.ok) throw new Error("disease metadata not available");
          return r.json();
        }),
        fetch(MODEL_URL, { cache: "force-cache" }).then(function (r) {
          if (!r.ok) throw new Error("disease model not available");
          return r.arrayBuffer();
        }),
        import(ORT_MODULE_URL)
      ]).then(function (parts) {
        var meta = parts[0];
        var modelBuffer = parts[1];
        var ort = parts[2];



        ort.env.wasm.wasmPaths = ORT_ASSETS_URL;


        ort.env.wasm.numThreads = 1;

        return ort.InferenceSession.create(modelBuffer).then(function (session) {
          return { ort: ort, meta: meta, session: session };
        });
      });
    }
    return bundlePromise;
  }


  function loadBitmap(file) {
    if (window.createImageBitmap) {
      return createImageBitmap(file);
    }

    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () { resolve(img); URL.revokeObjectURL(url); };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error("Could not read that image."));
      };
      img.src = url;
    });
  }






  function preprocessView(bitmap, meta, resize, mirror) {
    var size = meta.image_size[0];
    var w = bitmap.width;
    var h = bitmap.height;

    var target = resize;
    var ow, oh;
    if (w <= h) {
      ow = target;
      oh = Math.round(h * target / w);
    } else {
      oh = target;
      ow = Math.round(w * target / h);
    }

    var canvas = document.createElement("canvas");
    canvas.width = ow;
    canvas.height = oh;
    var ctx = canvas.getContext("2d");
    if (mirror) {

      ctx.translate(ow, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(bitmap, 0, 0, ow, oh);


    var left = Math.round((ow - size) / 2);
    var top = Math.round((oh - size) / 2);
    left = Math.max(0, Math.min(left, ow - size));
    top = Math.max(0, Math.min(top, oh - size));

    var pixels = ctx.getImageData(left, top, size, size).data;
    var mean = meta.mean;
    var std = meta.std;
    var area = size * size;
    var chw = new Float32Array(3 * area);

    for (var i = 0; i < area; i++) {
      var r = pixels[i * 4] / 255;
      var g = pixels[i * 4 + 1] / 255;
      var b = pixels[i * 4 + 2] / 255;
      chw[i] = (r - mean[0]) / std[0];
      chw[area + i] = (g - mean[1]) / std[1];
      chw[2 * area + i] = (b - mean[2]) / std[2];
    }
    return chw;
  }



  function preprocessBatch(bitmap, meta) {
    var views = (meta.tta_views && meta.tta_views.length)
      ? meta.tta_views
      : [[256, false]];
    var size = meta.image_size[0];
    var area = size * size;
    var batch = new Float32Array(views.length * 3 * area);

    views.forEach(function (view, index) {
      var chw = preprocessView(bitmap, meta, view[0], view[1]);
      batch.set(chw, index * 3 * area);
    });
    return { data: batch, dims: [views.length, 3, size, size], count: views.length };
  }


  function softmax(logits) {
    var max = -Infinity;
    var i;
    for (i = 0; i < logits.length; i++) {
      if (logits[i] > max) max = logits[i];
    }
    var sum = 0;
    var out = new Array(logits.length);
    for (i = 0; i < logits.length; i++) {
      var e = Math.exp(logits[i] - max);
      out[i] = e;
      sum += e;
    }
    for (i = 0; i < out.length; i++) out[i] /= sum;
    return out;
  }




  function splitLabel(label) {
    var crop, disease;
    if (label.indexOf("___") !== -1) {
      var triple = label.split("___");
      crop = triple[0];
      disease = triple.slice(1).join("___");
    } else if (label.indexOf("_") !== -1) {
      var at = label.indexOf("_");
      crop = label.slice(0, at);
      disease = label.slice(at + 1);
    } else {
      crop = label;
      disease = "Unknown";
    }
    return {
      crop: crop.trim(),
      disease: disease.replace(/_/g, " ").trim()
    };
  }



  function allowedIndices(labels, crop) {
    var all = labels.map(function (_, i) { return i; });
    if (!crop) return all;
    var wanted = String(crop).trim().toLowerCase();
    var scope = labels.reduce(function (acc, label, i) {
      if (splitLabel(label).crop.toLowerCase() === wanted) acc.push(i);
      return acc;
    }, []);
    return scope.length ? scope : all;
  }

  function buildResult(probabilities, labels, meta, viewChoices, crop) {
    var allowed = allowedIndices(labels, crop);
    var ranked = allowed
      .map(function (i) { return { label: labels[i], confidence: probabilities[i] }; })
      .sort(function (a, b) { return b.confidence - a.confidence; });

    var best = ranked[0];
    var parts = splitLabel(best.label);
    var confidence = best.confidence;
    var healthy = parts.disease.toLowerCase() === "healthy";



    var winnerIndex = labels.indexOf(best.label);
    var agreement = (viewChoices && viewChoices.length)
      ? viewChoices.filter(function (c) { return c === winnerIndex; }).length / viewChoices.length
      : 1;
    var margin = ranked.length > 1 ? ranked[0].confidence - ranked[1].confidence : 1;

    var lowConfidence = confidence < (meta.confidence_threshold || 0.55);
    var closeCall = margin < (meta.margin_threshold || 0.10);
    var viewsSplit = agreement < (meta.agreement_threshold || 0.75);

    return {
      crop: parts.crop,
      disease: parts.disease,
      isHealthy: healthy,
      confidence: confidence,
      margin: margin,
      agreement: agreement,
      uncertain: lowConfidence || closeCall || viewsSplit,
      topK: ranked.slice(0, 3).map(function (item) {
        var split = splitLabel(item.label);
        return {
          crop: split.crop,
          disease: split.disease,
          confidence: item.confidence
        };
      })
    };
  }


  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function addSection(box, title, body) {
    var section = el("section", "section");
    section.appendChild(el("h2", null, title));
    section.appendChild(el("p", null, body));
    box.appendChild(section);
  }

  function renderResult(file, result, meta) {
    var box = document.getElementById("offlineDiseaseResult");
    if (!box) return;
    box.innerHTML = "";

    box.appendChild(el("div", "notice notice-info",
      "Offline mode: the server could not be reached, so this result was worked " +
      "out in your browser using the same model."));


    var photoSection = el("section", "section");
    photoSection.appendChild(el("h2", null, "Your photo"));
    var img = el("img", "leaf-photo");
    img.alt = "The leaf photo you selected";
    var objectUrl = URL.createObjectURL(file);
    img.src = objectUrl;
    img.onload = function () { URL.revokeObjectURL(objectUrl); };
    photoSection.appendChild(img);
    box.appendChild(photoSection);

    if (result.uncertain) {
      box.appendChild(el("div", "notice notice-warn",
        "The model is only " + (result.confidence * 100).toFixed(1) +
        "% confident, which is low. This photo may not be a clear leaf from one " +
        "of the supported crops (Corn, Potato, Rice, Sugarcane, Wheat). Treat the " +
        "answer as unreliable and try a close-up photo of a single leaf."));
    }

    var card = el("div", "card" + (result.uncertain ? "" : " card-highlight"));
    var heading = el("h2", null, result.crop + " \u2014 " +
      (result.isHealthy ? "healthy leaf" : result.disease));
    heading.style.marginBottom = "0.3rem";
    card.appendChild(heading);
    var confLine = el("p", null,
      "Confidence: " + (result.confidence * 100).toFixed(1) + "%");
    confLine.style.marginBottom = "0";
    card.appendChild(confLine);
    box.appendChild(card);

    var key = result.crop.toLowerCase() + "|" +
      result.disease.toLowerCase().replace(/ /g, "_");
    var info = (meta.info && meta.info[key]) || null;

    if (!result.uncertain && info) {
      addSection(box, "What you may see on the plant (symptoms)", info.symptoms);
      addSection(box, "Prevention", info.prevention);

      var mgmt = el("section", "section");
      mgmt.appendChild(el("h2", null, "General management"));
      mgmt.appendChild(el("p", null, info.management));
      mgmt.appendChild(el("div", "notice notice-warn",
        "This is general crop-management advice only. For a chemical treatment, " +
        "ask your local agriculture officer or KVK."));
      box.appendChild(mgmt);
    }


    var guessSection = el("section", "section");
    guessSection.appendChild(el("h2", null, "Next best guesses"));
    var wrap = el("div", "table-wrap");
    var table = el("table");
    var head = el("thead");
    var hr = el("tr");
    hr.appendChild(el("th", null, "Crop"));
    hr.appendChild(el("th", null, "Disease"));
    hr.appendChild(el("th", null, "Confidence"));
    head.appendChild(hr);
    table.appendChild(head);
    var body = el("tbody");
    result.topK.forEach(function (item) {
      var tr = el("tr");
      tr.appendChild(el("td", null, item.crop));
      tr.appendChild(el("td", null, item.disease));
      tr.appendChild(el("td", null, (item.confidence * 100).toFixed(1) + "%"));
      body.appendChild(tr);
    });
    table.appendChild(body);
    wrap.appendChild(table);
    guessSection.appendChild(wrap);
    box.appendChild(guessSection);

    box.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function showError(message) {
    var box = document.getElementById("offlineDiseaseResult");
    if (!box) return;
    box.innerHTML = "";
    box.appendChild(el("div", "notice notice-error", message));
  }




  function detectCrop(labels, probabilities) {
    var totals = {};
    labels.forEach(function (label, i) {
      var name = splitLabel(label).crop;
      totals[name] = (totals[name] || 0) + probabilities[i];
    });
    var best = null;
    Object.keys(totals).forEach(function (name) {
      if (best === null || totals[name] > totals[best]) best = name;
    });
    return best;
  }


  function runOffline(form) {
    var input = form.querySelector('input[type="file"]');
    var file = input && input.files && input.files[0];
    if (!file) {
      showError("Please choose a leaf photo first.");
      return;
    }

    loadBundle().then(function (bundle) {
      return loadBitmap(file).then(function (bitmap) {
        var prep = preprocessBatch(bitmap, bundle.meta);
        var tensor = new bundle.ort.Tensor("float32", prep.data, prep.dims);
        return bundle.session.run({ input: tensor }).then(function (outputs) {
          var logits = outputs.logits.data;
          var labels = bundle.meta.labels;
          var nClasses = labels.length;
          var nViews = prep.count;
          var v, c;


          var probabilities = new Array(nClasses).fill(0);
          for (v = 0; v < nViews; v++) {
            var row = softmax(logits.subarray(v * nClasses, (v + 1) * nClasses));
            for (c = 0; c < nClasses; c++) probabilities[c] += row[c];
          }
          for (c = 0; c < nClasses; c++) probabilities[c] /= nViews;


          var crop = detectCrop(labels, probabilities);
          var allowed = allowedIndices(labels, crop);



          var viewChoices = [];
          for (v = 0; v < nViews; v++) {
            var row2 = softmax(logits.subarray(v * nClasses, (v + 1) * nClasses));
            var bestAt = allowed[0];
            for (var a = 0; a < allowed.length; a++) {
              if (row2[allowed[a]] > row2[bestAt]) bestAt = allowed[a];
            }
            viewChoices.push(bestAt);
          }

          renderResult(file,
            buildResult(probabilities, labels, bundle.meta, viewChoices, crop),
            bundle.meta);
        });
      });
    }).catch(function (error) {
      showError("Offline mode could not run (" +
        (error && error.message ? error.message : "unknown error") +
        "). Please reconnect and try again.");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var form = document.getElementById("diseaseForm");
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
