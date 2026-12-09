
(function () {
  "use strict";

  var DATA_URL = "/static/offline/economics.json";

  var dataPromise = null;
  var serverReachable = true;


  function loadData() {
    if (!dataPromise) {
      dataPromise = fetch(DATA_URL, { cache: "force-cache" }).then(function (r) {
        if (!r.ok) throw new Error("economics data not available");
        return r.json();
      });
    }
    return dataPromise;
  }

  function round2(value) {
    return Math.round((value + Number.EPSILON) * 100) / 100;
  }

  function money(value) {
    return "Rs. " + Number(value).toFixed(2);
  }


  function readNumber(values, field, label, errors, minimum) {
    var raw = String(values[field] === undefined ? "" : values[field])
      .trim().replace(/,/g, "");
    if (raw === "") {
      errors.push(label + " is required.");
      return null;
    }
    var value = Number(raw);
    if (isNaN(value)) {
      errors.push(label + " must be a number (got '" + raw + "').");
      return null;
    }
    if (value < minimum) {
      errors.push(label + " cannot be less than " + minimum + ".");
      return null;
    }
    return value;
  }


  function calculate(values, data) {
    var errors = [];
    var crop = String(values.crop === undefined ? "" : values.crop).trim();

    if (data.supported_crops.indexOf(crop) === -1) {
      errors.push("Please choose a crop from the list.");
    }

    var area = readNumber(values, "area_acres", "Farm area (acres)", errors, 0.01);
    var yieldPerAcre = readNumber(values, "yield_per_acre",
      "Expected yield (quintals per acre)", errors, 0.01);
    var price = readNumber(values, "price_per_quintal",
      "Market price (Rs. per quintal)", errors, 0.01);

    var costs = {};
    data.cost_fields.forEach(function (item) {
      var raw = String(values[item.key] === undefined ? "" : values[item.key])
        .trim().replace(/,/g, "");
      if (raw === "") {
        costs[item.key] = 0;
        return;
      }
      var value = Number(raw);
      if (isNaN(value)) {
        errors.push(item.label + " cost must be a number (got '" + raw + "').");
        return;
      }
      if (value < 0) {
        errors.push(item.label + " cost cannot be negative.");
        return;
      }
      costs[item.key] = value;
    });

    if (errors.length) {
      return { ok: false, error: errors.join(" ") };
    }

    var totalCost = 0;
    Object.keys(costs).forEach(function (key) { totalCost += costs[key]; });
    totalCost = round2(totalCost);

    var revenue = round2(yieldPerAcre * price * area);
    var profit = round2(revenue - totalCost);
    var totalQuintals = yieldPerAcre * area;

    var costItems = data.cost_fields
      .filter(function (item) { return costs[item.key] > 0; })
      .map(function (item) {
        return { name: item.label, amount: round2(costs[item.key]) };
      });

    var breakEven = totalQuintals ? round2(totalCost / totalQuintals) : null;

    return {
      ok: true,
      label: "User-input estimate",
      crop: crop,
      area_acres: area,
      yield_per_acre: yieldPerAcre,
      price_per_quintal: price,
      total_quintals: round2(totalQuintals),
      cost_items: costItems,
      total_cost: totalCost,
      cost_per_acre: round2(totalCost / area),
      revenue: revenue,
      revenue_per_acre: round2(revenue / area),
      profit: profit,
      profit_per_acre: round2(profit / area),
      break_even_price: breakEven,
      is_profitable: profit > 0
    };
  }


  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function statBox(label, valueHtml, valueClass) {
    var box = el("div", "stat");
    box.appendChild(el("span", "label", label));
    var value = el("span", "value" + (valueClass ? " " + valueClass : ""));
    value.innerHTML = valueHtml;
    box.appendChild(value);
    return box;
  }

  function renderReference(box, ref) {
    if (!ref) return;

    var section = el("section", "section");
    var card = el("div", "card card-soft");
    card.appendChild(el("h2", null, "Verified government cost data for " + ref.crop));

    var source = el("p", "muted small");
    source.innerHTML = "Source: " + ref.source + "<br />Year: " + ref.crop_year +
      " &nbsp;|&nbsp; Unit: " + ref.unit + "<br />" + ref.note;
    card.appendChild(source);

    Object.keys(ref.states).forEach(function (state) {
      var figures = ref.states[state];
      card.appendChild(el("h3", "mt-2", state));

      var wrap = el("div", "table-wrap");
      var table = el("table");
      var body = el("tbody");

      function row(head, value) {
        var tr = el("tr");
        tr.appendChild(el("th", null, head));
        tr.appendChild(el("td", null, value));
        body.appendChild(tr);
      }

      if (figures.cost_a2_fl_per_hectare) {
        row("Cost A2+FL", figures.cost_a2_fl_per_hectare);
      }
      if (figures.total_cost_per_hectare) {
        row("Total cost (C2)", figures.total_cost_per_hectare);
      }
      if (figures.cost_of_production_a2_fl_per_quintal) {
        row("Cost of production A2+FL (Rs./quintal)",
            figures.cost_of_production_a2_fl_per_quintal);
      }
      if (figures.derived_yield_quintal_per_hectare) {
        var perAcre = Math.round(
          (figures.derived_yield_quintal_per_hectare / ref.hectare_to_acre) * 100) / 100;
        row("Implied yield", figures.derived_yield_quintal_per_hectare +
            " quintals per hectare (" + perAcre + " quintals per acre)");
      }

      table.appendChild(body);
      wrap.appendChild(table);
      card.appendChild(wrap);
    });

    card.appendChild(el("p", "muted small",
      "These are official per-hectare figures and are shown for reference only. " +
      "They are not automatically filled into your calculation, because the " +
      "money you actually spend on your own farm will differ."));
    section.appendChild(card);
    box.appendChild(section);
  }

  function renderResult(box, result) {
    var section = el("section", "section");

    var heading = el("h2", null, result.crop + " \u2014 expected profit: ");
    heading.style.marginBottom = "0.2rem";
    var amount = el("span", result.is_profitable ? "positive" : "negative");
    amount.textContent = money(result.profit);
    heading.appendChild(amount);

    var card = el("div", "card card-highlight");
    card.appendChild(heading);
    var note = el("p", "muted small");
    note.innerHTML = "Label: <strong>" + result.label + "</strong>. This is based " +
      "on the numbers <em>you</em> typed, so it is an estimate and not a market " +
      "guarantee.";
    card.appendChild(note);
    section.appendChild(card);

    var stats = el("div", "stat-grid");
    stats.appendChild(statBox("Total cost", money(result.total_cost)));
    stats.appendChild(statBox("Expected revenue", money(result.revenue)));
    stats.appendChild(statBox("Expected profit", money(result.profit),
      result.is_profitable ? "positive" : "negative"));
    stats.appendChild(statBox("Profit per acre", money(result.profit_per_acre)));
    section.appendChild(stats);

    var steps = el("section", "section");
    steps.appendChild(el("h2", null, "The calculation, step by step"));

    var t1 = el("div", "table-wrap");
    var tb1 = el("tbody");
    function factRow(head, value) {
      var tr = el("tr");
      tr.appendChild(el("th", null, head));
      tr.appendChild(el("td", null, value));
      tb1.appendChild(tr);
    }
    factRow("Farm area", result.area_acres + " acres");
    factRow("Expected yield", result.yield_per_acre + " quintals per acre");
    factRow("Total expected produce", result.total_quintals + " quintals");
    factRow("Market price", money(result.price_per_quintal) + " per quintal");
    factRow("Expected revenue", result.yield_per_acre + " \u00d7 " +
      result.price_per_quintal + " \u00d7 " + result.area_acres + " = " +
      money(result.revenue));
    var table1 = el("table");
    table1.appendChild(tb1);
    t1.appendChild(table1);
    steps.appendChild(t1);

    var t2 = el("div", "table-wrap");
    var table2 = el("table");
    var head2 = el("thead");
    var hr2 = el("tr");
    hr2.appendChild(el("th", null, "Cost item"));
    hr2.appendChild(el("th", null, "Amount (Rs.)"));
    head2.appendChild(hr2);
    table2.appendChild(head2);
    var tb2 = el("tbody");
    result.cost_items.forEach(function (item) {
      var tr = el("tr");
      tr.appendChild(el("td", null, item.name));
      tr.appendChild(el("td", null, item.amount.toFixed(2)));
      tb2.appendChild(tr);
    });
    var total = el("tr");
    total.appendChild(el("th", null, "Total cost"));
    total.appendChild(el("th", null, result.total_cost.toFixed(2)));
    tb2.appendChild(total);
    table2.appendChild(tb2);
    t2.appendChild(table2);
    steps.appendChild(t2);

    var t3 = el("div", "table-wrap");
    var table3 = el("table");
    var tb3 = el("tbody");
    function sumRow(head, value) {
      var tr = el("tr");
      tr.appendChild(el("th", null, head));
      tr.appendChild(el("td", null, value));
      tb3.appendChild(tr);
    }
    sumRow("Cost per acre", money(result.cost_per_acre));
    sumRow("Revenue per acre", money(result.revenue_per_acre));
    sumRow("Profit", money(result.revenue) + " \u2212 " + money(result.total_cost) +
      " = " + money(result.profit));
    if (result.break_even_price) {
      sumRow("Break-even price", money(result.break_even_price) +
        " per quintal (below this you make a loss)");
    }
    table3.appendChild(tb3);
    t3.appendChild(table3);
    steps.appendChild(t3);

    section.appendChild(steps);
    box.appendChild(section);
  }

  function showError(message) {
    var box = document.getElementById("offlineProfitResult");
    if (!box) return;
    box.innerHTML = "";
    box.appendChild(el("div", "notice notice-error", message));
  }


  function runOffline(form) {
    var data = new FormData(form);
    var values = {};
    data.forEach(function (value, key) { values[key] = value; });

    loadData().then(function (bundle) {
      var box = document.getElementById("offlineProfitResult");
      if (!box) return;
      box.innerHTML = "";

      var result = calculate(values, bundle);
      if (!result.ok) {
        showError("Could not calculate. " + result.error);
        return;
      }

      box.appendChild(el("div", "notice notice-info",
        "Offline mode: the server could not be reached, so this was worked out " +
        "in your browser."));

      renderReference(box, bundle.reference[result.crop]);
      renderResult(box, result);
      box.scrollIntoView({ behavior: "smooth", block: "start" });
    }).catch(function () {
      showError("Offline mode is not ready yet (the bundled calculator could not " +
                "be loaded). Please reconnect and try again.");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var form = document.getElementById("profitForm");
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
