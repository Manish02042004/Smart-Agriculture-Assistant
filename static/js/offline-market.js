
(function () {
  "use strict";

  var DATA_URL = "/static/offline/mandi_prices.json";
  var LIMIT = 100;

  var dataPromise = null;
  var serverReachable = true;


  function loadData() {
    if (!dataPromise) {
      dataPromise = fetch(DATA_URL, { cache: "force-cache" }).then(function (r) {
        if (!r.ok) throw new Error("price data not available");
        return r.json();
      });
    }
    return dataPromise;
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function money(value) {
    return Number(value).toFixed(2);
  }




  function search(bundle, commodity, state) {
    var cols = bundle.cols;
    var i = {
      state: cols.indexOf("state"),
      district: cols.indexOf("district"),
      market: cols.indexOf("market"),
      commodity: cols.indexOf("commodity"),
      variety: cols.indexOf("variety"),
      date: cols.indexOf("date"),
      min: cols.indexOf("min"),
      max: cols.indexOf("max"),
      modal: cols.indexOf("modal"),
    };

    commodity = (commodity || "").trim().toLowerCase();
    state = (state || "").trim();

    var matched = [];
    bundle.rows.forEach(function (row) {
      if (commodity && String(row[i.commodity]).toLowerCase().indexOf(commodity) === -1) {
        return;
      }
      if (state && String(row[i.state]) !== state) {
        return;
      }
      matched.push(row);
    });


    matched.sort(function (a, b) {
      var byDate = String(b[i.date]).localeCompare(String(a[i.date]));
      return byDate !== 0 ? byDate : b[i.modal] - a[i.modal];
    });

    return matched.slice(0, LIMIT).map(function (row) {
      return {
        state: row[i.state],
        district: row[i.district],
        market: row[i.market],
        commodity: row[i.commodity],
        variety: row[i.variety],
        arrival_date: row[i.date],
        min_price: row[i.min],
        max_price: row[i.max],
        modal_price: row[i.modal],
      };
    });
  }



  function renderRows(box, rows, bundle) {
    if (!rows.length) {
      box.appendChild(el("div", "notice notice-info",
        'No rows matched. Try a shorter commodity name such as "Rice" or ' +
        '"Paddy", or clear the state filter.'));
      return;
    }

    var wrap = el("div", "table-wrap");
    var table = el("table");

    var head = el("thead");
    var hr = el("tr");
    ["Arrival date", "Commodity", "Variety", "Market", "District", "State",
     "Min", "Max", "Modal", "Unit"].forEach(function (label) {
      hr.appendChild(el("th", null, label));
    });
    head.appendChild(hr);
    table.appendChild(head);

    var body = el("tbody");
    rows.forEach(function (row) {
      var tr = el("tr");
      var dateCell = el("td", "nowrap", row.arrival_date);
      tr.appendChild(dateCell);
      tr.appendChild(el("td", null, row.commodity));
      tr.appendChild(el("td", null, row.variety));
      tr.appendChild(el("td", null, row.market));
      tr.appendChild(el("td", null, row.district));
      tr.appendChild(el("td", null, row.state));
      tr.appendChild(el("td", null, money(row.min_price)));
      tr.appendChild(el("td", null, money(row.max_price)));
      var modal = el("td");
      modal.appendChild(el("strong", null, money(row.modal_price)));
      tr.appendChild(modal);
      tr.appendChild(el("td", "nowrap", bundle.unit));
      body.appendChild(tr);
    });
    table.appendChild(body);
    wrap.appendChild(table);
    box.appendChild(wrap);
  }

  function showError(message) {
    var box = document.getElementById("offlineMarketResult");
    if (!box) return;
    box.innerHTML = "";
    box.appendChild(el("div", "notice notice-error", message));
  }


  function showStatus(online) {
    var box = document.getElementById("marketStatus");
    if (!box) return;
    if (online) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    box.className = "notice notice-warn";
    box.textContent = "Offline: showing recorded prices.";
  }

  function setVisible(id, visible) {
    var node = document.getElementById(id);
    if (node) node.hidden = !visible;
  }



  function showLive() {
    setVisible("liveCropsSection", true);
    setVisible("marketSearchCard", false);
    setVisible("recordedSection", false);
  }

  function showRecorded() {
    setVisible("liveCropsSection", false);
    setVisible("marketSearchCard", true);
    setVisible("recordedSection", true);
  }


  function runOffline(form) {
    var commodity = (form.querySelector("[name='commodity']") || {}).value || "";
    var state = (form.querySelector("[name='state']") || {}).value || "";

    showRecorded();

    loadData().then(function (bundle) {
      var box = document.getElementById("offlineMarketResult");
      if (!box) return;
      box.innerHTML = "";
      renderRows(box, search(bundle, commodity, state), bundle);
    }).catch(function () {
      showError("Offline mode is not ready yet (the bundled prices could not be " +
                "loaded). Please reconnect and try again.");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var form = document.getElementById("marketForm");
    if (!form) return;



    fetch("/api/session", { method: "GET", cache: "no-store" })
      .then(function () {
        serverReachable = true;
        showStatus(true);
        showLive();
      })
      .catch(function () {
        serverReachable = false;
        showStatus(false);
        showRecorded();
      });

    form.addEventListener("submit", function (event) {
      if (serverReachable) return;
      event.preventDefault();
      runOffline(form);
    });
  });
})();
