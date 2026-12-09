
(function () {
  "use strict";

  var DATA_URL = "/static/offline/weather_cache.json";

  var dataPromise = null;
  var serverReachable = true;


  function loadData() {
    if (!dataPromise) {
      dataPromise = fetch(DATA_URL, { cache: "force-cache" }).then(function (r) {
        if (!r.ok) throw new Error("weather cache not available");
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

  function statBox(label, value) {
    var box = el("div", "stat");
    box.appendChild(el("span", "label", label));
    box.appendChild(el("span", "value", value));
    return box;
  }


  function renderForecast(days) {
    if (!days || !days.length) return null;

    var section = el("section", "section");
    section.appendChild(el("h2", null, "7-day forecast"));

    var wrap = el("div", "table-wrap");
    var table = el("table");
    var head = el("thead");
    var hr = el("tr");
    ["Day", "Condition", "Min", "Max", "Rain", "Chance"].forEach(function (text) {
      hr.appendChild(el("th", null, text));
    });
    head.appendChild(hr);
    table.appendChild(head);

    function cell(value, suffix) {
      return (value === null || value === undefined) ? "-" : value + suffix;
    }

    var body = el("tbody");
    days.forEach(function (day) {
      var tr = el("tr");
      tr.appendChild(el("td", null,
        day.weekday + (day.is_today ? " (today)" : "") + " " + day.date_label));
      tr.appendChild(el("td", null, day.condition));
      tr.appendChild(el("td", null, cell(day.temp_min_c, " \u00b0C")));
      tr.appendChild(el("td", null, cell(day.temp_max_c, " \u00b0C")));
      tr.appendChild(el("td", null, cell(day.rainfall_mm, " mm")));
      tr.appendChild(el("td", null, cell(day.rain_chance_pct, "%")));
      body.appendChild(tr);
    });
    table.appendChild(body);
    wrap.appendChild(table);
    section.appendChild(wrap);
    return section;
  }

  function renderReading(box, reading) {
    var card = el("div", "card card-highlight");

    var head = el("h2", null,
      reading.city + (reading.country ? ", " + reading.country : ""));
    head.style.marginBottom = "0.2rem";
    card.appendChild(head);

    if (reading.description) {
      card.appendChild(el("p", "muted small",
        reading.description.charAt(0).toUpperCase() + reading.description.slice(1)));
    }

    card.appendChild(el("div", "notice notice-warn",
      "Cached reading. Live weather needs the internet, which is not available " +
      "right now, so this is the last value this app saved for " + reading.city +
      " (" + reading.fetched_at_utc + "). It is NOT the current weather and may " +
      "be out of date."));

    var stats = el("div", "stat-grid");
    stats.appendChild(statBox("Temperature", reading.temperature_c + " \u00b0C"));
    stats.appendChild(statBox("Feels like", reading.feels_like_c + " \u00b0C"));
    stats.appendChild(statBox("Humidity", reading.humidity_pct + "%"));
    stats.appendChild(statBox("Wind speed", reading.wind_speed_ms + " m/s"));
    stats.appendChild(statBox("Rain (last hour)",
      reading.rainfall_mm !== null && reading.rainfall_mm !== undefined
        ? reading.rainfall_mm + " mm" : "not reported"));
    stats.appendChild(statBox("Annual rainfall (avg)",
      reading.annual_rainfall_mm !== null && reading.annual_rainfall_mm !== undefined
        ? reading.annual_rainfall_mm + " mm" : "not available"));
    stats.appendChild(statBox("Pressure", reading.pressure_hpa + " hPa"));
    card.appendChild(stats);

    box.appendChild(card);

    var forecastSection = renderForecast(reading.forecast);
    if (forecastSection) box.appendChild(forecastSection);
  }

  function showNotice(box, className, text) {
    box.innerHTML = "";
    box.appendChild(el("div", "notice " + className, text));
  }


  function runOffline(form) {
    var city = (form.querySelector("[name='city']") || {}).value || "";
    city = String(city).trim();

    if (!city) {
      showNotice(document.getElementById("offlineWeatherResult"),
        "notice-info", "Type a city or district above and press Get weather.");
      return;
    }

    loadData().then(function (cache) {
      var box = document.getElementById("offlineWeatherResult");
      if (!box) return;
      box.innerHTML = "";

      var reading = cache[city.toLowerCase()];
      if (!reading) {
        var names = Object.keys(cache).map(function (key) { return cache[key].city; });
        var hint = names.length
          ? " Saved readings exist for: " + names.join(", ") + "."
          : " No readings have been saved yet.";
        showNotice(box, "notice-warn",
          "No saved reading for \"" + city + "\" yet." + hint +
          " Live weather cannot be fetched offline.");
        return;
      }

      box.appendChild(el("p", "muted small",
        "Offline mode: the server could not be reached, so a saved reading is " +
        "shown below."));
      renderReading(box, reading);
      box.scrollIntoView({ behavior: "smooth", block: "start" });
    }).catch(function () {
      showNotice(document.getElementById("offlineWeatherResult"),
        "notice-error",
        "Offline mode is not ready yet (the bundled weather readings could not " +
        "be loaded). Please reconnect and try again.");
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var form = document.getElementById("weatherForm");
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
