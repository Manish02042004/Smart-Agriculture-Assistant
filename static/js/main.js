


document.addEventListener("DOMContentLoaded", function () {
  var toggle = document.getElementById("navToggle");
  var links = document.getElementById("navLinks");

  if (toggle && links) {
    toggle.addEventListener("click", function () {
      var isOpen = links.classList.toggle("open");
      toggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
  }



  var cityBox = document.getElementById("cityInput");
  if (cityBox) {
    var saved = window.localStorage.getItem("saa_last_city");
    if (saved && !cityBox.value) {
      cityBox.value = saved;
    }
    cityBox.addEventListener("change", function () {
      window.localStorage.setItem("saa_last_city", cityBox.value.trim());
    });
  }
});




if ("serviceWorker" in navigator) {
  window.addEventListener("load", function () {
    navigator.serviceWorker.getRegistrations().then(function (registrations) {
      registrations.forEach(function (registration) {
        var active = registration.active || registration.installing || registration.waiting;
        if (active && active.scriptURL.indexOf("/static/service-worker.js") !== -1) {
          registration.unregister();
        }
      });
    });

    navigator.serviceWorker.register("/service-worker.js", { scope: "/" }).then(function () {



      var authPages = ["/login", "/signup", "/demo-login", "/demo-signup"];
      var signedIn = authPages.indexOf(window.location.pathname) === -1;
      if (!signedIn) return;

      var appPages = [
        "/", "/dashboard", "/history",
        "/crop-recommendation", "/disease-detection",
        "/weather", "/profitability", "/market-prices",

        "/offline",

        "/static/offline/crop_model.json", "/static/offline/meta.json",

        "/static/offline/disease_mobilenetv2.onnx", "/static/offline/disease_meta.json",
        "/static/vendor/onnxruntime/ort.wasm.min.mjs",
        "/static/vendor/onnxruntime/ort-wasm-simd-threaded.mjs",
        "/static/vendor/onnxruntime/ort-wasm-simd-threaded.wasm",

        "/static/vendor/firebase/firebase-app-compat.js",
        "/static/vendor/firebase/firebase-auth-compat.js",
        "/static/js/firebase-client.js",


        "/static/offline/weather_cache.json",
        "/static/offline/mandi_prices.json",
        "/static/offline/economics.json"
      ];
      navigator.serviceWorker.ready.then(function (registration) {
        if (registration.active) {
          registration.active.postMessage({ type: "CACHE_APP_PAGES", urls: appPages });
        }
      });
    }).catch(function (error) {
      console.warn("Offline caching is not active:", error);
    });
  });
}
