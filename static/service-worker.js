



var CACHE_NAME = "saa-shell-v26";









var PAGES_TO_CACHE = [
  "/login",
  "/signup",
  "/demo-login",
  "/demo-signup",
  "/offline",
  "/static/css/style.css",
  "/static/js/main.js",
  "/static/js/auth.js",
  "/static/js/firebase-client.js",
  "/static/js/offline-auth.js",
  "/static/js/offline-crop.js",
  "/static/js/offline-disease.js",
  "/static/js/offline-weather.js",
  "/static/js/offline-market.js",
  "/static/js/offline-profitability.js",
  "/static/img/favicon.svg",
  "/static/manifest.webmanifest"
];




function precache(cache, url) {
  return fetch(url, { credentials: "same-origin" })
    .then(function (response) {
      var wanted = new URL(url, self.location.origin).pathname;
      var landed = new URL(response.url).pathname;
      if (response.status === 200 && !response.redirected && wanted === landed) {
        return cache.put(url, response);
      }
    })
    .catch(function () {
      console.warn("Could not pre-cache", url);
    });
}


self.addEventListener("install", function (event) {
  event.waitUntil(
    caches.open(CACHE_NAME).then(function (cache) {

      return Promise.all(
        PAGES_TO_CACHE.map(function (url) {
          return precache(cache, url);
        })
      );
    })
  );
  self.skipWaiting();
});


self.addEventListener("activate", function (event) {
  event.waitUntil(
    caches.keys().then(function (names) {
      return Promise.all(
        names.map(function (name) {
          if (name !== CACHE_NAME) return caches.delete(name);
        })
      );
    })
  );
  self.clients.claim();
});


self.addEventListener("fetch", function (event) {
  var request = event.request;


  if (request.method !== "GET" || new URL(request.url).origin !== self.location.origin) {
    return;
  }


  var path = new URL(request.url).pathname;
  if (path.indexOf("/uploads/") === 0) {
    return;
  }




  if (path.indexOf("/api/") === 0) {
    return;
  }

  event.respondWith(
    fetch(request)
      .then(function (response) {







        var store = response && response.status === 200;
        if (store && request.mode === "navigate" && response.redirected) {
          store = false;
        }
        if (store) {
          var copy = response.clone();
          caches.open(CACHE_NAME).then(function (cache) {
            cache.put(request, copy);
          });
        }
        return response;
      })
      .catch(function () {

        return caches.match(request).then(function (saved) {
          if (saved) return saved;

          if (request.mode === "navigate") {
            return caches.match("/offline").then(function (info) {
              return info || new Response("Offline", { status: 503, statusText: "Offline" });
            });
          }
          return new Response("Offline", { status: 503, statusText: "Offline" });
        });
      })
  );
});






self.addEventListener("message", function (event) {
  var data = event.data || {};
  if (data.type !== "CACHE_APP_PAGES" || !Array.isArray(data.urls)) {
    return;
  }

  event.waitUntil(
    caches.open(CACHE_NAME).then(function (cache) {
      return Promise.all(
        data.urls.map(function (url) {
          return fetch(url, { credentials: "same-origin" })
            .then(function (response) {
              var wanted = new URL(url, self.location.origin).pathname;
              var landed = new URL(response.url).pathname;


              if (response.status === 200 && wanted === landed) {
                return cache.put(url, response);
              }
            })
            .catch(function () {

            });
        })
      );
    })
  );
});
