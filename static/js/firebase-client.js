

(function () {
  "use strict";

  var config = window.FIREBASE_CONFIG || {};
  var configured = !!(config.apiKey && config.authDomain && config.projectId && config.appId);

  window.saaFirebaseReady = configured;

  if (!configured || typeof firebase === "undefined") return;

  try {


    if (!firebase.apps || !firebase.apps.length) {
      firebase.initializeApp(config);
    }
    var auth = firebase.auth();



    auth.setPersistence(firebase.auth.Auth.Persistence.LOCAL).catch(function () {

    });

    window.saaAuth = auth;
  } catch (error) {
    console.warn("Firebase could not start:", error);
    return;
  }



  var logoutLink = document.getElementById("logoutLink");
  if (logoutLink) {
    logoutLink.addEventListener("click", function (event) {
      event.preventDefault();
      window.saaAuth
        .signOut()
        .catch(function () {

        })
        .then(function () {
          window.location.href = logoutLink.href;
        });
    });
  }



})();
