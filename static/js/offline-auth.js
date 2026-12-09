
(function () {
  "use strict";

  var ACCOUNTS_KEY = "saa_offline_accounts";
  var SESSION_KEY = "saa_offline_session";
  var AUTH_PATHS = ["/login", "/signup", "/demo-login", "/demo-signup"];

  if (AUTH_PATHS.indexOf(window.location.pathname) === -1) return;

  var offlineReady = false;


  function readAccounts() {
    try {
      return JSON.parse(window.localStorage.getItem(ACCOUNTS_KEY)) || {};
    } catch (error) {
      return {};
    }
  }

  function writeAccounts(accounts) {
    try {
      window.localStorage.setItem(ACCOUNTS_KEY, JSON.stringify(accounts));
    } catch (error) {

    }
  }


  function hashPassword(password, salt) {
    var text = salt + "|" + password;
    if (window.crypto && window.crypto.subtle) {
      return window.crypto.subtle
        .digest("SHA-256", new TextEncoder().encode(text))
        .then(function (buffer) {
          var bytes = new Uint8Array(buffer);
          var out = "";
          for (var i = 0; i < bytes.length; i++) {
            out += ("0" + bytes[i].toString(16)).slice(-2);
          }
          return out;
        });
    }


    var h = 5381;
    for (var j = 0; j < text.length; j++) {
      h = ((h << 5) + h + text.charCodeAt(j)) | 0;
    }
    return Promise.resolve("simple:" + (h >>> 0).toString(16));
  }

  function makeSalt() {
    var bytes = new Uint8Array(16);
    if (window.crypto && window.crypto.getRandomValues) {
      window.crypto.getRandomValues(bytes);
    } else {
      for (var i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
    }
    var out = "";
    for (var k = 0; k < bytes.length; k++) out += ("0" + bytes[k].toString(16)).slice(-2);
    return out;
  }

  function makeUid() {
    return "local-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
  }


  function authForm() {
    var forms = document.querySelectorAll("form");
    for (var i = 0; i < forms.length; i++) {
      if (forms[i].querySelector('input[type="password"]')) return forms[i];
    }
    return null;
  }

  function fieldValue(form, name) {
    var input = form.querySelector('[name="' + name + '"]');
    return input ? String(input.value).trim() : "";
  }

  function isSignup() {
    return window.location.pathname.indexOf("signup") !== -1;
  }


  function messageBox() {
    var box = document.getElementById("authMessage");
    if (box) return box;

    var form = authForm();
    if (!form) return null;
    box = document.createElement("div");
    box.id = "authMessage";
    box.className = "notice is-hidden";
    form.parentNode.insertBefore(box, form);
    return box;
  }

  function say(text, kind) {
    var box = messageBox();
    if (!box) return;
    box.textContent = text;
    box.className = "notice notice-" + (kind || "info");
    box.classList.remove("is-hidden");
  }

  function clearMessage() {
    var box = document.getElementById("authMessage");
    if (box) box.classList.add("is-hidden");
  }


  function signUp(form) {
    var name = fieldValue(form, "fullName") || fieldValue(form, "name");
    var email = fieldValue(form, "email").toLowerCase();
    var passwordBox = form.querySelector('[name="password"]');
    var password = passwordBox ? passwordBox.value : "";
    var confirmBox = form.querySelector('[name="confirmPassword"]');


    if (!name) {
      say("Please enter your name.", "error");
      return;
    }
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
      say("That email address does not look right.", "error");
      return;
    }
    if (password.length < 6) {
      say("Please use a password with at least 6 characters.", "error");
      return;
    }
    if (confirmBox && confirmBox.value !== password) {
      say("The two passwords do not match. Please type them again.", "error");
      return;
    }

    var accounts = readAccounts();
    if (accounts[email]) {
      say("That email is already registered on this device. Try logging in instead.", "error");
      return;
    }

    var salt = makeSalt();
    hashPassword(password, salt).then(function (hash) {
      accounts[email] = { uid: makeUid(), name: name, email: email, salt: salt, hash: hash };
      writeAccounts(accounts);
      window.localStorage.setItem(
        SESSION_KEY,
        JSON.stringify({ uid: accounts[email].uid, name: name, email: email, mode: "offline" })
      );
      say("Account created on this device. Opening the app ...", "success");
      window.location.href = "/";
    });
  }

  function logIn(form) {
    var email = fieldValue(form, "email").toLowerCase();
    var passwordBox = form.querySelector('[name="password"]');
    var password = passwordBox ? passwordBox.value : "";

    if (!email || !password) {
      say("Please enter both your email and your password.", "error");
      return;
    }

    var account = readAccounts()[email];
    if (!account) {
      say(
        "No account for that email is saved on this device. Sign up here, or " +
        "connect to the internet to use your normal account.",
        "error"
      );
      return;
    }

    hashPassword(password, account.salt).then(function (hash) {
      if (hash !== account.hash) {
        say("That email and password do not match.", "error");
        return;
      }
      window.localStorage.setItem(
        SESSION_KEY,
        JSON.stringify({ uid: account.uid, name: account.name, email: account.email, mode: "offline" })
      );
      say("Logged in on this device. Opening the app ...", "success");
      window.location.href = "/";
    });
  }


  function enableOffline() {
    if (offlineReady) return;
    offlineReady = true;

    var form = authForm();
    if (!form) return;


    form.classList.remove("is-hidden");
    var submit = document.getElementById("authSubmit") || form.querySelector('button[type="submit"]');
    if (submit) submit.disabled = false;

    say(
      "You are offline. " + (isSignup()
        ? "You can create an account on this device; it stays in this browser."
        : "Log in with an account you created on this device."),
      "warn"
    );
  }




  document.addEventListener(
    "submit",
    function (event) {
      if (!offlineReady) return;
      var form = event.target;
      if (!form || !form.querySelector('input[type="password"]')) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      clearMessage();
      if (isSignup()) signUp(form);
      else logIn(form);
    },
    true
  );



  fetch("/api/session", { method: "GET", cache: "no-store" })
    .catch(function () { enableOffline(); });



  if (window.navigator && window.navigator.onLine === false) {
    enableOffline();
  }


  window.addEventListener("online", function () {
    offlineReady = false;
    clearMessage();
  });
})();
