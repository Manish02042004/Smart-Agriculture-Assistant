

(function () {
  "use strict";

  var form = document.getElementById("authForm");
  var messageBox = document.getElementById("authMessage");
  var submitButton = document.getElementById("authSubmit");
  var forgotButton = document.getElementById("forgotBtn");
  var auth = window.saaAuth || null;

  function showMessage(text, type) {
    if (!messageBox) return;
    messageBox.textContent = text;
    messageBox.className = "notice notice-" + (type || "info");
    messageBox.classList.remove("is-hidden");
  }

  function hideMessage() {
    if (messageBox) messageBox.classList.add("is-hidden");
  }

  function setBusy(busy) {
    if (submitButton) {
      submitButton.disabled = busy;
      submitButton.textContent = busy ? "Please wait..." : submitButton.dataset.label;
    }
  }




  if (!auth) {
    if (form) form.classList.add("is-hidden");
    if (forgotButton) forgotButton.classList.add("is-hidden");
    showMessage(
      "Login is not available yet. Add the Firebase web config to your " +
        ".env or .env.local file (see .env.example) and restart the app.",
      "warn"
    );
    return;
  }

  if (!form) return;

  var mode = form.dataset.mode;


  function friendlyError(error) {
    var code = (error && error.code) || "";
    if (code === "auth/email-already-in-use") return "That email is already registered. Try logging in instead.";
    if (code === "auth/invalid-email") return "That email address does not look right.";
    if (code === "auth/weak-password") return "Please choose a password with at least 6 characters.";
    if (code === "auth/user-not-found") return "No account found with that email. Please sign up first.";
    if (code === "auth/wrong-password" || code === "auth/invalid-credential") return "That email and password do not match.";
    if (code === "auth/too-many-requests") return "Too many attempts. Please wait a minute and try again.";
    if (code === "auth/network-request-failed") return "No internet connection. Logging in needs to be online.";
    if (code === "auth/missing-email") return "Type your email address first.";
    return (error && error.message) || "Something went wrong. Please try again.";
  }


  function startServerSession(user, redirectTo) {
    return user.getIdToken().then(function (idToken) {
      return fetch("/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ idToken: idToken, redirect: redirectTo }),
      });
    }).then(function (response) {
      return response.json().then(function (data) {
        return { status: response.status, data: data };
      });
    });
  }




  function sendVerificationEmail(user) {
    return user.sendEmailVerification().catch(function (error) {
      console.warn("The verification email could not be sent:", error);
    });
  }


  form.addEventListener("submit", function (event) {
    event.preventDefault();
    hideMessage();

    var email = document.getElementById("email").value.trim();
    var password = document.getElementById("password").value;
    var redirectTo = form.dataset.redirect || "/dashboard";


    if (mode === "signup") {
      var confirmBox = document.getElementById("confirmPassword");
      if (password.length < 6) {
        showMessage("Please choose a password with at least 6 characters.", "error");
        return;
      }
      if (confirmBox && confirmBox.value !== password) {
        showMessage("The two passwords do not match. Please type them again.", "error");
        return;
      }
    }

    setBusy(true);





    var action;
    if (mode === "signup") {
      var name = document.getElementById("fullName").value.trim();
      action = auth
        .createUserWithEmailAndPassword(email, password)
        .then(function (credential) {
          var newUser = credential && credential.user;
          if (!newUser) throw new Error("Sign up did not return an account. Please try again.");


          return newUser
            .updateProfile({ displayName: name })
            .then(function () {
              return sendVerificationEmail(newUser);
            })
            .then(function () {
              return newUser;
            });
        });
    } else {
      action = auth.signInWithEmailAndPassword(email, password).then(function (credential) {
        return (credential && credential.user) || auth.currentUser;
      });
    }

    action
      .then(function (user) {
        if (!user) throw new Error("Could not read the signed-in account. Please try again.");
        return startServerSession(user, redirectTo);
      })
      .then(function (outcome) {
        if (outcome && outcome.data && outcome.data.ok) {
          window.location.href = outcome.data.redirect || redirectTo;
        } else {
          var reason = (outcome && outcome.data && outcome.data.error) || "Could not start your session.";
          showMessage(reason, "error");
          setBusy(false);
        }
      })
      .catch(function (error) {
        showMessage(friendlyError(error), "error");
        setBusy(false);
      });
  });




  if (forgotButton) {
    forgotButton.addEventListener("click", function () {
      hideMessage();
      var email = document.getElementById("email").value.trim();
      if (!email) {
        showMessage("Type your email address in the box above, then press 'Forgot password?'.", "warn");
        return;
      }
      forgotButton.disabled = true;
      auth
        .sendPasswordResetEmail(email)
        .then(function () {
          showMessage(
            "Password reset link sent to " + email +
              ". Open it to choose a new password, then come back and log in.",
            "success"
          );
        })
        .catch(function (error) {
          showMessage(friendlyError(error), "error");
        })
        .then(function () {
          forgotButton.disabled = false;
        });
    });
  }

  if (submitButton) submitButton.dataset.label = submitButton.textContent;
})();
