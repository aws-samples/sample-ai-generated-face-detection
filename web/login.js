/* eslint-env browser */
"use strict";

// The login page no longer carries any user database or HMAC signing
// key, and no longer computes the session token client-side.
// Credentials are submitted to the regional Session_Check_Lambda at
// /api/session-check (proxied through CloudFront so the cookie is
// bound to this domain) and the server returns Set-Cookie on success.

const SESSION_CHECK_URL = "/api/session-check";

const $ = (id) => document.getElementById(id);
const form = $("login-form");
const userEl = $("username");
const passEl = $("password");
const errorSlot = $("login-error-slot");
const submitBtn = $("login-submit");
const toggleBtn = $("toggle-password");

// Defensively clear any browser-injected values at load time. Some browsers
// ignore autocomplete="off" on password inputs, so we explicitly wipe the
// fields once the page is interactive.
function clearFields() {
  passEl.value = "";
  userEl.value = "";
}
clearFields();
window.addEventListener("pageshow", clearFields);

toggleBtn.addEventListener("click", () => {
  const show = passEl.type === "password";
  passEl.type = show ? "text" : "password";
  toggleBtn.classList.toggle("active", show);
  toggleBtn.setAttribute("aria-label", show ? "Hide password" : "Show password");
});

// Clear inline error as soon as the user edits either field.
[userEl, passEl].forEach((el) => el.addEventListener("input", clearError));

function clearError() {
  errorSlot.innerHTML = "";
  [userEl, passEl].forEach((el) => el.parentElement.classList.remove("invalid"));
}

function showError(msg) {
  errorSlot.innerHTML = `
    <div class="login-error" role="alert">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"
           stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <circle cx="12" cy="12" r="10"/>
        <line x1="12" y1="8" x2="12" y2="12"/>
        <line x1="12" y1="16" x2="12.01" y2="16"/>
      </svg>
      <span></span>
    </div>`;
  errorSlot.querySelector("span").textContent = msg;
  [userEl, passEl].forEach((el) => el.parentElement.classList.add("invalid"));
}

function safeNextTarget() {
  // Only permit same-origin relative paths in ?next=.
  const raw = new URLSearchParams(location.search).get("next") || "/";
  try {
    const url = new URL(raw, location.origin);
    if (url.origin !== location.origin) return "/";
    return url.pathname + url.search + url.hash;
  } catch {
    return "/";
  }
}

const submitDefaultHtml = submitBtn.innerHTML;

function setSubmitting(busy) {
  submitBtn.disabled = busy;
  submitBtn.innerHTML = busy
    ? '<span class="spinner"></span>Signing in…'
    : submitDefaultHtml;
}

async function postSessionCheck(username, password) {
  return fetch(SESSION_CHECK_URL, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const user = userEl.value.trim();
  const pass = passEl.value;
  if (!user || !pass) {
    showError("Please enter both a username and a password.");
    return;
  }

  setSubmitting(true);
  // Small deliberate delay makes the spinner feel intentional rather than flickery.
  await new Promise((r) => setTimeout(r, 150));

  let res;
  try {
    res = await postSessionCheck(user, pass);
  } catch (err) {
    console.error(err);
    setSubmitting(false);
    showError("Sign-in failed. Check your connection and try again.");
    return;
  }

  if (res.status === 200) {
    location.replace(safeNextTarget());
    return;
  }

  setSubmitting(false);

  if (res.status === 401) {
    showError("Incorrect username or password.");
    passEl.select();
  } else if (res.status === 429) {
    showError("Too many attempts. Wait a minute and try again.");
  } else if (res.status === 503) {
    showError("Sign-in is temporarily unavailable. Try again in a moment.");
  } else if (res.status === 400) {
    // Defensive — the form prevents empty submissions, but if a
    // malformed request slips through we still want a sensible
    // user-facing message.
    showError("Sign-in request was rejected. Try again.");
  } else {
    showError("Sign-in failed. Try again.");
  }
});
