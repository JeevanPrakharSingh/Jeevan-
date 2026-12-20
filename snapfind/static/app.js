"use strict";

const el = (id) => document.getElementById(id);
const eid = document.body.dataset.event;
const eventPath = (id) => "/events/" + encodeURIComponent(id);
let organizerSignedIn = document.body.dataset.admin === "yes";
let eventReady = false;
let stream;
let cameraRun = 0;
let active = "";
let selected = [];
let uploading = false;
let events = [];

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw Object.assign(new Error("Connection interrupted. Retry the failed photos."), {retryable:true});
  }
  if ((response.status >= 500 || response.status === 429) && !response.headers.get("content-type")?.includes("application/json")) {
    throw Object.assign(new Error("Server temporarily unavailable. Retry the failed photos."), {retryable:true});
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Object.assign(new Error(data.error || "Request failed. Please try again."), {status:response.status});
  return data;
}

function json(data) {
  return {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)};
}

async function loadGuest() {
  if (!eid) return;
  try {
    const info = await api(eventPath(eid));
    el("eventName").textContent = info.name;
    eventReady = info.ready;
    showGuest(info.guest);
    if (!eventReady) el("status").textContent = "The organizer has not uploaded photos yet.";
  } catch (error) {
    el("eventName").textContent = error.message;
  }
  el("openCamera").disabled = !eventReady;
}

let guestName = null;
function showGuest(name) {
  guestName = name;
  el("guestForm").hidden = !!name;
  el("guestKnown").hidden = !name;
  el("guestKnown").querySelector("span").textContent = name ? "Continuing as " + name + "." : "";
}
el("notMe").addEventListener("click", () => {
  stopCamera();
  showGuest(null);
  el("guestName").value = el("guestPhone").value = "";
  el("consent").checked = false;
  el("results").hidden = true;
  el("guestName").focus();
});

function stopCamera() {
  cameraRun++;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  el("video").srcObject = null;
  el("video").hidden = true;
  el("camera").classList.remove("live");
  el("hint").textContent = "Your selfie preview appears here";
  el("openCamera").hidden = false;
  el("openCamera").disabled = !eventReady;
  el("cancelCamera").hidden = true;
}

el("openCamera").addEventListener("click", async () => {
  if (!el("consent").checked) {
    el("status").textContent = "Tick the consent box first.";
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    el("status").textContent = "Open this link over HTTPS in Safari or Chrome to use your camera.";
    return;
  }
  if (!guestName) {
    el("openCamera").disabled = true;
    try {
      const saved = await api(eventPath(eid) + "/guest", json({name:el("guestName").value, phone:el("guestPhone").value, consent:true}));
      showGuest(saved.guest);
      el("status").textContent = "";
    } catch (error) {
      el("status").textContent = error.message;
      return;
    } finally {
      el("openCamera").disabled = !eventReady;
    }
  }
  const run = ++cameraRun;
  const modelReady = prepareBlinkModel();
  el("openCamera").hidden = true;
  el("cancelCamera").hidden = false;
  el("results").hidden = true;
  el("status").textContent = "Allow camera access when your browser asks.";
  try {
    const camera = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:"user"}, width:{ideal:960}},audio:false});
    if (run !== cameraRun) {
      camera.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = camera;
    const view = el("video");
    view.srcObject = stream;
    view.hidden = false;
    el("camera").classList.add("live");
    el("hint").textContent = "Keep your face inside the oval";
    await view.play();
    el("status").textContent = "Getting blink detection ready… (first time only)";
    const model = await modelReady;
    if (run !== cameraRun) return;
    await findByBlink(run, model);
  } catch (error) {
    if (run !== cameraRun) return;
    stopCamera();
    const cameraErrors = {
      NotAllowedError:"Camera access was denied. Allow it in your browser settings and try again.",
      NotFoundError:"No camera was found. Open the link on your phone.",
      NotReadableError:"The camera is busy. Close other camera apps and try again."
    };
    el("status").textContent = cameraErrors[error.name] || error.message;
  }
});

el("cancelCamera").addEventListener("click", () => {
  stopCamera();
  el("status").textContent = "";
});
window.addEventListener("pagehide", stopCamera);

// Copying to a canvas is cheap; JPEG encoding happens only once a blink is complete.
function snapshot() {
  const video = el("video");
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function jpeg(canvas) {
  return new Promise((resolve, reject) => canvas.toBlob((blob) => {
    if (blob) resolve(blob);
    else reject(new Error("Could not capture the camera frame."));
  }, "image/jpeg", 0.85));
}

const visionUrl = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21";
let blinkModel;
function prepareBlinkModel() {
  if (!blinkModel) {
    blinkModel = import(visionUrl + "/vision_bundle.mjs").then(async ({FaceLandmarker, FilesetResolver}) => {
      const files = await FilesetResolver.forVisionTasks(visionUrl + "/wasm");
      return FaceLandmarker.createFromOptions(files, {
        baseOptions:{modelAssetPath:"/models/face_landmarker.task"},
        runningMode:"VIDEO", numFaces:1, outputFaceBlendshapes:true
      });
    }).catch(() => {
      blinkModel = null;
      throw new Error("Blink detection could not load. Check your internet connection and try again.");
    });
    blinkModel.catch(() => {});
  }
  return blinkModel;
}

async function findByBlink(run, model) {
  const video = el("video");
  const prompt = "Look at the camera and blink once.";
  let ticket = null;
  let before = null, closed = null, lastVideoTime = -1;
  let deadline = performance.now() + 30000;
  el("status").textContent = prompt;
  while (run === cameraRun && performance.now() < deadline) {
    if (!ticket) ticket = await api(eventPath(eid) + "/challenge", {method:"POST"});
    await new Promise((resolve) => requestAnimationFrame(resolve));
    if (run !== cameraRun) return;
    if (!video.videoWidth || video.currentTime === lastVideoTime) continue;
    lastVideoTime = video.currentTime;
    const now = performance.now();
    const categories = model.detectForVideo(video, now).faceBlendshapes[0]?.categories;
    if (!categories) {
      before = closed = null;
      el("status").textContent = "Move your face into the oval.";
      continue;
    }
    if (el("status").textContent.startsWith("Move")) el("status").textContent = prompt;
    const left = categories.find((item) => item.categoryName === "eyeBlinkLeft").score;
    const right = categories.find((item) => item.categoryName === "eyeBlinkRight").score;
    if (Math.max(left, right) <= 0.33) {
      const frame = snapshot();
      if (closed && now - closed.time < 1200) {
        el("status").textContent = "Blink captured ✓ Finding your photos…";
        const body = new FormData();
        for (const blob of await Promise.all([before.frame, closed.frame, frame].map(jpeg))) {
          body.append("blink", blob, "blink.jpg");
        }
        if (run !== cameraRun) return;
        body.append("consent", "yes");
        body.append("challenge", ticket.challenge);
        const result = await api(eventPath(eid) + "/search", {method:"POST", body});
        if (run !== cameraRun) return;
        if (!result.waiting) {
          stopCamera();
          renderResults(result);
          return;
        }
        el("status").textContent = "Almost. Hold still in good light and blink again.";
        deadline = performance.now() + 30000;
        closed = null;
      }
      before = {frame, time:now};
      closed = null;
    } else if (!closed && before && now - before.time < 1000 && Math.min(left, right) >= 0.45) {
      closed = {frame:snapshot(), time:now};
    }
  }
  if (run !== cameraRun) return;
  throw new Error("No blink was seen. Face a light, remove glare from glasses and try again.");
}

function renderResults(result) {
  el("gallery").replaceChildren();
  el("maybe").replaceChildren();
  el("zip").action = "/result/" + result.token + "/zip";
  result.photos.forEach((photo) => {
    const path = "/result/" + result.token + "/" + photo.id;
    const tile = document.createElement("article");
    tile.className = "tile";
    const image = document.createElement("img");
    image.src = path;
    image.alt = photo.name;
    image.loading = "lazy";
    image.addEventListener("click", () => {
      el("lightboxImage").src = path;
      el("lightbox").showModal();
    });
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.name = "ids";
    checkbox.checked = photo.sure;
    checkbox.value = photo.id;
    checkbox.setAttribute("aria-label", "Select " + photo.name);
    const link = document.createElement("a");
    link.href = path + "?download=1";
    link.textContent = "Download";
    tile.append(image, checkbox, link);
    el(photo.sure ? "gallery" : "maybe").append(tile);
  });
  const sure = result.photos.filter((photo) => photo.sure).length;
  const total = result.photos.length;
  el("count").textContent = sure ? sure + (sure === 1 ? " photo of you" : " photos of you") : total ? "No certain matches" : "No matches found";
  el("maybeBlock").hidden = sure === total;
  el("selectAll").hidden = el("download").hidden = !total;
  el("results").hidden = false;
  updateSelected();
  el("status").textContent = total ? "" : "Try again with brighter light and a clear view of your face.";
  el("openCamera").textContent = "Scan again";
  if (total) el("results").scrollIntoView({behavior:"smooth"});
}

function updateSelected() {
  const count = el("zip").querySelectorAll("input[name=ids]:checked").length;
  el("download").textContent = "Download selected (" + count + ")";
  el("download").disabled = !count;
}
el("zip").addEventListener("change", updateSelected);
el("selectAll").addEventListener("click", () => {
  el("zip").querySelectorAll("input[name=ids]").forEach((box) => box.checked = true);
  updateSelected();
});

async function refreshEvents() {
  const info = await api("/events");
  events = info.events;
  el("temporary").hidden = info.permanent;
  el("statEvents").textContent = events.length;
  el("statPhotos").textContent = events.reduce((sum, item) => sum + item.total, 0);
  const filtered = el("filterEvent").value;
  el("filterEvent").replaceChildren(new Option("All events", ""), ...events.map((item) => new Option(item.name, item.id)));
  el("filterEvent").value = events.some((item) => item.id === filtered) ? filtered : "";
  el("events").replaceChildren(...events.map((item) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = uploading;
    button.setAttribute("aria-current", item.id === active);
    const name = document.createElement("span");
    name.textContent = item.name;
    const total = document.createElement("small");
    total.textContent = item.total + " photos";
    button.append(name, total);
    button.addEventListener("click", () => setEvent(item.id));
    row.append(button);
    return row;
  }));
  if (!events.some((item) => item.id === active)) active = "";
  showPanel();
}

function showPanel() {
  const current = events.find((item) => item.id === active);
  el("panel").hidden = !current;
  el("empty").hidden = !!current;
  if (!current) return;
  el("panelName").textContent = current.name;
  const url = new URL("/", location.origin);
  url.searchParams.set("event", current.id);
  el("link").value = url.href;
  el("whatsapp").href = "https://wa.me/?text=" + encodeURIComponent("Find your photos from " + current.name + ": " + url.href);
  const qr = eventPath(current.id) + "/qr.svg";
  if (el("qr").getAttribute("src") !== qr) el("qr").src = qr;
  el("qrDownload").href = qr + "?download=1";
  el("upload").disabled = !selected.length || uploading;
}

function setEvent(id) {
  active = id;
  el("uploadStatus").textContent = "";
  el("progress").hidden = true;
  el("failures").hidden = true;
  refreshEvents().catch((error) => el("adminStatus").textContent = error.message);
}

async function showOrganizer(show) {
  stopCamera();
  el("guest").hidden = show;
  el("organizer").hidden = !show;
  el("switch").textContent = show ? "Guest view" : "Organizer dashboard";
  document.body.classList.toggle("admin", show && organizerSignedIn);
  el("login").hidden = organizerSignedIn;
  el("manage").hidden = !organizerSignedIn;
  el("logout").hidden = !(show && organizerSignedIn);
  if (show && organizerSignedIn) {
    try { await refreshEvents(); await showView(view); }
    catch (error) { el("adminStatus").textContent = error.message; }
  }
}

let view = "overview";
let report;
async function showView(name) {
  view = name;
  el("overview").hidden = name !== "overview";
  el("eventsView").hidden = name !== "events";
  el("viewTitle").textContent = name === "overview" ? "Overview" : "Events";
  document.querySelectorAll("[data-view]").forEach((button) => button.setAttribute("aria-current", button.dataset.view === name));
  if (name === "overview") await loadReport();
}
document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () =>
  showView(button.dataset.view).catch((error) => el("adminStatus").textContent = error.message)));

async function loadReport() {
  const query = new URLSearchParams({event:el("filterEvent").value, days:el("filterDays").value});
  el("csv").href = "/analytics.csv?" + query;
  report = await api("/analytics?" + query);
  const totals = report.totals;
  el("kVisitors").textContent = totals.visitors;
  el("kVisits").textContent = totals.visits + " page visits";
  el("kScanned").textContent = totals.guests_scanned;
  el("kScans").textContent = totals.scans + " selfie scans";
  el("kDownloaded").textContent = totals.guests_downloaded;
  el("kDownloads").textContent = totals.downloads + " downloads";
  el("kPhotos").textContent = totals.photos_downloaded;
  el("kMobile").textContent = report.people ? Math.round(100 * report.mobile / report.people) + "% of guests on mobile" : "No guests yet";
  drawChart();
  fill("eventRows", report.events.map((item) => [item.name, item.visitors, item.guests_scanned, item.guests_downloaded, item.photos_downloaded]), "No guest activity in this period.");
  const labels = {visit:"Opened the page", scan:"Found photos", download:"Downloaded a photo", zip:"Downloaded a ZIP"};
  const when = (at) => new Date(at * 1000).toLocaleString("en-IN", {day:"2-digit", month:"short", hour:"2-digit", minute:"2-digit"});
  const describe = (item) => labels[item.kind] + (item.photos ? " (" + item.photos + ")" : "");
  fill("guestRows", report.guests.map((item) => {
    const details = document.createElement("details");
    const title = document.createElement("summary");
    title.textContent = item.name;
    details.append(title, ...item.actions.map((action) => {
      const line = document.createElement("small");
      line.textContent = when(action.at) + " · " + describe(action);
      return line;
    }));
    return [details, item.phone, item.event, when(item.last), item.found, item.downloaded];
  }), "No guest has signed in during this period.", 6);
  fill("recentRows", report.recent.map((item) => [
    when(item.at), item.event, item.guest || "Guest " + item.visitor, describe(item), item.mobile ? "Mobile" : "Computer"
  ]), "Nothing yet. Share a guest link to get started.");
}

function fill(id, rows, emptyText, columns = 5) {
  el(id).replaceChildren(...(rows.length ? rows : [[emptyText]]).map((cells) => {
    const row = document.createElement("tr");
    cells.forEach((value) => {
      const cell = document.createElement("td");
      cell.append(value instanceof Node ? value : String(value));
      if (!rows.length) cell.colSpan = columns;
      row.append(cell);
    });
    return row;
  }));
}

function drawChart() {
  const metric = el("metric").value;
  const unit = el("metric").selectedOptions[0].textContent.toLowerCase();
  const max = Math.max(...report.daily.map((day) => day[metric]), 0);
  const top = Math.max(4, Math.ceil(max / 4) * 4);
  el("yTop").textContent = top;
  el("yMid").textContent = top / 2;
  el("chart").setAttribute("aria-label", "Daily " + unit + " for the last " + report.daily.length + " days");
  el("chart").replaceChildren(...report.daily.map((day) => {
    const column = document.createElement("div");
    column.className = "column";
    column.tabIndex = 0;
    column.dataset.tip = day.date + ": " + day[metric] + " " + unit;
    column.setAttribute("aria-label", column.dataset.tip);
    const bar = document.createElement("i");
    bar.style.height = (100 * day[metric] / top) + "%";
    column.append(bar);
    return column;
  }));
  el("xFirst").textContent = report.daily[0].date;
  el("xLast").textContent = report.daily.at(-1).date;
  fill("dailyRows", report.daily.map((day) => [day.date, day.visitors, day.guests_scanned, day.guests_downloaded, day.photos_downloaded]), "");
}

el("metric").addEventListener("change", drawChart);
["filterEvent", "filterDays", "refresh"].forEach((id) => el(id).addEventListener(id === "refresh" ? "click" : "change", () =>
  loadReport().catch((error) => el("adminStatus").textContent = error.message)));

el("switch").addEventListener("click", () => showOrganizer(el("organizer").hidden));
el("logout").addEventListener("click", async () => {
  await api("/logout", {method:"POST"});
  location.reload();
});

el("login").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await api("/login", json({password:el("password").value}));
    organizerSignedIn = true;
    el("password").value = "";
    el("adminStatus").textContent = "";
    await showOrganizer(true);
  } catch (error) {
    el("adminStatus").textContent = error.message;
  }
});

el("create").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  try {
    const result = await api("/events", json({name:el("ename").value}));
    el("ename").value = "";
    el("adminStatus").textContent = "Event created.";
    setEvent(result.id);
    await showView("events");
  } catch (error) {
    el("adminStatus").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

el("copyLink").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(el("link").value);
    el("adminStatus").textContent = "Guest link copied.";
  } catch {
    el("link").select();
    el("adminStatus").textContent = "Copy the selected guest link.";
  }
});

el("deleteEvent").addEventListener("click", async () => {
  const current = events.find((item) => item.id === active);
  if (!current || !confirm("Delete “" + current.name + "” and its " + current.total + " photos? This cannot be undone.")) return;
  try {
    await api(eventPath(current.id), {method:"DELETE"});
    el("adminStatus").textContent = "Event deleted.";
    setEvent("");
  } catch (error) {
    el("adminStatus").textContent = error.message;
  }
});

function choose(list) {
  if (uploading) return;
  selected = Array.from(list).filter((file) => file.type.startsWith("image/") || /\.(jpe?g|jfif|mpo|png|webp|hei[cf]|avif|tiff?|bmp|gif)$/i.test(file.name));
  const bytes = selected.reduce((total, file) => total + file.size, 0);
  const size = bytes >= 1e9 ? (bytes / 1e9).toFixed(2) + " GB" : (bytes / 1e6).toFixed(1) + " MB";
  el("selection").textContent = selected.length ? selected.length + " photos · " + size : "No supported photos selected.";
  el("upload").textContent = "Upload and index photos";
  el("upload").disabled = !active || !selected.length;
}
["dragover", "dragleave", "drop"].forEach((type) => el("drop").addEventListener(type, (event) => {
  event.preventDefault();
  el("drop").classList.toggle("over", type === "dragover");
  if (type === "drop") choose(event.dataTransfer.files);
}));

["folder", "files"].forEach((id) => el(id).addEventListener("change", (event) => choose(event.target.files)));

const UPLOAD_LIMIT = 50 * 1024 * 1024;
const MAX_EDGE = 4096;
const RETRY_WAITS = [2, 5, 10, 20, 30, 30]; // seconds: long enough to outlast a free server restarting

// Shrinking big photos on this device keeps uploads quick and the server within its memory.
// Files the browser cannot decode (for example HEIC outside Safari) are sent unchanged.
async function prepareUpload(file) {
  if (!el("optimise").checked) return null;
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, {imageOrientation:"from-image"});
  } catch {
    return null;
  }
  try {
    const scale = Math.min(1, MAX_EDGE / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size <= 4 * 1024 * 1024) return null;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    const context = canvas.getContext("2d");
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    canvas.width = canvas.height = 0;
    return blob;
  } finally {
    bitmap.close();
  }
}

async function uploadPhoto(destination, file, onRetry) {
  let photo = await prepareUpload(file);
  let name = file.name;
  if (photo) {
    name = name.replace(/\.[^.]*$/, "") + ".jpg";
  } else {
    if (file.size > UPLOAD_LIMIT) throw new Error("Larger than 50 MB and this browser cannot shrink it. Export it as JPG.");
    let bytes;
    try {
      bytes = await file.arrayBuffer();
    } catch {
      throw new Error("This browser could not read the selected photo. Save a local copy and select it again.");
    }
    // Detach the request body from the mobile photo picker's file handle.
    photo = new Blob([bytes], {type:file.type || "application/octet-stream"});
  }
  const body = new FormData();
  body.append("photo", photo, name);
  for (let attempt = 0; ; attempt++) {
    try {
      return await api(eventPath(destination) + "/photos", {method:"POST", body});
    } catch (error) {
      if ((!error.retryable && error.status !== 503) || attempt >= RETRY_WAITS.length) throw error;
      onRetry(attempt + 1);
      await new Promise((resolve) => setTimeout(resolve, RETRY_WAITS[attempt] * 1000));
    }
  }
}

window.addEventListener("beforeunload", (event) => { if (uploading) event.preventDefault(); });

el("upload").addEventListener("click", async () => {
  if (!active || !selected.length || uploading) return;
  const destination = active;
  const files = selected;
  const failed = [];
  let uploaded = 0;
  let duplicates = 0;
  let withoutFaces = 0;
  uploading = true;
  const disabled = [el("upload"), el("folder"), el("files"), el("create").querySelector("button"), el("deleteEvent"), ...el("events").querySelectorAll("button")];
  disabled.forEach((control) => control.disabled = true);
  let stopped = "";
  let wakeLock;
  try { wakeLock = await navigator.wakeLock?.request("screen"); } catch {}
  el("progress").value = 0;
  el("progress").hidden = false;
  el("failures").hidden = true;
  el("failures").replaceChildren();
  for (const [index, file] of files.entries()) {
    el("uploadStatus").textContent = "Processing " + (index + 1) + "/" + files.length + " · " + file.name;
    try {
      const result = await uploadPhoto(destination, file, (retry) => {
        el("uploadStatus").textContent = "Server busy. Retrying " + file.name + " · attempt " + (retry + 1) + "/" + (RETRY_WAITS.length + 1);
      });
      if (result.duplicate) duplicates++;
      else {
        uploaded++;
        if (!result.faces) withoutFaces++;
      }
    } catch (error) {
      failed.push(file);
      if (failed.length <= 20) {
        const item = document.createElement("li");
        item.textContent = file.name + " · " + error.message;
        el("failures").append(item);
      }
      // A lost event or sign-in affects every remaining photo, so stop instead of failing each one.
      if (error.status === 403 || error.status === 404) {
        stopped = error.status === 403 ? "Upload stopped: sign in again, then retry."
          : "Upload stopped: the server restarted and this event no longer exists. Create it again.";
        failed.push(...files.slice(index + 1));
        break;
      }
    }
    el("progress").value = ((index + 1) / files.length) * 100;
  }
  wakeLock?.release().catch(() => {});
  el("uploadStatus").textContent = (stopped ? stopped + " " : "") + "Selected " + files.length + " · saved " + uploaded +
    " · already uploaded " + duplicates + " · failed " + failed.length +
    (withoutFaces ? " · " + withoutFaces + " saved without a detected face" : "");
  el("failures").hidden = !failed.length;
  selected = failed;
  el("selection").textContent = failed.length ? failed.length + " photos available to retry." : "Upload finished.";
  uploading = false;
  disabled.forEach((control) => control.disabled = false);
  el("upload").disabled = !failed.length;
  el("upload").textContent = failed.length ? "Retry failed photos" : "Upload and index photos";
  try { await refreshEvents(); }
  catch (error) { el("adminStatus").textContent = error.message; }
});

loadGuest();
if (eid) prepareBlinkModel();
else if (organizerSignedIn) showOrganizer(true);
