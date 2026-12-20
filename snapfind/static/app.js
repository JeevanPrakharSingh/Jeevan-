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
  if ([502, 503, 504].includes(response.status) && !response.headers.get("content-type")?.includes("application/json")) {
    throw Object.assign(new Error("Server temporarily unavailable. Retry the failed photos."), {retryable:true});
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Request failed. Please try again.");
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
    if (!eventReady) el("status").textContent = "The organizer has not uploaded photos yet.";
  } catch (error) {
    el("eventName").textContent = error.message;
  }
  el("openCamera").disabled = !eventReady;
}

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
  events = (await api("/events")).events;
  el("statEvents").textContent = events.length;
  el("statPhotos").textContent = events.reduce((sum, item) => sum + item.total, 0);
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
  el("login").hidden = organizerSignedIn;
  el("manage").hidden = !organizerSignedIn;
  el("logout").hidden = !(show && organizerSignedIn);
  if (show && organizerSignedIn) {
    try { await refreshEvents(); }
    catch (error) { el("adminStatus").textContent = error.message; }
  }
}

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

async function uploadPhoto(destination, file, onRetry) {
  if (file.size > 50 * 1024 * 1024) throw new Error("Each photo must be 50 MiB or smaller.");
  let bytes;
  try {
    bytes = await file.arrayBuffer();
  } catch {
    throw new Error("This browser could not read the selected photo. Save a local copy and select it again in Chrome or Safari.");
  }
  // Detach the request body from the mobile photo picker's file handle.
  const photo = new Blob([bytes], {type:file.type || "application/octet-stream"});
  const body = new FormData();
  body.append("photo", photo, file.name);
  for (let attempt = 0; ; attempt++) {
    try {
      return await api(eventPath(destination) + "/photos", {method:"POST", body});
    } catch (error) {
      if (!error.retryable || attempt >= 2) throw error;
      onRetry(attempt + 1);
      await new Promise((resolve) => setTimeout(resolve, (attempt + 1) * 1500));
    }
  }
}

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
  el("progress").value = 0;
  el("progress").hidden = false;
  el("failures").hidden = true;
  el("failures").replaceChildren();
  for (const [index, file] of files.entries()) {
    el("uploadStatus").textContent = "Processing " + (index + 1) + "/" + files.length + " · " + file.name;
    try {
      const result = await uploadPhoto(destination, file, (retry) => {
        el("uploadStatus").textContent = "Retrying " + file.name + " · attempt " + (retry + 1) + "/3";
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
    }
    el("progress").value = ((index + 1) / files.length) * 100;
  }
  el("uploadStatus").textContent = uploaded + " saved · " + duplicates + " duplicates · " + failed.length + " failed" +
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
