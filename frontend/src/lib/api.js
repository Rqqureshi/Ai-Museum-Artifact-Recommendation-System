// Small helper around fetch(): every call goes to the Python API (same address).
async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(path, {
      credentials: "same-origin",
      headers: options.body ? { "Content-Type": "application/json" } : undefined,
      ...options,
      body: options.body ? JSON.stringify(options.body) : undefined,
    });
  } catch {
    throw new Error("Can't reach the Museum Explorer server. Make sure it is running (start_website.ps1), then try again.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.error || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  me: () => request("/api/me"),
  signup: (username, password, display_name) => request("/api/signup", { method: "POST", body: { username, password, display_name } }),
  profile: (display_name) => request("/api/profile", { method: "POST", body: { display_name } }),
  login: (username, password) => request("/api/login", { method: "POST", body: { username, password } }),
  logout: () => request("/api/logout", { method: "POST", body: {} }),
  feed: (filter, offset) => request(`/api/feed?filter=${filter}&offset=${offset}`),
  search: (q, mode, focus) =>
    request(`/api/search?q=${encodeURIComponent(q)}&mode=${mode}${focus ? `&focus=${focus}` : ""}`),
  artifact: (i) => request(`/api/artifact/${i}`),
  like: (index, like) => request("/api/like", { method: "POST", body: { index, like } }),
  history: () => request("/api/history"),
  clearHistory: () => request("/api/history", { method: "DELETE" }),
  likes: () => request("/api/likes"),
  photo: (image) => request("/api/photo", { method: "POST", body: { image } }),
  contribute: (data) => request("/api/contribute", { method: "POST", body: data }),
  contributions: () => request("/api/contributions"),
};

// Read a chosen file as a base64 data URL, shrinking big photos first (faster upload).
export function fileToDataUrl(file, max = 1600) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, max / Math.max(img.width, img.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(img.src);
      resolve(canvas.toDataURL("image/jpeg", 0.9));
    };
    img.onerror = () => reject(new Error("That file is not a photo we can read."));
    img.src = URL.createObjectURL(file);
  });
}
