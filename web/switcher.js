(() => {
  const routes = [
    { path: "/lab", label: "A · Lab Sheet" },
    { path: "/quiz", label: "B · Quiz" },
    { path: "/notebook", label: "C · Notebook" },
    { path: "/studio", label: "D · Split App" },
  ];
  const cur = window.location.pathname.replace(/\/$/, "") || "/";

  const bar = document.createElement("div");
  bar.id = "conceptSwitcher";
  bar.setAttribute("aria-label", "Switch UI concept");
  bar.style.cssText = [
    "position:fixed",
    "right:16px",
    "bottom:16px",
    "z-index:9999",
    "display:flex",
    "gap:4px",
    "padding:5px",
    "border-radius:999px",
    "background:rgba(20,20,20,0.92)",
    "backdrop-filter:blur(8px)",
    "box-shadow:0 8px 24px rgba(0,0,0,0.22)",
    "font-family:system-ui,-apple-system,sans-serif",
    "font-size:12px",
  ].join(";");

  routes.forEach((r) => {
    const a = document.createElement("a");
    a.href = r.path;
    a.textContent = r.label;
    const active = cur === r.path;
    a.style.cssText = [
      "padding:6px 11px",
      "border-radius:999px",
      "text-decoration:none",
      "font-weight:" + (active ? "600" : "500"),
      "background:" + (active ? "#ffffff" : "transparent"),
      "color:" + (active ? "#111111" : "#e5e7eb"),
      "white-space:nowrap",
    ].join(";");
    bar.append(a);
  });

  const hideBtn = document.createElement("button");
  hideBtn.textContent = "×";
  hideBtn.title = "Hide switcher";
  hideBtn.style.cssText =
    "border:none;background:transparent;color:#9ca3af;cursor:pointer;padding:0 7px;font-size:14px;line-height:1;";
  hideBtn.onclick = () => bar.remove();
  bar.append(hideBtn);

  const style = document.createElement("style");
  style.textContent = "@media print { #conceptSwitcher { display:none !important; } }";
  document.head.append(style);
  document.body.append(bar);
})();
