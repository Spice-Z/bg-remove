const base = import.meta.env.BASE_URL;

export function siteNav(active: "remove" | "grayscale"): string {
  const home = base.endsWith("/") ? base : `${base}/`;
  const gray = `${home}grayscale.html`;
  return `
  <nav class="site-nav" aria-label="Site">
    <a href="${home}" class="${active === "remove" ? "active" : ""}">Background removal</a>
    <a href="${gray}" class="${active === "grayscale" ? "active" : ""}">Grayscale</a>
  </nav>`;
}
