const base = import.meta.env.BASE_URL;

export function siteNav(
  active: "remove" | "grayscale" | "outline",
): string {
  const home = base.endsWith("/") ? base : `${base}/`;
  const gray = `${home}grayscale.html`;
  const outline = `${home}people-outline.html`;
  return `
  <nav class="site-nav" aria-label="Site">
    <a href="${home}" class="${active === "remove" ? "active" : ""}">Background removal</a>
    <a href="${gray}" class="${active === "grayscale" ? "active" : ""}">Grayscale</a>
    <a href="${outline}" class="${active === "outline" ? "active" : ""}">People outline</a>
  </nav>`;
}
