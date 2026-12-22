/**
 * Render the 5-page A4 landscape architecture summary HTML to PDF and check per-page overflow.
 *
 * Usage:
 *   node scripts/_playwright_summary.cjs --html docs/architecture/summary.html --pdf docs/TruthGuard_Architecture_5_pages.pdf --footer-left "..."
 */

const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");

const repoRoot = path.resolve(__dirname, "..");
const { chromium } = require(path.join(repoRoot, "frontend", "node_modules", "playwright"));

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i += 1) {
    const token = argv[i];
    if (token.startsWith("--")) {
      const key = token.slice(2);
      const val = argv[i + 1] && !argv[i + 1].startsWith("--") ? argv[++i] : "true";
      args[key] = val;
    }
  }
  return args;
}

async function main() {
  const args = parseArgs(process.argv);
  const absHtml = path.resolve(args.html);
  const absPdf = path.resolve(args.pdf);
  const footerLeft = args["footer-left"] || "TruthGuard Low-Level Architecture (5-Page Summary)";

  fs.mkdirSync(path.dirname(absPdf), { recursive: true });
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({
      viewport: { width: 1122, height: 794 },
    });
    await page.goto(pathToFileURL(absHtml).href, { waitUntil: "load" });
    await page.emulateMedia({ media: "print" });

    // Check DOM overflow inside each 186mm fixed page box before rendering PDF
    const overflows = await page.evaluate(() => {
      const sections = Array.from(document.querySelectorAll("section.page"));
      return sections.map((sec, idx) => ({
        page: idx + 1,
        id: sec.id || "",
        scrollHeight: sec.scrollHeight,
        clientHeight: sec.clientHeight,
        overflowPx: Math.max(0, sec.scrollHeight - sec.clientHeight),
        scrollWidth: sec.scrollWidth,
        clientWidth: sec.clientWidth,
        overflowX: Math.max(0, sec.scrollWidth - sec.clientWidth),
      }));
    });
    process.stdout.write(`DOM_OVERFLOW_CHECK=${JSON.stringify(overflows)}\n`);

    await page.pdf({
      path: absPdf,
      format: "A4",
      landscape: true,
      printBackground: true,
      displayHeaderFooter: true,
      margin: {
        top: "8mm",
        bottom: "11mm",
        left: "10mm",
        right: "10mm",
      },
      headerTemplate: `<div></div>`,
      footerTemplate: `<div style="font-family: 'Segoe UI', Arial, sans-serif; font-size: 8pt; color: #475569; width: 100%; padding: 0 10mm; display: flex; justify-content: space-between; border-top: 0.5pt solid #cbd5e1; padding-top: 2pt;"><span>${footerLeft}</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>`,
      outline: true,
    });
    process.stdout.write(`Rendered 5-page summary PDF: ${absPdf}\n`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
