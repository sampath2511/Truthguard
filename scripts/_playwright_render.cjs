/**
 * Render all diagram SVGs to crisp PNGs or render the architecture HTML document to A4 PDF
 * using the workspace's installed Playwright Chromium runtime.
 *
 * Usage:
 *   node scripts/_playwright_render.cjs --svg-dir DOCUMENTS/architecture/diagrams
 *   node scripts/_playwright_render.cjs --html DOCUMENTS/architecture/document.html --pdf DOCUMENTS/TruthGuard_Low_Level_Architecture.pdf
 */

const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");

const repoRoot = path.resolve(__dirname, "..");
const pwPath = path.join(repoRoot, "frontend", "node_modules", "playwright");
const { chromium } = require(pwPath);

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

async function renderSvgDir(svgDir) {
  const absDir = path.resolve(svgDir);
  const files = fs
    .readdirSync(absDir)
    .filter((f) => f.toLowerCase().endsWith(".svg"))
    .sort();
  if (files.length === 0) {
    throw new Error(`No .svg files found in ${absDir}`);
  }

  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ deviceScaleFactor: 2 });
    for (const file of files) {
      const svgPath = path.join(absDir, file);
      const pngPath = path.join(absDir, file.replace(/\.svg$/i, ".png"));
      const svgContent = fs.readFileSync(svgPath, "utf-8");

      const vbMatch = svgContent.match(/viewBox="[\d.\-]+\s+[\d.\-]+\s+([\d.]+)\s+([\d.]+)"/i);
      const width = vbMatch ? Math.ceil(Number(vbMatch[1])) : 1200;
      const height = vbMatch ? Math.ceil(Number(vbMatch[2])) : 800;

      await page.setViewportSize({
        width: Math.max(400, width),
        height: Math.max(300, height),
      });

      const html = `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0;
    padding: 0;
    background: #ffffff;
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
  }
  svg {
    display: block;
    width: ${width}px;
    height: ${height}px;
  }
</style>
</head>
<body>${svgContent}</body>
</html>`;
      await page.setContent(html, { waitUntil: "load" });
      await page.screenshot({ path: pngPath, type: "png" });
      process.stdout.write(`Rendered PNG: ${pngPath} (${width}x${height} @2x)\n`);
    }
  } finally {
    await browser.close();
  }
}

async function renderPdf(htmlPath, pdfPath, footerLeftText) {
  const absHtml = path.resolve(htmlPath);
  const absPdf = path.resolve(pdfPath);
  fs.mkdirSync(path.dirname(absPdf), { recursive: true });

  const browser = await chromium.launch({ headless: true });
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    await page.goto(pathToFileURL(absHtml).href, { waitUntil: "load" });

    const leftLabel = footerLeftText || "TruthGuard Low-Level Architecture";
    const pdfOptions = {
      path: absPdf,
      format: "A4",
      printBackground: true,
      displayHeaderFooter: true,
      margin: {
        top: "16mm",
        bottom: "17mm",
        left: "13mm",
        right: "13mm",
      },
      headerTemplate: `<div style="font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.5pt; color: #64748b; width: 100%; padding: 0 13mm; display: flex; justify-content: space-between; border-bottom: 0.5pt solid #e2e8f0; padding-bottom: 3pt;"><span>TruthGuard — Low-Level Architecture Specification</span><span>Code- & DB-Derived Reference</span></div>`,
      footerTemplate: `<div style="font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.5pt; color: #64748b; width: 100%; padding: 0 13mm; display: flex; justify-content: space-between; border-top: 0.5pt solid #e2e8f0; padding-top: 3pt;"><span>${leftLabel}</span><span>Page <span class="pageNumber"></span> of <span class="totalPages"></span></span></div>`,
      outline: true,
      tagged: true,
    };

    try {
      await page.pdf(pdfOptions);
    } catch (err) {
      // Fallback if outline/tagged option isn't accepted by a Chromium build
      delete pdfOptions.outline;
      delete pdfOptions.tagged;
      await page.pdf(pdfOptions);
    }
    process.stdout.write(`Rendered PDF: ${absPdf}\n`);
  } finally {
    await browser.close();
  }
}

async function main() {
  const args = parseArgs(process.argv);
  if (args["svg-dir"]) {
    await renderSvgDir(args["svg-dir"]);
  } else if (args.html && args.pdf) {
    await renderPdf(args.html, args.pdf, args["footer-left"]);
  } else {
    throw new Error("Specify either --svg-dir <dir> or --html <file> --pdf <file>");
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
