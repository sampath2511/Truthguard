import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const BASE_URL = "http://localhost:3000";
const SCREENSHOTS_DIR = path.resolve("screenshots");
const FIXTURE_FILE = path.resolve("../truthguard/tests/fixtures/attendance_2022.txt");

fs.mkdirSync(SCREENSHOTS_DIR, { recursive: true });

const consoleErrors = [];
const pageErrors = [];

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
const page = await context.newPage();

page.on("console", (msg) => {
  if (msg.type() === "error") {
    consoleErrors.push(msg.text());
  }
});
page.on("pageerror", (err) => {
  pageErrors.push(err.message);
});

try {
  // 1. Upload page (/)
  await page.goto(`${BASE_URL}/`, { waitUntil: "networkidle" });
  await page.waitForSelector("h1:has-text('Ingest Document')");
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "upload.png"), fullPage: true });

  // 2. Documents page (/documents)
  await page.goto(`${BASE_URL}/documents`, { waitUntil: "networkidle" });
  await page.waitForSelector("table.tg-table tbody tr");
  const docRowCount = await page.locator("table.tg-table tbody tr").count();
  if (docRowCount < 4) {
    throw new Error(`Expected at least 4 documents, got ${docRowCount}`);
  }
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "documents.png"), fullPage: true });

  // 3. Claims page (/claims)
  await page.goto(`${BASE_URL}/claims`, { waitUntil: "networkidle" });
  await page.waitForSelector("table.tg-table tbody tr");
  const claimsText = await page.locator("table.tg-table").innerText();
  if (!claimsText.includes("75%") || !claimsText.includes("70%")) {
    throw new Error("Expected claims table to contain both 75% and 70% attendance values.");
  }
  // Click first claim row to open provenance side panel
  await page.locator("table.tg-table tbody tr").first().click();
  await page.waitForSelector("aside.side-panel");
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "claims.png"), fullPage: true });

  // 4. Conflicts page (/conflicts)
  await page.goto(`${BASE_URL}/conflicts`, { waitUntil: "networkidle" });
  await page.waitForSelector("article.conflict-card");
  const cardCount = await page.locator("article.conflict-card").count();
  if (cardCount < 1) {
    throw new Error(`Expected at least 1 supersession/conflict card, got ${cardCount}`);
  }
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "conflicts.png"), fullPage: true });

  // 5. Upload flow test with fixture .txt file (no real API key -> should show report or clear error, never blank/crash)
  await page.goto(`${BASE_URL}/`, { waitUntil: "networkidle" });
  await page.setInputFiles("input[type='file']", FIXTURE_FILE);
  await page.click("button[type='submit']");
  await page.waitForSelector("[data-testid='ingest-report'], .tg-error-box", { timeout: 15000 });
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "upload_result.png"), fullPage: true });

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    throw new Error(
      `Browser errors detected: consoleErrors=${JSON.stringify(consoleErrors)}, pageErrors=${JSON.stringify(pageErrors)}`
    );
  }

  console.log(
    JSON.stringify(
      {
        status: "ok",
        documents_rendered: docRowCount,
        conflict_cards_rendered: cardCount,
        console_errors: consoleErrors.length,
        page_errors: pageErrors.length,
        screenshots_saved: [
          "screenshots/upload.png",
          "screenshots/documents.png",
          "screenshots/claims.png",
          "screenshots/conflicts.png",
          "screenshots/upload_result.png",
        ],
      },
      null,
      2
    )
  );
} finally {
  await browser.close();
}
