import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const BASE_URL = "http://localhost:3000";
const SCREENSHOTS_DIR = path.resolve("screenshots");
fs.mkdirSync(SCREENSHOTS_DIR, { recursive: true });

const consoleErrors = [];
const pageErrors = [];

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
const page = await context.newPage();

page.on("console", (msg) => {
  if (msg.type() === "error") {
    consoleErrors.push(msg.text());
  }
});
page.on("pageerror", (err) => pageErrors.push(err.message));

try {
  await page.goto(`${BASE_URL}/search`, { waitUntil: "networkidle", timeout: 30000 });

  // Wait for Backend health pill to settle
  await page.waitForFunction(
    () => document.body.innerText.includes("Backend connected") || document.body.innerText.includes("Backend offline"),
    { timeout: 15000 }
  );

  // Assert header LLM status pill and hover tooltip are completely absent
  const pillCount = await page.locator('[data-testid="llm-status-indicator"]').count();
  const tooltipCount = await page.locator('[data-testid="llm-status-tooltip"]').count();
  if (pillCount !== 0 || tooltipCount !== 0) {
    throw new Error(`Expected no LLM status pill/tooltip in header, found pill=${pillCount} tooltip=${tooltipCount}`);
  }
  const headerText = await page.locator("header.app-header").innerText();
  if (!headerText.includes("Backend connected")) {
    throw new Error(`Expected 'Backend connected' pill in header, got:\n${headerText}`);
  }

  const headerShot = path.join(SCREENSHOTS_DIR, "provider_disabled_tooltip.png");
  const liveHeaderShot = path.join(SCREENSHOTS_DIR, "ui_header_no_llm.png");
  await page.locator("header.app-header").screenshot({ path: headerShot });
  await page.locator("header.app-header").screenshot({ path: liveHeaderShot });

  // Visit real Claims page and verify no model/provider strings appear anywhere
  await page.goto(`${BASE_URL}/claims`, { waitUntil: "networkidle", timeout: 30000 });
  await page.waitForSelector("table.tg-table tbody tr", { timeout: 15000 });
  const claimsBodyLower = (await page.locator("body").innerText()).toLowerCase();
  for (const forbidden of ["gemini", "openrouter", "anthropic", "nemotron", "answered by:", "free backup model", "provider chain:"]) {
    if (claimsBodyLower.includes(forbidden)) {
      throw new Error(`Unexpected model/provider text '${forbidden}' found on Claims page`);
    }
  }
  const claimsShot = path.join(SCREENSHOTS_DIR, "ui_claims_no_llm.png");
  await page.screenshot({ path: claimsShot, fullPage: true });

  // Return to Search page and run live Ask against the backend and assert no model/provider info appears anywhere on screen
  await page.goto(`${BASE_URL}/search`, { waitUntil: "networkidle", timeout: 30000 });
  await page.fill("#search-question", "How many days of annual leave does a full-time employee get?");
  await page.getByRole("button", { name: "Ask", exact: true }).click();

  await page.locator('[data-testid="draft-answer-panel"]').waitFor({
    state: "visible",
    timeout: 180000,
  });

  const answeredByCount = await page.locator('[data-testid="answered-by-indicator"]').count();
  const freeBadgeCount = await page.locator('[data-testid="free-backup-badge"]').count();
  if (answeredByCount !== 0 || freeBadgeCount !== 0) {
    throw new Error(`Expected no answered-by or free-backup UI elements, got answeredBy=${answeredByCount} freeBadge=${freeBadgeCount}`);
  }

  const bodyLower = (await page.locator("body").innerText()).toLowerCase();
  for (const forbidden of ["gemini", "openrouter", "anthropic", "nemotron", "answered by:", "free backup model", "provider chain:"]) {
    if (bodyLower.includes(forbidden)) {
      throw new Error(`Unexpected model/provider text '${forbidden}' found in rendered UI`);
    }
  }

  const badgeShot = path.join(SCREENSHOTS_DIR, "free_backup_badge.png");
  const liveAskShot = path.join(SCREENSHOTS_DIR, "ui_ask_no_llm.png");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: badgeShot, fullPage: true });
  await page.screenshot({ path: liveAskShot, fullPage: true });

  console.log(
    JSON.stringify(
      {
        headerText: headerText.replace(/\s+/g, " ").trim(),
        llmPillCount: pillCount,
        answeredByCount,
        freeBadgeCount,
        screenshots: [headerShot, liveHeaderShot, claimsShot, badgeShot, liveAskShot],
        consoleErrors,
        pageErrors,
      },
      null,
      2
    )
  );

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    throw new Error(
      `Browser errors detected: console=${JSON.stringify(consoleErrors)} page=${JSON.stringify(pageErrors)}`
    );
  }
} finally {
  await browser.close();
}
