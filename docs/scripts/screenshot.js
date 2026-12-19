// Screenshots an HTML file at device scale factor 2: node screenshot.js page.html out.png width height
// Needs Playwright with Chromium (NODE_PATH may point to its node_modules).
const { chromium } = require('playwright');

(async () => {
  const [, , page_path, output, width, height] = process.argv;
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: +width, height: +height }, deviceScaleFactor: 2 });
  await page.goto('file://' + page_path);
  await page.waitForSelector('.js-plotly-plot');
  await page.waitForTimeout(1200);
  await page.screenshot({ path: output });
  await browser.close();
})();
