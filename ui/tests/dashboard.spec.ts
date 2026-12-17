import { test, expect } from "@playwright/test";
for (const width of [1280, 375]) {
  test("inspect campaign and replay at " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    await page.goto("/");
    await expect(page.getByText("1 valid trial")).toBeVisible();
    await expect(page.getByText("Excluded · invalid overlap")).toBeVisible();
    await expect(page.locator(".stat b").nth(2)).toHaveText("10.0");
    await expect(
      page.locator(".plot svg.recharts-surface").first(),
    ).toBeVisible();
    await page.getByLabel("Filter trials").selectOption("2");
    const trial = page.getByRole("link", { name: "Trial 01" });
    await trial.focus();
    await trial.press("Enter");
    await expect(
      page.getByText("1.00 seconds of shared training"),
    ).toBeVisible();
    await expect(page.getByText("1,234,567")).toBeVisible();
    await expect(page.getByText("2,345")).toBeVisible();
    await expect(
      page.getByRole("row", { name: "Some tasks stalled (µs) —" }),
    ).toBeVisible();
    await page.getByRole("link", { name: "job-0" }).click();
    await expect(page.getByText(/Failed.*restart/)).toBeVisible();
    await expect(page.locator("tbody tr")).toHaveCount(2);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
    await page.goBack();
    await page.getByText("All trials").click();
    await expect(page.getByLabel("Filter trials")).toHaveValue("2");
    await page.getByRole("link", { name: "Experiments" }).click();
    await page.getByRole("searchbox").fill("job-0");
    await expect(page.locator("tbody tr")).toHaveCount(1);
  });
}

test("empty root and unreadable campaign", async ({ page }) => {
  await page.route("**/api/experiments", (route) =>
    route.fulfill({ json: [] }),
  );
  await page.goto("/");
  await expect(page.getByText("No matching artifacts")).toBeVisible();
  await page.unroute("**/api/experiments");
  await page.route("**/api/experiments/*", (route) =>
    route.fulfill({ status: 422 }),
  );
  await page.reload();
  await expect(page.getByRole("main").getByRole("alert")).toContainText(
    "Unable to read experiment data",
  );
  await page.unroute("**/api/experiments/*");
  await page.getByRole("button", { name: "Refresh" }).click();
  await expect(page.getByText("1 valid trial")).toBeVisible();
});
