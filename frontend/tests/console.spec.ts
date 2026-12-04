import { test, expect } from "@playwright/test";

test("road and cabin inference, controls and junction calibration", async ({
  page,
}) => {
  const failures: string[] = [];
  page.on("pageerror", (e) => failures.push(e.message));
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await expect(page.getByText("Bus connected")).toBeVisible();
  await page.getByLabel("Video clip").selectOption("junction.avi");
  await expect(page.locator("tbody")).toContainText("bus", { timeout: 45000 });
  for (const name of ["Annotated dashcam", "Live mirrored cabin camera"]) {
    await expect
      .poll(
        () =>
          page
            .getByAltText(name)
            .evaluate((img) => (img as HTMLImageElement).naturalWidth),
        { timeout: 30000 },
      )
      .toBeGreaterThan(0);
  }
  await page.getByRole("button", { name: "Enable stereo audio" }).click();
  await expect(
    page.getByRole("button", { name: "Stereo audio enabled" }),
  ).toBeDisabled();
  await page.getByRole("button", { name: /zero-center/i }).click();
  await expect(
    page.getByRole("button", { name: "Calibrating…" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: /zero-center/i }),
  ).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.getByRole("button", { name: /pause/i }).click();
  await expect(page.getByRole("button", { name: /play/i })).toBeEnabled();
  await page.getByRole("button", { name: /Junction radar/ }).click();
  await page.getByLabel("Video clip").selectOption("junction.avi");
  await expect(
    page.getByRole("heading", { name: "North through Exit clear" }),
  ).toBeVisible({ timeout: 45000 });
  await expect(page.locator("canvas")).toBeVisible();
  await expect
    .poll(() =>
      page
        .getByAltText("Tilted junction CCTV")
        .evaluate((img) => (img as HTMLImageElement).naturalWidth),
    )
    .toBeGreaterThan(0);
  await page.getByRole("button", { name: "Edit four anchors" }).click();
  await page.getByLabel("Anchor 1 u").fill("426");
  const applied = page.waitForResponse((r) =>
    r.url().includes("/api/engine3/homography"),
  );
  await page.getByRole("button", { name: "Apply homography" }).click();
  expect((await applied).status()).toBe(200);
  await page.getByRole("button", { name: "Edit four anchors" }).click();
  await expect(page.getByLabel("Anchor 1 u")).toHaveValue("426");
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  expect(failures).toEqual([]);
});
