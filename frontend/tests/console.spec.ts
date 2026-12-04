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
    page.getByRole("heading", { name: "North through Spillback" }),
  ).toBeVisible({ timeout: 45000 });
  await expect(page.getByRole("heading",{name:"West through Exit clear"})).toBeVisible();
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
  await page.getByRole("button",{name:/Driver attention/}).click();
  await expect(page.getByRole("button",{name:"Stereo audio enabled"})).toBeDisabled();
  await page.getByRole("button",{name:/Junction radar/}).click();
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  expect(failures).toEqual([]);
});

test("junction evidence shows twelve candidates and both playback frames", async ({page}) => {
  const tracks = [11,22];
  const candidates = Array.from({length:14}, (_,i) => ({
    event_id: String(i), track_ids: tracks, classes: ["car","person"],
    cell:[2,3], x_m:2,y_m:3, exit_a:2, timestamp:3, pet_sec:1,
    delta_psi_deg:90, verified:false
  }));
  await page.routeWebSocket("**/ws/engine3", socket => {
    socket.send(JSON.stringify({status:"paused",playing:false,tracks:[],lanes:[],
      phases:[],promoted_count:14,unverified_candidates:6,pet_events:candidates}));
  });
  await page.route("**/api/engine3/conflict/13", route => route.fulfill({
    json:{event:candidates[13],frames:[{timestamp:2,image:"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jZ1sAAAAASUVORK5CYII="},{timestamp:3,image:"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jZ1sAAAAASUVORK5CYII="}]}
  }));
  await page.goto("/",{waitUntil:"domcontentloaded"});
  await page.getByRole("button",{name:/Junction radar/}).click();
  const rows = page.getByRole("button",{name:/candidate · 1.00 playback s/});
  await expect(rows).toHaveCount(12);
  await rows.last().click();
  await expect(page.getByAltText("A exit frame")).toBeVisible();
  await expect(page.getByAltText("B entry frame")).toBeVisible();
  await expect(page.getByText(/3.000 − A exit 2.000 = 1.000 playback s/)).toBeVisible();
});
