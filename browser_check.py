import base64,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path("results").resolve()
d=json.loads((root/"price_lens.json").read_text())
print("LENS_NUMBERS "+json.dumps({"variance":d["variance"],"bands":{"row":d["row"]["bands"],"group":d["group"]["bands"]},"cells":d["cells"]}),flush=True)
with sync_playwright() as p:
    browser=p.chromium.launch()
    for device,w,h in [("desktop",1366,900),("mobile",390,844)]:
        page=browser.new_page(viewport={"width":w,"height":h})
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        page.route("http**/*",lambda route:route.abort())
        page.goto((root/"price_lens.html").as_uri())
        expect(page.locator("#summary")).to_contain_text("16,000")
        for view in ("cells","models","bands"):
            page.locator(f'[data-view="{view}"]').click()
            expect(page.locator(".view:not([hidden])")).to_have_count(1)
            if view=="cells":
                if device=="mobile":
                    assert not page.locator("#matrix").is_visible()
                    page.locator("#grid-details summary").click()
                expect(page.locator("#matrix button")).to_have_count(40)
                assert page.locator("#matrix").bounding_box()["height"]<530
                assert page.locator("#matrix .matrix").count()==4
                page.locator("#matrix button").nth(5).click()
                expect(page.locator("#matrix button[aria-pressed=true]")).to_have_count(1)
                page.locator("#cell-metric").select_option("spread")
                page.locator("#carat").select_option(str(d["cells"][-1]["carat"]))
                page.locator("#quality").select_option(str(d["cells"][-1]["quality"]))
                expect(page.locator("#cell-numbers")).to_contain_text(f'{d["cells"][-1]["n"]:,}')
                expect(page.locator("#peer-table tr")).to_have_count(2)
                expect(page.locator("#peer-table")).to_contain_text("Q1 (selected)")
                if device=="mobile":page.locator("#grid-details summary").click()
            if view=="models":
                expect(page.locator("#model-table tr")).to_have_count(3)
                page.locator('[data-mode="group"]').click()
                expect(page.locator("#model-table")).to_contain_text("0.6350")
                page.locator("#error-carat").select_option(str(d["cells"][-1]["carat"]))
                page.locator("#error-quality").select_option(str(d["cells"][-1]["quality"]))
                expect(page.locator("#error-cell")).to_contain_text(f'{d["cells"][-1]["n"]:,}')
            if view=="bands":
                page.locator("#level").select_option("0.9")
                expect(page.locator("#coverage-table")).to_contain_text(f'{d["row"]["bands"]["0.9"]["coverage"]*100:.1f}%')
                page.locator("#band-mode").select_option("group")
                expect(page.locator("#carat-coverage-chart circle")).to_have_count(20)
                labels=page.locator("#carat-coverage-chart text[text-anchor=middle]").evaluate_all("(els) => els.map(e => e.getBoundingClientRect().toJSON())")
                assert all(a["right"]<=b["left"]+1 for a,b in zip(labels,labels[1:])),labels
                page.locator("#coverage-details summary").click()
                assert page.locator("#coverage-by-carat .barrow").count()==20
                page.locator("#coverage-details summary").click()
                page.locator("#level").select_option("0.8")
                expect(page.locator("#coverage-table")).to_contain_text(f'{d["group"]["bands"]["0.8"]["coverage"]*100:.1f}%')
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), (device,view)
            assert not errors,errors
            page.evaluate("document.activeElement.blur();window.scrollTo(0,0)")
            shot=page.screenshot(full_page=True,type="jpeg",quality=85)
            (root/f"lens_{device}_{view}.jpg").write_bytes(shot)
            encoded=base64.b64encode(shot).decode()
            for i in range(0,len(encoded),6000):print(f"LENS_SHOT_{device}_{view}_{i//6000} "+encoded[i:i+6000],flush=True)
        page.close()
    browser.close()
print("LENS_BROWSER_PASS")
