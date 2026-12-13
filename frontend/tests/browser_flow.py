"""Run against a local, disposable FastAPI instance with deterministic test providers."""
import os
import re
from io import BytesIO
from playwright.sync_api import sync_playwright, expect
from reportlab.pdfgen.canvas import Canvas


def pdf(text):
    out = BytesIO()
    canvas = Canvas(out)
    canvas.drawString(60, 700, text)
    canvas.save()
    return out.getvalue()


with sync_playwright() as driver:
    browser = driver.chromium.launch(channel=os.getenv("BROWSER_CHANNEL", "msedge"), headless=True)
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.environ.get("QA_URL", "http://127.0.0.1:18745"))
    expect(page.get_by_role("heading", name="Start a conversation")).to_be_visible()
    page.locator('input[type=file]').set_input_files([
        {"name":"notes.pdf","mimeType":"application/pdf","buffer":pdf("Batch normalization uses batch statistics.")},
        {"name":"broken.pdf","mimeType":"application/pdf","buffer":b"not a pdf"}])
    expect(page.get_by_role("heading", name="notes.pdf")).to_be_visible(timeout=45000)
    expect(page.get_by_role("status").filter(has_text="broken.pdf")).to_be_visible()
    thread_url = page.url
    question = page.get_by_role("textbox", name="Question")
    question.fill("How does batch normalization work?")
    question.press("Enter")
    page.get_by_role("button", name="[S1]", exact=True).click()
    expect(page.get_by_label("Source evidence")).to_contain_text("p. 1")
    page.get_by_role("button", name="Close evidence").click()
    page.reload()
    expect(page.get_by_text("How does batch normalization work?", exact=True)).to_be_visible()
    page.get_by_role("button", name="Web fallback", exact=True).click()
    question.fill("Compare it with layer normalization.")
    question.press("Enter")
    page.get_by_role("button", name="[S2]", exact=True).click()
    expect(page.get_by_label("Source evidence")).to_contain_text("example.com")
    page.get_by_role("button", name="Close evidence").click()
    page.get_by_role("button", name="New chat", exact=True).click()
    expect(page.get_by_role("heading", name="Start a conversation")).to_be_visible()
    page.goto(thread_url)
    expect(page.get_by_role("button", name="[S2]", exact=True)).to_be_visible()
    retry_bodies = []
    def drop_once(route):
        retry_bodies.append(route.request.post_data_json)
        if len(retry_bodies) == 1:
            route.abort("internetdisconnected")
        else:
            route.continue_()
    page.route("**/messages/stream", drop_once)
    question.fill("Repeat the PDF finding.")
    question.press("Enter")
    page.get_by_role("button",name="Retry same message").click()
    expect(page.get_by_role("button",name="View sources (1)",exact=True)).to_have_count(2)
    assert len(retry_bodies) == 2 and retry_bodies[0] == retry_bodies[1]
    page.unroute("**/messages/stream", drop_once)
    page.get_by_role("button", name="Library", exact=True).click()
    page.get_by_role("button", name="Delete notes.pdf").click()
    page.get_by_role("button", name="Delete document", exact=True).click()
    expect(page.get_by_role("button",name="Delete notes.pdf")).to_have_count(0)
    page.goto(thread_url)
    expect(page.get_by_role("button", name="0 selected")).to_be_visible()
    page.set_viewport_size({"width":390,"height":844})
    question.fill("What evidence remains?")
    question.press("Enter")
    page.get_by_role("button",name="Ask again with web enabled").click()
    expect(page.get_by_role("button", name="View sources (1)",exact=True)).to_have_count(3,timeout=30000)
    page.get_by_role("button",name="Open navigation").click()
    expect(page.get_by_role("button",name="Close navigation")).to_be_visible()
    assert not errors, errors
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    browser.close()
    print("Desktop and mobile browser flow passed.")

